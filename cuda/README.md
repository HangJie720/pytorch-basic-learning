# cuda — streams, events, and peer copies

## Role

GPU work is **asynchronous**. A `torch` op returns after it has **enqueued**
work on a CUDA stream; the CPU moves on. Ordering exists only **inside one
stream**. PyTorch keeps a **current stream per thread per device**, and the
usual eager program never leaves the per-device **default stream**, so a
matmul and an independent copy run one after the other even when the hardware
could overlap them.

An explicit `torch.cuda.Stream` is how you opt into that overlap. It is also
how two bugs become legal. Kernels on different streams have **no**
happens-before relationship until an **event** (or `wait_stream`) says so. And the
caching allocator recycles a block when the **allocating** stream finishes —
it does not know about a side stream unless you **`record_stream`**. Peer
copies are the other special case: `tensor.to(other_gpu)` stays on the devices
when peer access is on, and bounces through host memory when it is not.

Memory-pool policy itself lives in [`../allocator`](../allocator/). Capture /
replay lives in [`../cudagraph`](../cudagraph/). SM carveout for
latency-sensitive work beside bulk kernels:
[`../greenctx`](../greenctx/).

## Call path (picture)

<img src="images/cuda_call_stack.jpg" width="640" alt="torch.cuda through CUDAGuard, current stream, caching allocator, driver" />

1. **`torch.cuda` / a CUDA op** — `.cuda()`, `.to()`, or a kernel launched
   because the tensor's device is CUDA ([`../c10_aten`](../c10_aten/)).
2. **`torch/csrc/cuda`** — the C++ binding.
3. **`c10::CUDAGuard`** — sets the current device for this thread. The guard
   restores it on exit. A stream guard also installs the current stream.
4. **`getCurrentCUDAStream`** — thread-local stream for that device, or the
   per-device default if nobody pushed one.
5. **`CUDACachingAllocator`** — if the op needs storage. The block remembers
   the stream that allocated it ([`../allocator/basics`](../allocator/basics/)).
6. **Driver** — `cuLaunchKernel` / `cudaMemcpyAsync` on that stream. Nothing
   in this stack device-synchronizes unless an API says so.

<img src="images/stream_stack.png" width="640" alt="Stream object, binding, guard, allocator, driver" />

## Default stream vs explicit streams

Each device has a PyTorch **default stream**: a real stream from PyTorch's
pool, **not** the legacy CUDA NULL stream (`cudaStreamLegacy` / stream 0).
Work on the default stream does not implicitly wait for NULL-stream work from
another library, and the reverse is also true. Cross that boundary with an
event.

`with torch.cuda.stream(s)` pushes `s` as the current stream on `s`'s device
for this thread. Ops enqueued inside the block — including allocator traffic —
use `s`. On exit the previous stream is restored.

| | Default stream | Explicit stream |
| --- | --- | --- |
| How you get it | `torch.cuda.current_stream()` / `default_stream()` | `torch.cuda.Stream(device=...)` |
| Order | program order on that device | unordered vs every other stream |
| Copies | PyTorch inserts the sync that makes `.to()` look synchronous | `non_blocking=True` and side streams are the caller's problem |
| Overlap | one queue; no compute/copy overlap | overlap if both the event **and** the allocator know |

Kernels on one stream still run in enqueue order. Two streams overlap only
when neither waits on the other.

**Events** are the markers. `event.record(stream)` enqueues a flag;
`event.wait(stream)` (and `stream.wait_stream(other)`, which records an event
on `other` and waits for it) makes `stream` start only after that flag.
`event.synchronize()` blocks the **CPU**. `stream.synchronize()` waits for one
stream; `torch.cuda.synchronize()` waits for the **whole device** and wipes
out overlap. Timing needs `Event(enable_timing=True)`, a record on both sides,
and a sync before `elapsed_time` — wall-clock around an async launch measures
the enqueue, not the kernel.

The usual side-stream pattern:

```python
s = torch.cuda.Stream()
A = torch.empty(100, 100, device="cuda")
A.normal_()                                   # default stream
s.wait_stream(torch.cuda.current_stream())    # GPU: s starts after normal_
with torch.cuda.stream(s):
    B = A.sum()
A.record_stream(s)                            # allocator: do not reuse A
```

`wait_stream` is the data dependency. `record_stream` is not a substitute for
it.

## Why `record_stream` matters

The caching allocator is **stream-ordered**. A freed block is not handed out
again until the stream that owns it has completed. That is what makes `del`
cheap (no `cudaDeviceSynchronize`). The owner set starts as the allocating
stream only.

So this is wrong even when the side stream only **writes** a fresh tensor:
the storage may be a recycled block whose previous kernel has not finished.
`s.wait_stream(default)` waits for that previous work. `A.record_stream(s)`
adds `s` to the owner set, so a later free on the default stream cannot reuse
the block until `s` is done either.

| Call | What it orders |
| --- | --- |
| `wait_stream` / `event.wait` | **kernels** — the consumer starts after the producer |
| `record_stream` | **reuse** — the block stays reserved until every recorded stream finishes |
| `stream.synchronize()` | **CPU** vs that one stream |

You want the first two whenever a tensor allocated on one stream is touched
on another. Synchronizing the producer first also works, and it kills the
overlap you created the stream for. Details of the block pool:
[`../allocator/basics`](../allocator/basics/) (stream-ordered free).

Backward follows the same rule. Each backward kernel runs on the stream its
forward used. Since PyTorch 1.10 the engine does **not** sync the default
stream to those backward ops for you; using `.grad` on another stream needs
the same `wait_stream`.

## P2P vs host staging

<img src="images/p2p_vs_copy.png" width="640" alt="tensor.to: MemcpyPeer when peer access is on, host staging otherwise" />

Compute ops (`a + b`, matmul) require **one** device. The supported
cross-device path is a **copy**: `to()`, `cuda()`, `copy_()`.

| | Peer access on | Peer access off |
| --- | --- | --- |
| `tensor.to(other_gpu)` | device-to-device `cudaMemcpyPeerAsync` on a stream (NVLink or PCIe P2P) | D2H into a host bounce buffer, then H2D |
| Extra sync | stream-ordered, like any other copy | the bounce buffer forces a round trip through the host |
| What you pay | one hop on the link you actually have | two copies, and a lot more latency |

`torch.cuda.can_device_access_peer(i, j)` is the driver's yes/no for that
pair (topology plus whether the context could enable access). It is not a
bandwidth. PCIe P2P still beats a host bounce; it does not become NVLink.
PyTorch turns peer access on at context init when the query says yes.

`Y` on the diagonal of the case matrix is the device itself. `Y` off-diagonal
means a later `to()` can take the MemcpyPeer path. `.` means host staging.

Expandable-segment allocations do **not** honor
`cudaDeviceEnablePeerAccess`; peer mapping for those virtual addresses is
`cuMemSetAccess` ([`../allocator/expandable_segments`](../allocator/expandable_segments/)).
Symmetric-memory paths need the same matrix
([`../distributed/symmetric`](../distributed/symmetric/)).

## What streams do *not* fix

1. **No implicit dependency.** `sum` on a side stream may start before
   `normal_` on the default stream finishes. The event is the dependency.
2. **`record_stream` does not order kernels**, and **`wait_stream` does not
   tell the allocator**. Dropping either one is a race, including the
   write-only case on recycled storage.
3. **They do not overlap with the legacy NULL stream** by themselves. External
   CUDA code that launches on stream 0 needs an explicit event in both
   directions.
4. **They do not make cross-device math legal.** `cuda:0 + cuda:1` still
   errors. Copy first.
5. **P2P does not add a link** the machine does not have, and a `.` in the
   peer matrix does not fail `to()` — it silently takes the slow host path.
6. **Fragmentation and `reserved` vs `allocated`** are the caching allocator,
   not the stream. See [`../allocator`](../allocator/).
7. **CUDA graph capture** wants a non-default stream and forbids some
   cross-stream patterns. Capture is [`../cudagraph`](../cudagraph/), not a
   free extra from `torch.cuda.Stream()`.

## Cases

`case_stream_mem.py` allocates and multiplies 1024×1024 on a **new** stream
(both the storage and the GEMM use that stream), then `s.synchronize()` —
one stream, not the device — and prints `memory_allocated` /
`max_memory_allocated`. It does not try to reproduce the cross-stream race.

`case_peer_access.py` prints the peer matrix: `Y` if `i == j` or
`can_device_access_peer`, else `.`.

`TORCH_DEVICE_BACKEND_AUTOLOAD=0` skips out-of-tree accelerator plugins on
import. Both cases print `SKIP` when CUDA is absent.

```bash
cd cuda
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_stream_mem.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_peer_access.py
```

## Upstream map

| Topic | Path |
| --- | --- |
| Stream pool, default vs current | `c10/cuda/CUDAStream.h`, `c10/cuda/CUDAStream.cpp` |
| Device and stream guards | `c10/cuda/CUDAGuard.h` |
| Python surface | `torch/cuda/__init__.py`, `torch/csrc/cuda/` |
| `record_stream` / stream-ordered free | `c10/cuda/CUDACachingAllocator.cpp` |
| Cross-device copy (peer vs staged) | `aten/src/ATen/native/cuda/Copy.cu` |

## References

### Official / first-party

- [CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html) — async launch, the default stream vs side streams, the `wait_stream` + `record_stream` pair (including the write-only recycled-block case), backward stream semantics, `memory_allocated` / `memory_reserved`
- [`torch.cuda.Stream`](https://pytorch.org/docs/stable/generated/torch.cuda.Stream.html) — `wait_stream`, `synchronize`, `query`
- [`torch.cuda.Event`](https://pytorch.org/docs/stable/generated/torch.cuda.Event.html) — `record`, `wait`, `elapsed_time` (`enable_timing=True`)
- [`Tensor.record_stream`](https://pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html) — allocator-side ownership, not a GPU dependency
- [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) — why capture uses a side stream; what replay does not re-launch

### NVIDIA

- [CUDA C++ Programming Guide — Streams](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#streams) — streams as in-order queues; concurrency across streams
- [CUDA C++ Programming Guide — Events](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#events) — `cudaEventRecord` / `cudaStreamWaitEvent`; timing events
- [CUDA C++ Programming Guide — Peer-to-peer memory access](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#peer-to-peer-memory-access) — `cudaDeviceEnablePeerAccess`, `cudaMemcpyPeerAsync`
- [CUDA C++ Best Practices — overlap transfers with compute](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-transfers-and-overlapping-transfers-with-computation) — copy engine vs compute engine, pinned host memory

### Community

- [Caching allocator — LLM Infra Atlas](https://llm-infra-atlas.github.io/torch/06_caching_allocator/) — stream-ordered free and why a block is not reusable just because the CPU has dropped the tensor
