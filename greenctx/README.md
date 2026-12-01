# greenctx — CUDA Green Contexts (`torch.cuda.green_contexts`)

## Role

Modern GPU apps often run **several workloads in one process**: a
latency-sensitive kernel (comms, small critical op) beside a
throughput-oriented bulk kernel (GEMM / decode). They share the same SMs.

**CUDA stream priority** helps the scheduler prefer the critical stream — but
it **cannot preempt** a block that already owns an SM. If bulk work has filled
every SM, the critical kernel waits until something drains. On a Blackwell GPU
with 148 SMs, NVIDIA’s blog measured ~0.140 ms critical latency with
high priority vs ~3.7 ms with equal priority — still ~20× slower than carving
dedicated SMs.

**Green Contexts** (CUDA Driver ≥12.4; Runtime exposure improved in 13.1) are
**lightweight contexts** bound, at creation, to a **provisioned subset of GPU
resources** — today mainly **SMs**, plus optional **workqueue** configs. Work
submitted on streams created from that green context can only use those
resources, so a critical partition can start **without waiting for bulk to
drain**.

PyTorch wraps this as experimental / beta
`torch.cuda.green_contexts.GreenContext` (needs a PyTorch build with greenctx
support, `cuda.bindings`, and CUDA ≥ 12.8 for the documented path; workqueue
knobs want newer drivers).

## Picture: priority vs carveout

<img src="images/priority_vs_greenctx.jpg" width="640" alt="Stream priority ceiling vs Green Context SM partition" />

| | Stream priority | Green Context |
| --- | --- | --- |
| Mechanism | scheduler preference | **SM (and WQ) partition** |
| Preempt running blocks? | **No** | N/A — critical SMs are not filled by bulk |
| Critical latency (blog) | 0.140 ms (high prio) | **0.007 ms** (8 SM critical / 140 bulk) |
| Cost | none to bulk SM count | bulk sees **fewer** SMs |

Canonical use cases: **comm ∩ GEMM overlap**, multi-component inference in one
process, Holoscan-style sensor pipelines that must start ASAP.

## How it works (CUDA → PyTorch)

NVIDIA steps (Programming Guide / Driver API):

1. Query device SM resources (`cudaDeviceGetDevResource` / `cuDeviceGetDevResource`).
2. **Split** SMs into groups (+ optional workqueue config).
3. Build a resource **descriptor**.
4. **`cudaGreenCtxCreate` / `cuGreenCtxCreate`** — provisions the resources.
5. **`cudaExecutionCtxStreamCreate` / `cuGreenCtxStreamCreate`** — streams that
   target that green context.

PyTorch collapses that into:

```python
from torch.cuda.green_contexts import GreenContext

ctx = GreenContext.create(num_sms=8, device_id=0)   # or GreenContext(...)
stream = ctx.Stream()
with torch.cuda.stream(stream):
    y = x @ w   # uses resources from ctx
```

For **disjoint** partitions (docs/main, CUDA driver/bindings 13.1+):

```python
a, b = GreenContext.split(num_sms=(24, 40), device_id=0)
# a.sm_count / b.sm_count are the actual allocations
```

<img src="images/greenctx_lifecycle.jpg" width="640" alt="Create → Stream → run → event sync" />

Synchronization with other streams is **your** job — use CUDA **events** /
`wait_stream`, same as any custom stream ([`../cuda`](../cuda/)).
`set_context` / `pop_context` exist for compatibility but are **deprecated** in
favor of `ctx.Stream()` + `torch.cuda.stream(...)`.

## What greenctx does *not* fix

1. **Not a free lunch for bulk** — SMs given to critical work are unavailable
   to throughput kernels.
2. **Not automatic concurrency** — partitioning does not by itself guarantee
   two kernels run at once; launch both on their streams and keep the GPU fed.
3. **Independent `create(num_sms=…)` calls may overlap SMs** — use `split` /
   `SMPartition` when you need **disjoint** groups.
4. **MPS / dynamic parallelism** edge cases — CUDA may allow kernels to touch
   extra SMs; read the Programming Guide caveats.
5. **Environment gated** — needs CUDA version + `cuda.bindings` + a PyTorch
   build with `SUPPORTED=True`; otherwise the case below SKIPs.
6. **Does not replace graphs / allocator policy** — see [`../cudagraph`](../cudagraph/),
   [`../allocator`](../allocator/).

## Cases

```bash
cd greenctx
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_greenctx_basic.py
```

The smoke test:

1. Checks `torch.cuda.green_contexts.SUPPORTED` and CUDA availability.
2. Creates a small green context (`num_sms` carved from device SM count).
3. Runs a tiny matmul on `ctx.Stream()`.
4. SKIPs cleanly when the build/driver stack cannot create a green context.

## Upstream map

| Topic | Path |
| --- | --- |
| Python API | `torch/cuda/green_contexts.py` |
| C++ binding | `torch._C._CUDAGreenContext` (when built) |
| Docs | `torch.cuda` → Green Contexts (experimental) |

## References

### Official PyTorch

- [`torch.cuda` — Green Contexts](https://pytorch.org/docs/main/cuda.html) — requirements, `Stream()`, `split`, locality domains
- [`GreenContext`](https://pytorch.org/docs/main/generated/torch.cuda.green_contexts.GreenContext.html)
- [`SMPartition`](https://pytorch.org/docs/main/generated/torch.cuda.green_contexts.SMPartition.html)
- [PR #159104 — experimental green context SM carveout](https://github.com/pytorch/pytorch/pull/159104)

### NVIDIA

- [Control How Your GPU Shares Work with Green Contexts](https://developer.nvidia.com/blog/control-how-your-gpu-shares-work-with-green-contexts/) — priority ceiling vs SM carveout numbers
- [CUDA Programming Guide — 4.7 Green Contexts](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html)
- [CUDA Driver API — Green Contexts](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)
- [CUDA Runtime — Execution Context / `cudaGreenCtxCreate`](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION__CONTEXT.html)
- [cuda.bindings install](https://nvidia.github.io/cuda-python/)

### Community / notes

- [The CUDA Handbook — Green Contexts](https://www.cudahandbook.com/book/ch7/green-contexts) — spatial partition motivation
- NVIDIA DevForum threads on SM allocation vs observed runtime (expectancy vs occupancy)

### Related in this repo

- Streams / events: [`../cuda`](../cuda/)
- Overlap with graphs: [`../cudagraph`](../cudagraph/)
- Distributed comm ∩ compute: [`../distributed`](../distributed/)
