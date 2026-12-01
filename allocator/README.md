# allocator (`CUDACachingAllocator`)

## Role

GPU tensors almost never call raw `cudaMalloc` / `cudaFree` on every
`torch.empty`. Between ATen and the CUDA driver sits PyTorch’s **caching
allocator** (`c10/cuda/CUDACachingAllocator`): it keeps freed blocks in
process-local pools so the next allocation of a similar size can reuse them
**without a driver round-trip**, and it defers reuse until the allocating
**CUDA stream** is done with the memory.

That design trades a higher `nvidia-smi` number (cached memory still looks
“used”) for much lower allocation latency — and it is also why you can see
**OOM while “enough” memory looks free**: free bytes may be fragmented across
non-adjacent blocks/segments.

## Core idea: fragmentation

Suppose you need **800 MiB**. Two **500 MiB** free regions that are **not
address-contiguous** cannot satisfy the request; the same 1000 MiB as one
contiguous free region can. Caching + **split/merge** exist so that releasing
tensors that sit between free neighbors can **coalesce** holes back into larger
blocks — but only **inside one segment** (one `cudaMalloc` / VMM mapping).
Two separate 10 MiB free segments still cannot become one 12 MiB allocation.

<img src="images/allocator_architecture.jpg" width="640" alt="Hierarchy, accounting, fragmentation" />

## Hierarchy

| Layer | Meaning |
| --- | --- |
| **DeviceCachingAllocator** | One caching state per GPU |
| **BlockPool** | Free blocks in a `std::set` ordered by `(stream → size → addr)`; **small** vs **large** pools |
| **Segment** | Contiguous region obtained from the driver (`cudaMalloc` or expandable `cuMem*`) |
| **Block** | Unit tied to a Tensor Storage: `(stream, size, ptr)` plus `prev`/`next` for split pieces |

Address-adjacent blocks from the same segment form a **doubly linked list**.
That gives **O(1)** “are my neighbors free?” checks on release — the
prerequisite for cheap automatic defragmentation inside a segment.

Live tensors sit in **active** blocks; freed blocks return to the matching
BlockPool (still reserved by PyTorch until returned to CUDA).

## Accounting: allocated / cached / reserved

| Counter | API | Meaning |
| --- | --- | --- |
| **allocated** | `torch.cuda.memory_allocated` | Bytes in live Tensor storages |
| **cached** | (implied) | Free Blocks still held by the allocator |
| **reserved** | `torch.cuda.memory_reserved` | `allocated + cached` — all memory this process’s allocator owns |
| **nvidia-smi** | driver | ≈ CUDA context + reserved (+ other CUDA users) |

So `del tensor` drops **allocated** but usually **not** reserved;
`empty_cache()` may `cudaFree` **non-split** free segments back to the driver.
If another framework shares the GPU, call `empty_cache()` explicitly — OOM
retry inside one process only runs when **device** free memory is exhausted,
not when “another process needs your cache.”

## How big is a segment? (`get_allocation_size`)

Requests are first rounded to **512 B** (`kMinBlockSize`). Then the allocator
asks the driver for a **segment** larger than (or equal to) the request so
many small tensors can share one `cudaMalloc`:

| Requested `size` | Segment `alloc_size` | Pool |
| --- | --- | --- |
| ≤ 1 MiB | **2 MiB** | small |
| 1 MiB … &lt; 10 MiB | **20 MiB** | large |
| ≥ 10 MiB | round up to a multiple of **2 MiB** | large |

Example: a 4 KiB float tensor → `allocated ≈ 4 KiB`, `reserved = 2 MiB`.
A `(1 MiB + 1)` byte tensor → rounded to 1 MiB+512 B, pulled from a **20 MiB**
segment (remainder becomes a free Block after split).

## Alloc path (retry ladder)

When `CachingAllocator::malloc` runs it roughly:

1. **`get_free_block`** — best-fit free Block on this stream’s pool (respecting
   `max_split_size_mb` so oversized free Blocks are not carved for tiny needs).
2. **`trigger_free_memory_callbacks`** — e.g. CUDA IPC limbo collect; retry pool.
3. **`alloc_block`** — new segment via `cudaMalloc` (or expandable `cuMemCreate` /
   `cuMemMap` / `cuMemSetAccess`).
4. **`release_available_cached_blocks`** — `cudaFree` some large unsplit free
   Blocks, then retry alloc.
5. **`release_cached_blocks`** — free **all** non-split cached Blocks (same
   helper as `empty_cache()`), retry once more.
6. Else **CUDA OOM** with the familiar
   `Tried to allocate … already allocated … free … reserved` line.

`Tried to allocate` is the **alloc_size** for this attempt; **reserved** is
PyTorch’s pool; **free** is `cudaMemGetInfo`. Enough reserved-but-cached memory
that is **fragmented** still fails step 1–5.

<img src="images/allocator_alloc_path.jpg" width="640" alt="Alloc size rules, malloc ladder, stream free" />

## Split, merge, `max_split_size_mb`

After a Block is obtained, **`should_split`** may cut it:

- small pool: split if remaining ≥ **512 B**
- large pool: split if remaining ≥ **1 MiB**
- and Block size ≤ **`max_split_size_mb`** (default: unlimited)

The left piece serves the Tensor; the remainder re-enters the free pool, linked
via `prev`/`next`. On **`free_block`**, neighbors that are free and event-idle
are **`try_merge_blocks`**’d so holes coalesce.

Intuition for `max_split_size_mb`: **do not shatter** very large free Blocks for
small requests — leave them for the next large alloc. It is **not** a hard cap
on Tensor size. Tune only when OOM traces show many inactive split Blocks
([CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)).

## Stream-ordered free & `record_stream`

A Block remembers the stream it was allocated on. After free it may only be
reused on **that** stream unless other streams have finished. If a Tensor
allocated on stream A is used on stream B, call
`tensor.record_stream(B)` so the allocator inserts CUDA events and delays
reuse until B is done — otherwise B can read memory already handed to another
kernel (classic multi-stream hazard).

## Expandable segments

Classic large-pool segments ≈ one request. When batch size drifts (`N` →
`N+1`), many almost-fitting **tails** appear that cannot merge **across**
segments → fragmentation. **Expandable segments** keep a large **virtual**
mapping and append physical pages with `cuMem*`, so new sizes tile into one
growing region:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# alias: PYTORCH_ALLOC_CONF=...
```

CUDA Graph capture still uses **private MemPools** so replayed kernels keep
stable device pointers (see [`../cudagraph`](../cudagraph/)).

## Observability

| API | Use |
| --- | --- |
| `memory_allocated` / `memory_reserved` | live vs held-by-allocator |
| `memory_stats` / `memory_summary` | counters, split/inactive stats |
| `empty_cache` | return non-split free segments to the driver |
| `torch.cuda.memory._record_memory_history` + `_dump_snapshot` | timeline pickle → [memory_viz](https://pytorch.org/memory_viz) (Active Memory / Allocator State / Cached Segments) |
| `torch.profiler` + `export_memory_timeline` | categorized timeline (params, activations, grads, …) |

Snapshot tip: **block free ≠ `cudaFree`**. Freeing a Block only returns it to
PyTorch’s cache; releasing a **segment** is what returns memory to CUDA
(`empty_cache` / OOM retry path).

## Upstream map

| Topic | Path |
| --- | --- |
| Caching allocator | `c10/cuda/CUDACachingAllocator.cpp` / `.h` |
| Config | `c10/cuda/CUDAAllocatorConfig.cpp` (`PYTORCH_ALLOC_CONF`) |
| Expandable segments | Note [Expandable Segments] in `CUDACachingAllocator.cpp` |
| Python API | `torch/cuda/memory.py`, `torch/cuda/_memory_viz.py` |

## Cases

| Case | Idea |
| --- | --- |
| `case_caching_stats.py` | allocate / free / `empty_cache`; allocated vs reserved |
| `case_expandable_segments.py` | enable expandable segments; print related stats |

```bash
cd allocator
python case_caching_stats.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python case_expandable_segments.py
```

## References

### Deep dives (CN blogs → principles summarized above)

- [一文读懂 PyTorch 显存管理机制](https://zhuanlan.zhihu.com/p/486360176) — Block / BlockPool, five-step `malloc`, split/merge, OOM fields, `max_split_size_mb`
- [Pytorch 1.6 显存管理 CudaCachingAllocator 剖析](https://zhuanlan.zhihu.com/p/678774654) — segment size rules (2 MiB / 20 MiB / 2 MiB-round), pool layout, multi-stream `record_stream`, IPC free callbacks, `empty_cache` myths
- [PyTorch 显存可视化与 Snapshot 数据分析](https://zhuanlan.zhihu.com/p/677203832) — `_record_memory_history`, memory_viz, Allocator State vs Active Memory, profiler memory timeline

### Official

- [CUDA semantics — memory management](https://pytorch.org/docs/stable/notes/cuda.html) — `PYTORCH_ALLOC_CONF` / `PYTORCH_CUDA_ALLOC_CONF`, expandable segments, `max_split_size_mb`
- [Understanding CUDA Memory Usage](https://pytorch.org/docs/stable/torch_cuda_memory.html) — snapshots & visualization
- [pytorch.org/memory_viz](https://pytorch.org/memory_viz) — drag-and-drop snapshot viewer
- [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) — private pools / stable addresses
- [Training a 1T-Parameter MoE (allocator / stream pools)](https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/) — fragmentation across streams in practice
- Source: `c10/cuda/CUDACachingAllocator.cpp` header comments + Note [Expandable Segments]

### NVIDIA / CUDA

- [CUDA C++ Programming Guide — Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#virtual-memory-management) — `cuMemCreate` / `cuMemMap` underpinning expandable segments
- [CUDA Runtime — `cudaMalloc` / stream-ordered alloc](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html)
