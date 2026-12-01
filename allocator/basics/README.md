# basics — caching pools, split/merge, accounting

## Role

`cudaMalloc` and `cudaFree` are slow, and `cudaFree` synchronizes. A training
step that returned every activation to the driver would spend more time in
the driver than in GEMMs. So between ATen and CUDA, `DeviceCachingAllocator`
**keeps freed blocks in a process-local pool**. The next similar-sized tensor
is a pointer from that pool, not a new driver call.

Frees are **stream-ordered**. A block is not reusable until the allocating
stream (and any `record_stream` users) have finished. Until then it is
“freed” in Python and still live on the GPU.

That speed has a bill. `nvidia-smi` stays high because cached blocks still
count as reserved. And you can **OOM while a lot of memory looks free**: free
bytes only help when they form one **contiguous** block, on the **right
stream**, inside **one segment**. Two 500 MiB holes that are not
address-adjacent cannot serve an 800 MiB request. Two free 10 MiB segments
from two separate `cudaMalloc`s cannot become one 12 MiB allocation —
split/merge only walks `prev` / `next` **inside a single segment**.

That cross-segment hole is what
[expandable_segments](../expandable_segments/) closes with one virtual address
range. This page is the classic pool those segments plug into.

<img src="images/allocator_architecture.jpg" width="640" alt="Allocator hierarchy, accounting, and in-segment fragmentation" />

## Hierarchy

| Layer | Meaning |
| --- | --- |
| **DeviceCachingAllocator** | One caching state per GPU |
| **BlockPool** | Free blocks in a `std::set` ordered by `(stream → size → addr)`; **small** vs **large** |
| **Segment** | Contiguous region from the driver (`cudaMalloc`, or expandable `cuMem*` in the sibling) |
| **Block** | Unit for a Tensor Storage: `(stream, size, ptr)` + `prev` / `next` for splits |

Address-adjacent blocks from the same segment form a **doubly linked list**,
so a free can check its neighbors in **O(1)** and merge them. The link stops
at the segment boundary. The next `cudaMalloc` is a new list.

## Accounting

| Counter | API | Meaning |
| --- | --- | --- |
| **allocated** | `memory_allocated` | Live Tensor storages |
| **cached** | (implied) | Free Blocks still held by the allocator |
| **reserved** | `memory_reserved` | `allocated + cached` |
| **nvidia-smi** | driver | ≈ CUDA context + reserved (+ other processes) |

`del tensor` drops **allocated** and usually leaves **reserved** unchanged.
The case in this folder prints that: after `del`, allocated falls, reserved
stays, and `empty_cache()` may `cudaFree` **non-split** free segments back to
the driver.

`empty_cache()` is not a compaction pass. A segment that is still split
(part live, part cached) stays reserved. With other GPU users on the same
card, call it explicitly — the in-process OOM retry only runs when the
allocator itself is out of device memory.

## Segment size (`get_allocation_size`)

Requests round to **512 B**, then:

| Requested `size` | Segment `alloc_size` | Pool |
| --- | --- | --- |
| ≤ 1 MiB | **2 MiB** | small |
| 1 MiB … &lt; 10 MiB | **20 MiB** | large |
| ≥ 10 MiB | round up to **2 MiB** | large |

A 16 MiB request is already a multiple of 2 MiB, so the large pool reserves
16 MiB. A 3 MiB request falls in the 20 MiB band and leaves 17 MiB cached
inside that segment. Those leftovers are reusable only for further splits of
**that** segment.

## Alloc path (retry ladder)

1. **`get_free_block`** — best-fit in this stream’s pool (`max_split_size_mb`
   may refuse to carve an oversized free Block for a tiny request).
2. **IPC free callbacks** — then retry the pool.
3. **`alloc_block`** — `cudaMalloc` a new segment, or map pages if expandable
   segments are on.
4. **`release_available_cached_blocks`** — `cudaFree` some large unsplit
   blocks, retry.
5. **`release_cached_blocks`** — same helper as `empty_cache()`, retry.
6. Else **CUDA OOM** (`Tried to allocate … allocated … free … reserved`).

<img src="images/allocator_alloc_path.jpg" width="640" alt="Alloc size rules, malloc ladder, and stream-ordered free" />

Step 3 is where reserved grows. If the pool has enough **total** free bytes
but no single fit, the allocator still mallocs. The
[DevLog](https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/)
shows the order trap: free eight small segments, then ask for a larger block,
and classic mode mallocs **again** because those segments never merge.

## Split, merge, `max_split_size_mb`

After a Block is chosen, **`should_split`** may cut it (small pool: remainder
≥ 512 B; large pool: ≥ 1 MiB; and the block is ≤ `max_split_size_mb`). The
remainder goes back to the free set. On free, idle neighbors
**`try_merge_blocks`**.

`max_split_size_mb` means: **do not shatter** a very large free Block for a
small request — leave it for the next large alloc. It is not a tensor size
cap, and it does not merge across `cudaMalloc` boundaries.

## Stream-ordered free and `record_stream`

A Block remembers the stream it was allocated on. Another stream that reads
it must `tensor.record_stream(other)` so the allocator’s event waits for that
stream before the block can be handed out again. Skipping the record is a
use-after-free that shows up as silent garbage, not as an OOM.

## What basics do *not* solve

1. **Cross-segment fragmentation.** Free blocks in different `cudaMalloc`
   segments never merge. Small-then-large allocation order inflates
   `reserved` even when the sum of free bytes would have been enough. That is
   the case [expandable_segments](../expandable_segments/) fixes with one VA
   and `cuMemMap`.
2. **In-segment pins.** `free | live | free` still cannot merge across the
   live block. Expandable segments do not fix this either.
3. **`nvidia-smi` after `del`.** Cached memory is supposed to stay reserved.
   `empty_cache()` returns only **unsplit** free segments.
4. **The wrong stream’s pool.** A free block on stream A is invisible to
   stream B until A’s event completes. More streams, more isolated pools.
5. **The 1 MiB pool boundary.** Small and large pools do not share blocks.
   Crossing that threshold can raise reserved for the same logical bytes.
6. **True capacity OOM.** If the working set exceeds the card, no pooling
   policy helps.
7. **CUDA-graph address stability.** Capture uses a **private pool** so later
   eager frees cannot recycle those pointers. See
   [`../../cudagraph`](../../cudagraph/). The private pool is another
   isolated segment space; classic split/merge does not make a replay safe
   by itself.

## Observability

| API | Use |
| --- | --- |
| `memory_stats` / `memory_summary` | counters, inactive split bytes |
| `_record_memory_history` + `_dump_snapshot` | → [memory_viz](https://pytorch.org/memory_viz) |
| profiler `export_memory_timeline` | categorized timeline |

A block returning to the pool is not a `cudaFree`. Only releasing a
**segment** gives HBM back to CUDA. The OOM message’s `allocated` / `reserved`
/ `free` numbers are these counters — read them before trusting `nvidia-smi`.

## Cases

`case_caching_stats.py` — allocate ~64 MiB, `del` it, then `empty_cache()`.
Allocated drops on `del`; reserved stays until a segment is actually released.
Prints `SKIP` when CUDA is missing.

```bash
cd allocator/basics
python case_caching_stats.py
```

## Upstream map

| Topic | Path |
| --- | --- |
| Caching allocator | `c10/cuda/CUDACachingAllocator.cpp` (`DeviceCachingAllocator`) |
| Pool / split / merge | `Block`, `BlockPool`, `get_free_block`, `try_merge_blocks` |
| Round-up | `get_allocation_size` (512 B, 2 MiB / 20 MiB rules) |
| Config | `max_split_size_mb`, `expandable_segments` via `PYTORCH_ALLOC_CONF` |
| Stats | `torch.cuda.memory_stats`, `memory_summary`, `memory_reserved` |

## References

### Official / first-party

- [When does fragmentation occur in the CUDA caching allocator? (PyTorch DevLog)](https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/) — order sensitivity, why separate segments cannot merge, page-growth contrast with expandable segments
- [CUDA semantics — memory management](https://pytorch.org/docs/stable/notes/cuda.html) — caching allocator, `PYTORCH_ALLOC_CONF`, `empty_cache`
- [Understanding CUDA memory usage](https://pytorch.org/docs/stable/torch_cuda_memory.html) — `memory_allocated` vs `memory_reserved` vs `nvidia-smi`
- [memory_viz](https://pytorch.org/memory_viz) — snapshot viewer for `_dump_snapshot`
- Next: [expandable_segments](../expandable_segments/) — VMM-backed segments that *can* merge across what used to be separate `cudaMalloc`s

### NVIDIA

- [CUDA Runtime API — memory management](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html) — `cudaMalloc` / `cudaFree`, the driver calls the pool exists to avoid

### Community

- [一文读懂 PyTorch 显存管理机制](https://zhuanlan.zhihu.com/p/486360176) — Block / BlockPool, the malloc ladder, split/merge, how to read the OOM line
- [Pytorch CudaCachingAllocator 剖析](https://zhuanlan.zhihu.com/p/678774654) — 2 MiB / 20 MiB rules, pools, `record_stream`, what `empty_cache` actually frees
- [PyTorch 显存可视化与 Snapshot](https://zhuanlan.zhihu.com/p/677203832) — memory_viz and the profiler timeline
- [Caching allocator — LLM Infra Atlas](https://llm-infra-atlas.github.io/torch/06_caching_allocator/) — segment vs block picture and the non-merge cases
