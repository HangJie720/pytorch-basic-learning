# expandable_segments — VMM-backed growing segments

## Role

With the **classic** path, each large request that misses the free pool calls
`cudaMalloc` and creates a **new segment**. Free blocks in **different**
segments can **never** merge. When shapes drift (batch `N` → `N+1`, variable
seq length), you get many almost-full segments with **unusable slivers** at the
tails — `reserved` is high, yet the next slightly larger activation OOMs.

**Expandable segments** replace that with CUDA **Virtual Memory Management**:
reserve a large **virtual** address range once, then **map physical pages on
demand** into one contiguous VA. Adjacent free blocks live in the same segment
and can merge after a full free cycle — allocation **order stops mattering**
for that pattern.

Enable (before first CUDA alloc in the process when possible):

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
# alias: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# optional page size: expandable_segments_page_size:<bytes>
```

## Classic vs expandable (picture)

<img src="images/classic_vs_expandable.jpg" width="640" alt="Classic multi-segment vs single expandable VA" />

| | Classic | Expandable |
| --- | --- | --- |
| Grow | new `cudaMalloc` per miss | `cuMemCreate` + `cuMemMap` append page |
| After free 8×16 MiB | eight separate 16 MiB free segments | one merged free block over mapped PA |
| Next 4×32 MiB | often needs **new** mallocs (reserved ↑) | carve from merged free if enough PA |
| Order | large-then-small helps; small-then-large hurts | order irrelevant once everything freed |

Lab narrative (official DevLog): same total work can **double reserved** under
classic small-then-large; expandable keeps one segment and reuses mapped
physical memory after merge.

## What `cuMem*` gives us

CUDA VMM splits three concerns (mmap-like):

1. **`cuMemAddressReserve`** — reserve contiguous **VA** (cheap; no HBM). The
   allocator reserves ~**1 ⅛ ×** `totalGlobalMem` so it can map essentially the
   whole card (extra ⅛ leaves room to unmap middle pages and remount at the tip).
2. **`cuMemCreate`** — allocate a **physical** handle (this consumes HBM).
3. **`cuMemMap` + `cuMemSetAccess`** — map that handle into the reserved VA
   (and peer access as needed).

One **`ExpandableSegment` per `(pool, stream)`** owns the huge VA reservation
and starts with **zero** physical pages. Allocations append pages at the end
(or into holes left after unmap). Because everything shares one VA continuum,
cross-`cudaMalloc` barriers disappear.

## Page growth (large pool = 20 MiB pages)

Default physical page sizes: **2 MiB** (small pool), **20 MiB** (large pool) —
same ballpark as classic segment packing. Mapping/unmapping cost scales with
the number of physical chunks, so larger pages amortize driver work.

Example (DevLog / LLM Infra Atlas): request **16 MiB** from the large pool →

1. Map **20 MiB** → `[16 used | 4 free]`
2. Next 16 MiB: 4 too small → map another 20; VA-adjacent → merge to 24 free →
   split 16 → leave 8 free
3. Remainder grows until a request consumes it exactly
4. Free **all** → one contiguous free over mapped PA → carve **32 MiB** blocks
   **without** new pages

<img src="images/vmm_page_growth.jpg" width="640" alt="20 MiB page growth for 16 MiB requests" />

## Why this helps training / serving

Source **Note [Expandable Segments]** (and the DevLog) call out the
`N` → `N+1` pattern: deep models leave many slivers that classic
`cudaMalloc` cannot reclaim. One growing segment **tiles** the new sizes until
full, then appends pages — fewer stranded tails. LLM serving / CUDA-graph pools
that free between captures get a full merge and avoid order-dependent capture
hacks (e.g. always capture large batch first).

## What expandable does *not* fix

1. **In-segment pins** — `free | live | free` still cannot merge across the live
   block; total free can exceed max contiguous free.
2. **Cross-pool / cross-stream** — small (≤1 MiB) and large pools remain
   separate; streams / graph private pools stay isolated. Crossing the 1 MiB
   boundary can *increase* reserved for the same logical work.
3. **True capacity OOM** — if the working set exceeds the card, VMM cannot help.
4. **IPC** — expandable pointers are not CUDA-IPC shareable (disable or avoid
   for multiprocess shared CUDA tensors).
5. **Peer access** — `cudaDeviceEnablePeerAccess` does not apply to VMM ptrs;
   use the allocator’s peer-enable path (`cuMemSetAccess`).
6. **First map latency** — slower than a cold `cudaMalloc` (ms-scale); steady
   state reuses mapped pages.

## Cases

```bash
cd allocator/expandable_segments
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python case_expandable_segments.py
```

## Upstream map

| Topic | Path |
| --- | --- |
| Design note | `Note [Expandable Segments]` in `c10/cuda/CUDACachingAllocator.cpp` |
| Implementation | `ExpandableSegment` in the same file |
| Config | `expandable_segments`, `expandable_segments_page_size` via `PYTORCH_ALLOC_CONF` |
| Original PR | [pytorch#96995](https://github.com/pytorch/pytorch/pull/96995) |

## References

### Official / first-party

- [When does fragmentation occur in the CUDA caching allocator? (PyTorch DevLog)](https://docs.pytorch.org/devlogs/eager/2026-06-01-cuda-caching-allocator/) — classic order sensitivity vs expandable merge; page-growth walkthrough
- [CUDA semantics — `PYTORCH_ALLOC_CONF`](https://pytorch.org/docs/stable/notes/cuda.html) — `expandable_segments` option
- Source: `Note [Expandable Segments]` in `c10/cuda/CUDACachingAllocator.cpp`
- [Expandable blocks in allocator (PR #96995)](https://github.com/pytorch/pytorch/pull/96995)

### NVIDIA

- [CUDA C++ Programming Guide — Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#virtual-memory-management) — `cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`

### Community deep dives (diagrams / summaries)

- [Caching allocator — LLM Infra Atlas](https://llm-infra-atlas.github.io/torch/06_caching_allocator/) — ASCII VA/PA figure, three non-merge cases, limits table
- [Day 11 · 显存管理 (安橙)](https://blog.ans20xx.com/posts/ai/day11/) — classic vs expandable figure narrative; knobs FAQ
- Related basics: [一文读懂 PyTorch 显存管理](https://zhuanlan.zhihu.com/p/486360176), [CudaCachingAllocator 剖析](https://zhuanlan.zhihu.com/p/678774654)
