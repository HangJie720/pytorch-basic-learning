# basics — caching pools, split/merge, accounting

## Role

Between ATen and the CUDA driver, `DeviceCachingAllocator` keeps freed blocks
in process-local **pools** so the next similar-sized allocation avoids a driver
round-trip. Frees are **stream-ordered**: a block is not reused until the
allocating stream (and any `record_stream` users) are done.

That design raises what `nvidia-smi` shows (cached memory still looks “used”)
and is why you can **OOM while “enough” memory looks free**: free bytes may be
fragmented across non-adjacent blocks or separate `cudaMalloc` segments.

## Core idea: fragmentation

Need **800 MiB**. Two **500 MiB** free regions that are **not address-contiguous**
cannot satisfy the request; the same 1000 MiB as one contiguous free region can.
**Split/merge** coalesce holes — but only **inside one segment**. Two separate
10 MiB free segments still cannot become one 12 MiB allocation (see
[expandable_segments](../expandable_segments/) for the VMM fix to that case).

<img src="images/allocator_architecture.jpg" width="640" alt="Hierarchy, accounting, fragmentation" />

## Hierarchy

| Layer | Meaning |
| --- | --- |
| **DeviceCachingAllocator** | One caching state per GPU |
| **BlockPool** | Free blocks in a `std::set` ordered by `(stream → size → addr)`; **small** vs **large** |
| **Segment** | Contiguous region from the driver (`cudaMalloc` or expandable `cuMem*`) |
| **Block** | Unit for a Tensor Storage: `(stream, size, ptr)` + `prev`/`next` for splits |

Address-adjacent blocks from the same segment form a **doubly linked list** →
**O(1)** neighbor checks on free (cheap in-segment defrag).

## Accounting

| Counter | API | Meaning |
| --- | --- | --- |
| **allocated** | `memory_allocated` | Live Tensor storages |
| **cached** | (implied) | Free Blocks still held by the allocator |
| **reserved** | `memory_reserved` | `allocated + cached` |
| **nvidia-smi** | driver | ≈ CUDA context + reserved (+ other users) |

`del tensor` drops allocated, usually **not** reserved.
`empty_cache()` may `cudaFree` **non-split** free segments. With multiple
GPU users on one card, call it explicitly — in-process OOM retry only runs when
**device** free memory is exhausted.

## Segment size (`get_allocation_size`)

Requests round to **512 B**, then:

| Requested `size` | Segment `alloc_size` | Pool |
| --- | --- | --- |
| ≤ 1 MiB | **2 MiB** | small |
| 1 MiB … &lt; 10 MiB | **20 MiB** | large |
| ≥ 10 MiB | round up to **2 MiB** | large |

## Alloc path (retry ladder)

1. **`get_free_block`** — best-fit on this stream’s pool (`max_split_size_mb` may
   refuse to carve oversized free Blocks for tiny needs).
2. **IPC free callbacks** — then retry pool.
3. **`alloc_block`** — `cudaMalloc` or expandable map.
4. **`release_available_cached_blocks`** — free some large unsplit Blocks, retry.
5. **`release_cached_blocks`** — same helper as `empty_cache()`, retry.
6. Else **CUDA OOM** (`Tried to allocate … allocated … free … reserved`).

<img src="images/allocator_alloc_path.jpg" width="640" alt="Alloc size rules, malloc ladder, stream free" />

## Split, merge, `max_split_size_mb`

After obtaining a Block, **`should_split`** may cut it (small: remaining ≥ 512 B;
large: ≥ 1 MiB; and size ≤ `max_split_size_mb`). Remainder re-enters the free
pool. On free, idle neighbors **`try_merge_blocks`**.

`max_split_size_mb` means: **do not shatter** very large free Blocks for small
requests — leave them for the next large alloc. It is **not** a Tensor size cap.

## Stream-ordered free & `record_stream`

Blocks remember their allocation stream. Multi-stream use requires
`tensor.record_stream(other)` so events delay reuse until those streams finish.

## Observability (pointers)

| API | Use |
| --- | --- |
| `memory_stats` / `memory_summary` | counters, inactive split bytes |
| `_record_memory_history` + `_dump_snapshot` | → [memory_viz](https://pytorch.org/memory_viz) |
| profiler `export_memory_timeline` | categorized timeline |

Block free ≠ `cudaFree`; only releasing a **segment** returns HBM to CUDA.

## Cases

```bash
cd allocator/basics
python case_caching_stats.py
```

## References

- [一文读懂 PyTorch 显存管理机制](https://zhuanlan.zhihu.com/p/486360176) — Block/BlockPool, five-step malloc, split/merge, OOM fields
- [Pytorch 1.6 CudaCachingAllocator 剖析](https://zhuanlan.zhihu.com/p/678774654) — 2/20 MiB rules, pools, `record_stream`, `empty_cache` myths
- [PyTorch 显存可视化与 Snapshot](https://zhuanlan.zhihu.com/p/677203832) — memory_viz / profiler timeline
- [CUDA semantics — memory management](https://pytorch.org/docs/stable/notes/cuda.html)
- [Understanding CUDA Memory Usage](https://pytorch.org/docs/stable/torch_cuda_memory.html)
- Next: [expandable_segments](../expandable_segments/)
