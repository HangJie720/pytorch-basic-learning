# allocator (`CUDACachingAllocator`)

GPU tensors almost never call raw `cudaMalloc` / `cudaFree` on every
`torch.empty`. PyTorch’s **caching allocator**
(`c10/cuda/CUDACachingAllocator`) sits between ATen and the CUDA driver:
reuse freed blocks, stream-order frees, and optionally grow segments via
CUDA **virtual memory** APIs (`expandable_segments`).

This directory is split by **feature**, each with principle notes + diagrams
+ a smoke case:

| Subdir | Focus |
| --- | --- |
| [basics](basics/) | Hierarchy (segment / block / pools), accounting, malloc ladder, split/merge, multi-stream |
| [expandable_segments](expandable_segments/) | Classic vs VMM growth, `cuMem*` map/unmap, when fragmentation still remains |

**Suggested path:** read **basics** first, then **expandable_segments** (the
fix for cross-`cudaMalloc` “slivers” when shapes drift).

## Quick enable

```bash
# Prefer before first CUDA alloc in the process
export PYTORCH_ALLOC_CONF=expandable_segments:True
# alias still works:
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## Upstream anchors

| Topic | Path |
| --- | --- |
| Caching allocator | `c10/cuda/CUDACachingAllocator.cpp` / `.h` |
| Note [Expandable Segments] | header comment in `CUDACachingAllocator.cpp` |
| Config | `c10/cuda/CUDAAllocatorConfig.cpp` (`PYTORCH_ALLOC_CONF`) |
| Python API | `torch/cuda/memory.py` |
