# cudagraph (`torch.cuda.CUDAGraph`)

## Role

A step of small kernels is often **CPU-bound**: the GPU finishes a kernel,
then sits idle while Python, the dispatcher, and the driver prepare the next
launch. Those gaps dominate when each kernel is only a few microseconds.

**CUDA Graphs** (CUDA 10+) record that sequence once and replay it with a
single **`cudaGraphLaunch`**. The CPU pays one submit; the GPU runs the same
kernels back-to-back. PyTorch exposes this via stream capture
(`torch.cuda.CUDAGraph`, `torch.cuda.graph`, `make_graphed_callables`) and can
also emit graphs from **Inductor** under `torch.compile` when shapes and
addresses stay fixed.

From the official
[Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)
blog:

- Work issued to a **capturing stream** is recorded, not executed for real.
- Each **replay** runs the same kernels with the **same arguments / addresses**.
- You refresh inputs by writing new data into those fixed buffers between
  replays.
- Main win: elide CPU overhead when the GPU region is otherwise CPU-bound.
- NCCL collectives can participate so multi-GPU launches stay tightly
  clustered (less jitter across ranks).

## Eager vs graph (official blog figure)

The blog’s Figure 1 is the picture: many launches leave **GPU idle gaps**;
one graph launch packs the same kernels with those gaps removed.

<img src="images/fig_eager_vs_graph.png" width="640" alt="Eager many launches vs CUDA Graph single launch (PyTorch blog)" />

<p><em>Source:
<a href="https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/">Accelerating PyTorch with CUDA Graphs</a>
(PyTorch Blog).</em></p>

With NCCL support, compute + collective launches can sit inside the same
captured graph so ranks stay synchronized without extra host-side jitter:

<img src="images/fig_nccl_in_graph.png" width="640" alt="NCCL collectives inside CUDA Graphs (PyTorch blog)" />

<p><em>Same blog — NCCL-in-graph timeline.</em></p>

<img src="images/cuda_graph_architecture.jpg" width="640" alt="CUDA Graph capture and replay lifecycle" />

## Warm-up, capture, replay

1. **Warm up** outside capture. The first iterations allocate, pick cuDNN
   algorithms, and fill the caching pool. Recording those would bake a
   one-time path into the graph.
2. **`capture_begin`** / `torch.cuda.graph(...)` puts the stream in capture
   mode. Kernels are recorded, not launched for effect.
3. Run the **static** region: same shapes, no data-dependent branch, no
   surprise CPU sync.
4. **`capture_end`** instantiates a `cudaGraphExec_t`.
5. Later: write new values into the **same** input storage → `graph.replay()`
   → read the **same** output storage.

The case does exactly that: three warm-up iters on a side stream, capture
`Linear → ReLU → Linear` into `static_y`, `copy_` a new `static_x`, replay,
compare to eager.

## Constraints — static addresses and the private pool

Replay does not “run the module again.” It relaunches the recorded kernels at
the **pointers captured the first time**. Anything that allocates, frees, or
moves a storage inside the region changes an address and the replay is wrong
or illegal.

PyTorch’s caching allocator therefore switches the capturing stream onto a
**private pool** for the duration of capture:

- Blocks reserved there are not recycled by later `empty_cache` / frees in the
  default pool, so the captured pointers stay mapped.
- The pool is per graph (or shared via `graph_pool_handle` / `pool=`). It is
  **not** the process-wide pool from
  [`../allocator/basics`](../allocator/basics/).
- [Expandable segments](../allocator/expandable_segments/) grow a pool by mapping
  physical pages into one VA. A graph private pool is still its own segment
  space: a full free *between* captures can merge inside that pool, but a
  replay cannot remap or reallocate. Static addresses remain the rule.

Other capture rules that fall out of the same fact:

- Shapes are fixed. A new batch size is a new capture (or a static max plus a
  mask you built yourself).
- Host sync inside the region (`.item()`, `print` of a GPU tensor, allocator
  growth) is not capturable.
- CPU-side control flow is whatever it was during capture. The graph will not
  take the other branch later.
- RNG and CPU ops need the graph-safe variants; a host RNG draw is not
  replayed as “new randomness” unless you planned for it.

## Relation to `torch.compile`

| `torch.compile` mode | Graphs |
| --- | --- |
| `"default"` | Kernels only, unless inductor config turns graphs on |
| `"reduce-overhead"` | Wraps static regions in CUDA graphs to cut launch gaps |
| `"max-autotune"` | Autotune **and** graphs (longest compile) |
| `"max-autotune-no-cudagraphs"` | Autotune, skip capture — use when mutation or addresses are not stable |

Inductor’s **cudagraph trees** keep a family of related graphs plus allocator
checkpoints between captures. Regions that mutate inputs in ways that break
pointer stability need `max-autotune-no-cudagraphs` or an explicit static-buffer
pattern (see the generative-AI IV post).

## What graphs do *not* fix

1. **A GPU-bound step.** If the device is already full, deleting launch gaps
   does nothing. The win is the idle bubbles between short kernels.
2. **A new shape or a new address.** Replay is the captured kernels on the
   captured storages. Changing either means a new capture.
3. **Data-dependent control flow and CPU sync** inside the region.
4. **First-run cost.** Warm-up plus instantiate is expensive (hundreds of
   microseconds and up). Graphs pay off when the same exec replays many times.
5. **Fragmentation of the default pool.** The private pool isolates captured
   addresses; it does not merge holes in the eager pool. See
   [`../allocator/basics`](../allocator/basics/) and
   [`../allocator/expandable_segments`](../allocator/expandable_segments/).
6. **Later autotune.** The cuDNN / Triton choice is frozen at capture.
7. **Work on other streams.** Only ops issued to the capturing stream are in
   the graph. NCCL can be included (blog figure above); a collective you
   launch elsewhere is not.

## Cases

`case_cudagraph_basic.py` — capture a tiny CUDA MLP once, replay after an
in-place input update, compare to eager. Prints `SKIP` when CUDA is missing.

```bash
cd cudagraph
python case_cudagraph_basic.py
```

## Upstream map

| Topic | Path |
| --- | --- |
| Python API | `torch/cuda/graphs.py`, `torch.cuda.graph`, `make_graphed_callables` |
| C++ / bindings | `torch/csrc/cuda/Graph.cpp`, `CUDAGraph.h` |
| Private pool | caching allocator graph pool in `c10/cuda/CUDACachingAllocator.cpp` |
| Inductor | `torch/_inductor/cudagraph_trees.py`, cudagraph partitioning |

## References

### Official / first-party

- [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) — stream capture, replay, NCCL-in-graph, DLRM speedups (figures above)
- [Accelerating Generative AI with PyTorch IV](https://pytorch.org/blog/accelerating-generative-ai-4/) — compile + CUDA Graph pointer / shape constraints, when to skip graphs
- [`torch.cuda.CUDAGraph`](https://pytorch.org/docs/stable/generated/torch.cuda.CUDAGraph.html) — `capture_begin` / `capture_end` / `replay`
- [`torch.cuda.graph`](https://pytorch.org/docs/stable/generated/torch.cuda.graph.html) — context-manager capture
- [`torch.cuda.make_graphed_callables`](https://pytorch.org/docs/stable/generated/torch.cuda.make_graphed_callables.html) — wrap modules / functions for replay
- [CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html) — graphs, caching allocator, private pools
- [CUDA Graph Trees (Inductor)](https://pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html) — compile-side graph management

### NVIDIA

- [Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/) — why short kernels are launch-bound; `cudaStreamBeginCapture` → `cudaGraphInstantiate` → `cudaGraphLaunch`
- [CUDA Programming Guide — CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) — capture, instantiate, launch
- [CUDA C++ Programming Guide — Graph Execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#graph-execution) — `cudaStreamBeginCapture` / `cudaGraphLaunch`
- [CUDA Best Practices — Graphs](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#graph) — when a graph helps
