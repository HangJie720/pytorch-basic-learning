# distributed

## Role

One GPU is one process. Parameters, gradients, and activations that live on
another rank have to **move**, and they have to move in lockstep: if rank 2
enters `all_reduce` and rank 5 does not, NCCL waits forever. The hang is
almost always a **collective mismatch** (op, count, or dtype), not a slow
kernel.

`torch.distributed` is that transport. User code calls a collective
(`all_reduce`, `all_gather`, `reduce_scatter`, …) or a P2P `send` / `recv`.
`torch/distributed/distributed_c10d.py` checks the tensors and resolves a
**process group**. Under that, `c10d::ProcessGroup` is the abstract API —
“every rank in this group runs this op.” The concrete backend does the
bytes:

| Backend | Where it runs | What it is |
| --- | --- | --- |
| **NCCL** (`ProcessGroupNCCL`) | NVIDIA GPUs | `ncclAllReduce` and friends over NVLink / InfiniBand. Default for CUDA training |
| **Gloo** | CPU, and a GPU fallback | Useful for metadata and machines without NCCL. Not the GPU fast path |
| **RCCL / others** | Other vendors | Same ProcessGroup contract, different library |

NCCL’s own communicator is the same idea one level down: a set of ranks, and
a collective that **all** of them enter. Rings and trees are NCCL’s problem;
PyTorch’s problem is to pick the group and hand it tensors that agree.

Everything above this line — DDP’s gradient all-reduce, FSDP’s all-gather /
reduce-scatter, DTensor resharding, pipeline `send` / `recv` — is a **pattern
of these calls** plus a sharding policy. None of them bypass ProcessGroup.

The
[CUDA Graphs blog](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)
notes the one performance twist: NCCL kernels can be **captured** into a
graph so the launches stay clustered across ranks. Capture does not change
the contract (every rank, same op, same count).

## How a collective runs

1. `torch.distributed.all_reduce(...)` in Python (after `init_process_group`).
2. `distributed_c10d.py` validates shape and dtype, finds the process group
   (the default group, or the one you passed).
3. `c10d::ProcessGroup` virtual call.
4. `ProcessGroupNCCL` (typical) buckets / enqueues and issues `ncclAllReduce`
   on the group’s communicator.
5. Higher-level APIs compose those ops with autograd and sharding:
   FSDP all-gather before a layer and reduce-scatter after; pipeline stages
   `send` / `recv` activations; DTensor reshard is a collective chosen from
   the mesh dimension.

**Rules that prevent the hang:** every rank in the group calls the same
collective; counts and dtypes match; `root` is a rank id in that group, not a
CUDA device index. Launch with `torchrun`, which sets `RANK`, `WORLD_SIZE`,
and `LOCAL_RANK`.

## Architecture

<img src="images/distributed_architecture.jpg" width="640" alt="Distributed architecture from user collectives down to NCCL" />

<img src="images/distributed_call_stack.jpg" width="640" alt="Distributed collective call stack" />

## What this stack does *not* do

1. **Shard a model by itself.** `all_reduce` averages a full tensor. Parameter
   sharding is FSDP / DTensor; a mesh only *names* the groups those APIs use.
2. **Pick a backend for you beyond the default.** CUDA training wants NCCL.
   Gloo will run and will not saturate the GPU.
3. **Forgive a divergent rank.** One missed collective stalls the job. Graphs
   and `torch.compile` do not relax that.
4. **Replace c10d overnight.** [torchcomms](https://pytorch.org/blog/torchcomms/)
   is a newer communicator API that can back the same collectives and
   DeviceMesh. This tree’s cases still go through `torch.distributed` and
   ProcessGroup.

## Contents

| Subdir | Focus |
| --- | --- |
| [collectives](collectives/) | Two-sided NCCL — [principles](collectives/principles/) + eight-op catalog/smokes |
| [symmetric](symmetric/) | One-sided PGAS — [principles](symmetric/principles/) + put/get / round-trip cases |
| [fsdp](fsdp/) | Shard params, grads, and optimizer state; AllGather / ReduceScatter instead of a full AllReduce |
| [device_mesh](device_mesh/) | N-D rank grid and DTensor placements — the substrate under FSDP2 and tensor parallel |
| [pipelining](pipelining/) | Split a deep model into stages; micro-batch schedule over P2P `send` / `recv` |
| [rpc](rpc/) | Remote function calls and distributed autograd for irregular (non-SPMD) graphs |
| [checkpoint](checkpoint/) | Save and load **sharded** state dicts in parallel; reshard when the world size changes |

**Suggested path:** start with [collectives/principles](collectives/principles/)
(the two-sided contract), then [symmetric/principles](symmetric/principles/)
(one-sided), then FSDP / mesh / pipeline, which
only reuse those primitives. Checkpoint is how a sharded run actually
restarts. RPC is the other shape of “distributed” — remote calls, not a
collective.

## Upstream map

| Topic | Path |
| --- | --- |
| Python API | `torch/distributed/` |
| c10d | `torch/csrc/distributed/c10d/` |
| NCCL backend | `ProcessGroupNCCL.*` |
| DeviceMesh / DTensor | `torch/distributed/device_mesh.py`, `torch/distributed/tensor/` |
| FSDP2 | `torch/distributed/fsdp/` (`fully_shard`) |
| Symmetric memory | `torch/distributed/_symmetric_memory` |

## References

### Official / first-party

- [PyTorch Distributed overview](https://pytorch.org/tutorials/beginner/dist_overview.html) — DDP vs FSDP2 vs TP / PP, and where c10d sits
- [Writing distributed applications](https://pytorch.org/tutorials/intermediate/dist_tuto.html) — `init_process_group`, collectives, point-to-point
- [`torch.distributed`](https://pytorch.org/docs/stable/distributed.html) — ProcessGroup, backends, collectives API
- [Getting started with DDP](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html) — the all-reduce baseline FSDP decomposes
- [Introducing PyTorch FSDP](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/) — AllGather + ReduceScatter in place of AllReduce
- [Getting started with FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) — `fully_shard` on DTensor
- [Getting started with DeviceMesh](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html) — N-D mesh, sub-meshes, HSDP
- [PyTorch 2.2 blog — DeviceMesh](https://pytorch.org/blog/pytorch2-2/) — mesh as the multi-dimensional process grid
- [torchcomms: a modern PyTorch communications API](https://pytorch.org/blog/torchcomms/) — communicator API beside c10d, including DeviceMesh interop
- [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) — NCCL collectives inside a graph
- Release notes: [2.13](https://pytorch.org/blog/pytorch-2-13-release-blog/) · [2.14](https://pytorch.org/blog/pytorch-2-14-release-blog/)

### NVIDIA

- [NCCL user guide — overview](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) — communicators, ranks, and why every rank enters the collective
- [NCCL user guide — collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) — AllReduce, AllGather, ReduceScatter, and the rest (diagrams used in [`collectives/`](collectives/))
