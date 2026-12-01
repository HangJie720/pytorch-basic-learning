# device_mesh — DeviceMesh & DTensor

## Role

A 3D parallel job needs several process groups at once: one for data-parallel
sharding, one for tensor parallel inside a layer, one that replicates across
hosts. Building those groups by hand means hand-written rank lists and a new
NCCL communicator per list — easy to get the membership wrong, and a wrong
group hangs exactly like a missed collective.

**DeviceMesh** is an N-dimensional grid of ranks that creates those groups for
you. `init_device_mesh("cuda", (2, 4), mesh_dim_names=("dp", "tp"))` is eight
ranks, a `dp` group and a `tp` group, with the NCCL communicators allocated
once. Slicing (`mesh["tp"]`) reuses the parent communicators.

**DTensor** is a tensor plus a **placement** on that mesh:

| Placement | Meaning |
| --- | --- |
| `Shard(dim)` | this dimension is split across the mesh axis |
| `Replicate()` | every rank holds a full copy |
| `Partial()` | ranks hold unreduced pieces (a reduction still has to happen) |

An op on DTensors inserts the collective that moves one placement to another
(an all-gather to go from `Shard` to `Replicate`, a reduce-scatter to leave a
`Partial`). FSDP2 and tensor parallel are policies for *which* placements to
use; the mesh is the grid they name.

<img src="overview.png" width="640" alt="DeviceMesh overview" />

## How a mesh is used

1. `torchrun` starts one process per rank; `init_process_group` (or the mesh
   init path) brings up the default group.
2. `init_device_mesh` shapes those ranks into named dimensions.
3. A sub-mesh (`mesh["dp"]`) is the process group FSDP shards on; another
   (`mesh["tp"]`) is the group a row-parallel linear all-reduces on.
4. DTensor ops reshard automatically. The bytes still travel through
   ProcessGroup / NCCL — the mesh only decides **which ranks** are in the call.

Hybrid sharding (HSDP) is the two-dimensional case: shard inside a host,
replicate across hosts. One 2D mesh replaces two hand-built groups.

## What a mesh does *not* do

1. **Move bytes by itself.** A mesh is a directory of process groups. Nothing
   is sharded until a DTensor placement or an FSDP wrap says so.
2. **Train a model.** There is no optimizer and no schedule here. FSDP, TP,
   and pipeline are the users.
3. **Forgive a mismatched dim.** Every rank must build the same mesh shape.
   A rank that slices a different dimension enters a different collective and
   the job waits.
4. **Replace NCCL.** Collectives on a mesh dimension are the same
   AllGather / AllReduce / ReduceScatter as in [`../collectives/`](../collectives/).

## Cases

No case script in this folder yet. The small check is a 1D mesh, a `Shard`
on a weight, and the same bytes gathered with a manual `all_gather`.

## Upstream map

| Topic | Path |
| --- | --- |
| Mesh | `torch/distributed/device_mesh.py` (`init_device_mesh`) |
| DTensor | `torch/distributed/tensor/` |
| Users | [`../fsdp/`](../fsdp/) (`fully_shard`), tensor parallel |

## References

### Official / first-party

- [Getting started with DeviceMesh](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html) — N-D mesh, `get_group`, HSDP, slicing a sub-mesh
- [PyTorch Distributed overview](https://pytorch.org/tutorials/beginner/dist_overview.html) — DTensor and DeviceMesh as the sharding primitives under DDP / FSDP2 / TP
- [DTensor](https://pytorch.org/docs/stable/distributed.tensor.html) — `Shard` / `Replicate` / `Partial`, redistribute
- [`torch.distributed` — DeviceMesh](https://pytorch.org/docs/stable/distributed.html) — mesh API next to ProcessGroup
- [PyTorch 2.2 blog](https://pytorch.org/blog/pytorch2-2/) — DeviceMesh as the multi-dimensional process grid
- [torchcomms](https://pytorch.org/blog/torchcomms/) — newer communicator API with DeviceMesh interop
- Parent stack: [`../`](../) — the ProcessGroup each mesh dimension wraps
