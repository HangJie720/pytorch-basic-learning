# checkpoint — Distributed checkpoint

## Role

`torch.save` wants a **full** state dict in one process. Under FSDP or tensor
parallel that dict does not exist on any rank: each process owns a shard of
the parameters and of the optimizer moments. Gathering everything to rank 0
spikes memory (often past the point the training step itself fit) and writes
one file while every other rank waits.

`torch.distributed.checkpoint` (DCP) saves the shards **in parallel**. Each
rank writes the slice it already holds. A planner records how those slices map
back onto the logical tensor, so a later job with a **different world size**
can reshard on load — 8 ranks saved, 4 ranks resumed — without a manual
merge.

Load is in place. You construct the model, shard it the way this job is
sharded, take `model.state_dict()` as the storage, and DCP fills those tensors
from the checkpoint directory. That is the opposite of `torch.load`, which
returns a new dict and does not know about placements.

<img src="overview.png" width="640" alt="Checkpoint overview" />

## How a save / load moves

1. Build the same parallel model you train (FSDP2 `fully_shard`, or a DTensor
   placement on a [DeviceMesh](../device_mesh/)).
2. `dcp.save(state_dict, checkpoint_id=dir)` — at least one file per rank, plus
   metadata the planner needs to restitch.
3. On resume, allocate the model **first** (the new mesh, the new world size).
4. `dcp.load(model.state_dict(), checkpoint_id=dir)` copies bytes into that
   storage and reshards to the placements it finds.
5. Optimizer state goes through the same path (`state_dict` helpers under
   `torch.distributed.checkpoint` know FSDP / DTensor names).

Save at a step boundary, after the optimizer step, so parameters and moments
match. An async save overlaps IO with the next step only if the CPU copy being
written is not mutated underneath it.

## What DCP does *not* fix

1. **Training.** It does not shard, communicate, or step. It stores whatever
   placement [FSDP](../fsdp/) or DTensor already produced.
2. **A model you have not built yet.** Load needs preallocated storages and
   their sharding info. There is no “path in, full module out” equivalent of
   `torch.load` for a sharded dict.
3. **A mismatched logical state dict.** Keys and tensor ranks still have to
   line up with the module you constructed. Resharding changes **how many
   ranks** hold a tensor, not the module structure.
4. **A consistent step by magic.** Saving mid-step, or freeing the CPU staging
   buffer of an async save early, writes a checkpoint the next job will load
   faithfully — and that checkpoint is still torn.

## Cases

No case script in this folder yet. The small check is save a sharded `Linear`
from N ranks and load it under the same N (then, if you have the GPUs, under
a different N).

## Upstream map

| Topic | Path |
| --- | --- |
| Save / load | `torch/distributed/checkpoint/` (`dcp.save`, `dcp.load`) |
| State dict helpers | `torch.distributed.checkpoint.state_dict` |
| Planner | `DefaultSavePlanner` / `DefaultLoadPlanner` |
| Producers | [`../fsdp/`](../fsdp/), [`../device_mesh/`](../device_mesh/) |

## References

### Official / first-party

- [Getting started with Distributed Checkpoint (DCP)](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html) — parallel save, in-place load, reshard across world sizes, how this differs from `torch.save`
- [Distributed checkpoint API](https://pytorch.org/docs/stable/distributed.checkpoint.html) — planners, storage readers/writers, `Stateful`
- [Getting started with FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) — the sharded parameters DCP is meant to persist
- [PyTorch Distributed overview](https://pytorch.org/tutorials/beginner/dist_overview.html) — where checkpointing sits next to the parallelism APIs
- Parent stack: [`../`](../) — ProcessGroup under the trainers that produce these shards
