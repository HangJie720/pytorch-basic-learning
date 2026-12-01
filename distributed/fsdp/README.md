# fsdp — Fully Sharded Data Parallel

## Role

DDP gives every rank a **full copy** of the parameters, the gradients, and the
optimizer state, then `all_reduce`s the gradients. That replica is the first
thing that stops fitting: Adam alone is roughly two extra copies of the
weights (moments), on top of the parameters and the grads.

FSDP shards those three across the data-parallel group. Between layers a rank
holds only its **slice**. Before the layer runs, an **AllGather** rebuilds the
full parameter; after the forward (and again around backward) the unsharded
copy is freed. Backward ends in a **ReduceScatter** that leaves each rank with
only its gradient shard, and the optimizer step touches only that shard. Peak
memory for parameters moves toward `1/N`, paid for with a collective on every
wrapped layer.

FSDP2 (`fully_shard`) is the current API: sharded parameters are **DTensor**s
on a [DeviceMesh](../device_mesh/). The older `FullyShardedDataParallel`
wrapper is the same AllGather / ReduceScatter idea on flat tensors. Both sit
on the collectives in [`../collectives/`](../collectives/).

<img src="overview.png" width="640" alt="FSDP overview" />

## How a layer runs

| Phase | Collective | What each rank holds |
| --- | --- | --- |
| Between layers | — | parameter shard, grad shard, optimizer shard |
| Before forward / backward | **AllGather** | full parameter for this unit only |
| After the op | (free the unsharded copy) | back to the shard |
| End of backward | **ReduceScatter** | local grad shard |
| Optimizer step | — | update the local shard |

DDP’s all-reduce **is** a reduce-scatter plus an all-gather. FSDP keeps the
result scattered instead of reassembling the full gradient on every rank.

FSDP2 wrapping is per unit, then the root: `fully_shard` each transformer
block, then `fully_shard` the root module, and **then** construct the
optimizer. The root groups parameters that were not already wrapped so they
still communicate together.

## What FSDP does *not* fix

1. **Activation memory.** The forward still materializes activations on each
   rank. That is activation checkpointing, or pipeline / tensor parallel —
   not FSDP.
2. **A single layer larger than one GPU.** AllGather has to place the full
   parameter somewhere. A huge linear wants tensor parallel
   ([`../device_mesh/`](../device_mesh/)), not a finer FSDP shard of a tensor
   that cannot be gathered.
3. **The collective itself.** Every rank must enter the same AllGather /
   ReduceScatter. A divergent wrap pattern hangs NCCL the same way a divergent
   `all_reduce` does.
4. **Checkpointing a full `state_dict` on rank 0.** Sharded state wants
   [distributed checkpoint](../checkpoint/), which can reshard on load.

## Cases

No case script in this folder yet. The traffic to compare against is DDP’s
all-reduce versus one AllGather + one ReduceScatter on a single `Linear`.

## Upstream map

| Topic | Path |
| --- | --- |
| FSDP2 | `torch.distributed.fsdp.fully_shard`, `torch/distributed/fsdp/` |
| FSDP1 | `torch.distributed.fsdp.FullyShardedDataParallel` |
| Collectives used | `all_gather`, `reduce_scatter` in [`../collectives/`](../collectives/) |
| Mesh | [`../device_mesh/`](../device_mesh/) |

## References

### Official / first-party

- [Introducing PyTorch Fully Sharded Data Parallel (FSDP)](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/) — why AllGather + ReduceScatter replaces DDP’s AllReduce
- [Getting started with FSDP2](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) — `fully_shard` per layer then root, DTensor shards, what FSDP2 changes vs FSDP1
- [FSDP API](https://pytorch.org/docs/stable/fsdp.html) — wrapping, prefetch, and the sharded state dict
- [PyTorch Distributed overview](https://pytorch.org/tutorials/beginner/dist_overview.html) — when to pick FSDP2 vs DDP vs tensor / pipeline parallel
- Parent stack: [`../`](../) — ProcessGroup / NCCL under these collectives
