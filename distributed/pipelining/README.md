# pipelining — Pipeline parallelism

## Role

FSDP shards a layer across ranks, but every rank still walks the **whole
depth** of the model, and the live activations for that walk still sit on the
device. When the stack of layers is the problem — a deep net whose stages fit
individually but not together — split the module into **stages**, one stage
per rank (or per rank group).

Rank 0 runs layers `0..k`, then **sends** the activation. The next rank
receives it and runs the next chunk. Backward is the same pipe in reverse:
gradients `recv` / `send` upstream. A single batch would leave most ranks idle
(the pipeline **bubble**), so the batch is cut into **micro-batches** that
fill the pipe.

Two schedules you will actually see:

| Schedule | Order | Bubble |
| --- | --- | --- |
| **GPipe** | all forwards, then all backwards | about one pipeline fill per batch |
| **1F1B** | interleave forward and backward once the pipe is full | smaller; memory holds fewer in-flight activations |

`torch.distributed.pipelining` (the library that followed PiPPy) builds the
stage split and the schedule. The bytes are ordinary P2P `send` / `recv` on a
process group — the same NCCL path as [`../collectives/`](../collectives/),
just point-to-point instead of a collective.

<img src="overview.png" width="640" alt="Pipelining overview" />

## How a step moves

1. Trace or partition the model into stages; each rank builds **only its
   stage**.
2. Split the batch into micro-batches.
3. The schedule issues forward sends down the pipe and backward sends up.
4. The last stage computes loss; gradients flow back to stage 0.
5. Each rank’s optimizer steps its own stage’s parameters.

A pipeline dimension is often one axis of a [DeviceMesh](../device_mesh/); the
other axes can still FSDP-shard or tensor-parallelize **inside** a stage.

## What pipelining does *not* fix

1. **The bubble.** Too few micro-batches and most of the step is ranks waiting
   for the pipe to fill. More micro-batches shrink the bubble and raise
   activation memory for whatever is in flight.
2. **A stage that does not fit.** Splitting by layer count is not the same as
   splitting by FLOPs or by memory. One oversized layer still needs tensor
   parallel, not another pipeline cut through it.
3. **Load imbalance.** The slowest stage sets the step time. The schedule
   cannot hide a stage that is twice as heavy as its neighbors.
4. **Collective mistakes.** Every micro-batch `send` needs a matching `recv`
   on the peer rank, same shape and dtype. A mismatched schedule hangs the
   same way a mismatched `all_reduce` does.

## Cases

No case script in this folder yet. The small check is a two-stage
`Sequential` on two GPUs, two micro-batches, and a loss that matches the
single-GPU module.

## Upstream map

| Topic | Path |
| --- | --- |
| Library | `torch/distributed/pipelining/` |
| Schedule | GPipe / 1F1B schedule classes in that package |
| Transport | `send` / `recv` on a ProcessGroup ([`../`](../)) |

## References

### Official / first-party

- [Pipeline parallelism](https://pytorch.org/docs/stable/distributed.pipelining.html) — `torch.distributed.pipelining`: stages, schedules, split
- [PyTorch Distributed overview](https://pytorch.org/tutorials/beginner/dist_overview.html) — where pipeline parallel sits next to FSDP2 and tensor parallel
- [Introduction to pipelining (tutorial)](https://pytorch.org/tutorials/intermediate/pipelining_tutorial.html) — stage split and a micro-batch schedule
- [PiPPy](https://github.com/pytorch/PiPPy) — the earlier pipeline compiler this API grew from
- Parent stack: [`../`](../) — ProcessGroup P2P under the schedule
