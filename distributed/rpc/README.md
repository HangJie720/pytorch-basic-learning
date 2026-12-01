# rpc — RPC & distributed autograd

## Role

Collectives assume every rank runs the **same program** and enters the same
op. Some graphs are not like that: a worker holds an embedding table, another
runs the policy, a third updates a replay buffer. The caller wants to **invoke
a function on a remote process** and, on the way back, have autograd cross
that process boundary.

`torch.distributed.rpc` is that path. `rpc_sync` / `rpc_async` run a function
on a named worker and return a value. `remote` returns an **RRef** — a
reference to a tensor or module that still lives on the owner, so later RPCs
can touch it without shipping the storage home. **Distributed autograd**
records those remote calls in a context manager and, on `backward`, sends the
gradient RPCs along the recorded edges.

This is a different shape from FSDP or NCCL collectives. Large-model training
in the rest of this tree stays SPMD (everyone enters `all_reduce`). RPC is for
the irregular graph: parameter servers, RL, embedding lookups on a dedicated
worker.

<img src="overview.png" width="640" alt="RPC overview" />

## How a call runs

1. `init_rpc` on every worker (names, backend, world). The backend may be
   TensorPipe; it is **not** `ProcessGroupNCCL`.
2. The caller invokes `rpc_sync(worker, fn, args=(...))`.
3. The callee runs `fn` in its own address space and returns picklable results
   (tensors are copied unless you pass an RRef).
4. Inside `dist_autograd.context()`, remote ops are stitched into one autograd
   graph. `backward` issues the gradient RPCs; the local optimizer only sees
   the grads that landed here.

A remote `nn.Linear` is the same idea one level up: the module object lives on
the callee, the caller holds an RRef, forward is an RPC, backward is a
distributed-autograd edge.

## What RPC does *not* fix

1. **SPMD training throughput.** An all-reduce of gradients is a collective.
   Replacing it with a fan-in of RPCs to rank 0 is a parameter server, and it
   is slower than NCCL for the dense synchronous case FSDP / DDP already cover.
2. **A shard you did not design.** RPC does not split a parameter. Ownership is
   wherever the object was created. Sharded transformers want
   [FSDP](../fsdp/) and [DeviceMesh](../device_mesh/).
3. **Both sides being present.** The callee must be alive and in the RPC
   group. There is no “this rank just did not call all_reduce” equivalent —
   the caller blocks on that worker.
4. **CUDA-graph capture.** A remote call is a host round-trip, so it stays
   outside the kernel sequence recorded in [`../../cudagraph`](../../cudagraph/).

## Cases

No case script in this folder yet. The small check is two processes, one
`rpc_sync` of an add, then a remote `Linear` forward under a distributed
autograd context.

## Upstream map

| Topic | Path |
| --- | --- |
| RPC | `torch/distributed/rpc/` |
| RRef | `torch.distributed.rpc.RRef` |
| Distributed autograd | `torch.distributed.autograd` |
| Contrast | collectives and ProcessGroup in [`../`](../) |

## References

### Official / first-party

- [Getting started with RPC](https://pytorch.org/tutorials/intermediate/rpc_tutorial.html) — `rpc_sync`, `remote`, RRef, a first worker pair
- [Distributed RPC framework](https://pytorch.org/docs/stable/rpc.html) — APIs, initialization, and the distributed autograd section
- [PyTorch Distributed overview](https://pytorch.org/tutorials/beginner/dist_overview.html) — parallelism APIs that SPMD training uses instead of RPC
- Parent stack: [`../`](../) — ProcessGroup collectives, the other distributed shape
