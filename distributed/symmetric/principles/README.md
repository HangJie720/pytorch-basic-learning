# principles — one-sided symmetric memory

## Role

NCCL collectives are **two-sided**: every rank must enter `all_reduce` (or
friends) together. That is perfect for bulk gradient sync — and awkward when
only **one** rank needs data from a peer, or when a GPU kernel itself must
issue fine-grained puts while computing.

**Symmetric memory** is the PGAS-style answer inside PyTorch
(`torch.distributed._symmetric_memory`, alpha API). Each rank allocates a
buffer of the **same shape**; `rendezvous` exchanges handles so a rank can
**directly address** a peer’s allocation (CUDA P2P / NVLink today; NVSHMEM for
multi-node RDMA). Communication becomes **one-sided**: the initiator `put`s /
`get`s; the peer can stay passive until a **signal** says the data is ready.

## Picture

<img src="images/one_sided_vs_collective.jpg" width="640" alt="Collective vs symmetric one-sided" />

| | Collective (NCCL) | Symmetric memory |
| --- | --- | --- |
| Who participates | every rank, matching call | initiator; peer often passive |
| Primitive | AllReduce / AllGather / AlltoAll | put / get / signal / barrier |
| Launch | host enqueues bulk op on a stream | host or **in-kernel** (NVSHMEM Triton) |
| Best for | DP grads, FSDP RS+AG | custom peer exchange, MoE routes, fused gather-matmul |

## How it works

1. `enable_symm_mem_for_group(group_name)` — turn on the backend for this PG.
2. `t = symm_mem.empty(...)` — allocate a symmetric tensor on this device.
3. `hdl = symm_mem.rendezvous(t, group=...)` — exchange mappings → handle.
4. `hdl.get_buffer(peer, shape, dtype)` — view peer (or local) memory.
5. Write via the peer view (or `symm_mem.get` / NVSHMEM put ops), then
   `put_signal` / `wait_signal` (or `barrier`) before the consumer reads.

CUDA P2P must be available for the default intra-node backend
(`torch.cuda.can_device_access_peer`). See [`../../../cuda`](../../../cuda/) for
the P2P matrix smoke.

## Why this helps

- **Ultralow-latency** peer access without waiting for a matching collective.
- **Custom patterns** that NCCL’s fixed shapes do not express cleanly.
- **In-kernel communication** (NVSHMEM + Triton) so math and puts share one
  kernel — the direction of Async TP / MoE kernels in recent PyTorch releases.

## What it does *not* fix

1. **Not a drop-in AllReduce** — DP grads still belong to NCCL collectives.
2. **Requires peer mapping** — no P2P / no NVSHMEM → SKIP or fall back.
3. **API still alpha** — names and backends evolve (2.9 programming surface;
   2.14 one-sided `get`).
4. **Does not remove sync** — someone must still `wait_signal` / barrier before
   consuming remote writes.
5. **Expandable allocator IPC limits** — VMM expandable pointers are not
   CUDA-IPC shareable; see [`../../../allocator/expandable_segments`](../../../allocator/expandable_segments/).

## Cases

```bash
cd distributed/symmetric
./run_put_get.sh              # rank1 writes into rank0 + signal
./run_roundtrip.sh            # both ranks exchange via peer buffers
```

Principle notes (this directory) + runnable scripts live next to
[`../test_put_get.py`](../test_put_get.py) / [`../test_roundtrip.py`](../test_roundtrip.py).

## Upstream map

| Topic | Path |
| --- | --- |
| Python API | `torch/distributed/_symmetric_memory/` |
| Ops | `torch.ops.symm_mem.*` |
| Docs | [Symmetric Memory](https://pytorch.org/docs/stable/symmetric_memory.html) |
| Upstream tests | `test/distributed/test_symmetric_memory.py`, `test_nvshmem.py` |

## References

### Official

- [PyTorch Symmetric Memory](https://pytorch.org/docs/stable/symmetric_memory.html) — empty / rendezvous / get / NVSHMEM ops
- [PyTorch 2.9 Release — Symmetric memory programming](https://pytorch.org/blog/pytorch-2-9-release-blog/)
- [PyTorch 2.14 — one-sided `get`](https://pytorch.org/blog/pytorch-2-14-release-blog/)

### NVIDIA / PGAS

- [NVSHMEM Introduction](https://docs.nvidia.com/nvshmem/api/introduction.html)
- [NVSHMEM API](https://docs.nvidia.com/nvshmem/api/)
- [OpenSHMEM](http://openshmem.org/)

### Deep dives

- [NVSHMEM Deep Dive: one-sided vs NCCL (ZCache)](https://supercharleszhu.github.io/posts/2026-06-08-00/)
- Contrast: [collectives/principles](../../collectives/principles/)
