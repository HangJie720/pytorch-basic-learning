# principles — two-sided collectives

## Role

Data-parallel training needs every replica to apply the **same** gradient
update. The primitive that does that is **AllReduce**: each rank contributes a
buffer, they are combined element-wise (usually sum), and **every** rank ends
with the identical result.

That contract is **two-sided**. Every participating process must enter the
**same** collective, in the **same order**, with the **same** element count and
dtype. Miss one rank or mismatch `N` and the job **hangs** — NCCL is waiting at
a starting line that never fills.

Under PyTorch this is not “call NCCL from Python.” It is:

```text
torch.distributed.*  →  distributed_c10d.py  →  ProcessGroup  →  ProcessGroupNCCL
                                                              →  ncclAllReduce / …
```

NCCL then picks a **ring** or **tree** algorithm (and protocols / channels)
based on message size and topology. You rarely pick the algorithm yourself;
you pick the **collective shape** (AllReduce vs ReduceScatter+AllGather, …).

## Picture

<img src="images/two_sided_stack.jpg" width="640" alt="ProcessGroup to NCCL stack and identities" />

## How a call runs

1. `torchrun` injects `RANK` / `WORLD_SIZE` / `LOCAL_RANK` / master addr.
2. `dist.init_process_group("nccl")` builds the default process group.
3. `torch.cuda.set_device(local_rank)` — without this, every process may pile
   onto `cuda:0`.
4. `dist.all_reduce(t)` (or broadcast / all_gather / …) validates tensors and
   dispatches into c10d.
5. `ProcessGroupNCCL` enqueues work on a CUDA stream (often async). Host
   progress / `wait()` completes when the collective finishes.

Parent call-stack figure: [`../../images/distributed_call_stack.jpg`](../../images/distributed_call_stack.jpg).

## Identities that unlock training libraries

| Identity | Why it matters |
| --- | --- |
| `Reduce + Broadcast = AllReduce` | Full result only on root, then fan-out |
| `ReduceScatter + AllGather = AllReduce` | FSDP / ZeRO: keep shards, gather only when needed |
| Ring AllReduce | Bandwidth-optimal ≈ RS then AG on buffer chunks |

So FSDP is not “a different network stack” — it is **AllReduce split in half**
so each rank keeps only its parameter / grad shard between layers.

## Eight primitives (catalog)

Full official + case diagrams live in the [parent README](../README.md):

AllReduce · Broadcast · Reduce · AllGather · ReduceScatter · AlltoAll · Gather · Scatter.

## What collectives do *not* fix

1. **Hangs from misuse** — missing rank, wrong `N`/dtype, divergent op order.
2. **Activation / optimizer memory** — that is checkpointing / FSDP / ZeRO
   sharding of *state*, not the collective itself.
3. **Irregular peer traffic** — MoE routes, fused peer gathers: prefer
   [symmetric memory](../../symmetric/) / NVSHMEM one-sided put/get.
4. **Single-GPU correctness** — collectives assume a healthy process group.

## Cases

Flexible AllReduce (any `nproc_per_node ≥ 2` — easier than the 8-GPU catalog):

```bash
cd distributed/collectives/principles
./run_allreduce.sh                 # default: 2 GPUs
NPROC_PER_NODE=4 ./run_allreduce.sh --N 4096
```

Eight-rank per-op smokes (catalog):

```bash
cd distributed/collectives
./run_allreduce.sh    # expects 8 GPUs by default
```

## Upstream map

| Topic | Path |
| --- | --- |
| Python API | `torch/distributed/distributed_c10d.py` |
| ProcessGroup | `torch/csrc/distributed/c10d/ProcessGroup.*` |
| NCCL backend | `ProcessGroupNCCL.*` → `ncclAllReduce` / … |

## References

### Official

- [PyTorch Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [torch.distributed collectives](https://pytorch.org/docs/stable/distributed.html)
- [NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) — diagrams used in the ops catalog

### NVIDIA / algorithms

- [Fast Multi-GPU collectives with NCCL](https://developer.nvidia.com/blog/fast-multi-gpu-collectives-nccl/)
- [Massively Scale Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/) — ring vs double binary tree
- [Understanding NCCL Tuning](https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/)

### Deep dives

- [All-Reduce in depth: ring, tree, busbw (Belgavi.AI)](https://aicassindra.com/blogs/gpu/nccl_all_reduce.html)
- [LLM Lab Notes 01: init_process_group → all_reduce](https://ai-hpc.org/en/guide/12-training/llm-lab-01-ddp-basics)
- [Demystifying NCCL (arXiv)](https://arxiv.org/html/2507.04786v2)
- CN: [一文读懂 NCCL 八大集合通信原语](https://mp.weixin.qq.com/s?__biz=MzkxNDQ5MTI2OA==&mid=2247487813&idx=1&sn=de38842ba5735b88ab837d2512bea005) · [阿里云八种通信原语](https://developer.aliyun.com/article/1665180)
