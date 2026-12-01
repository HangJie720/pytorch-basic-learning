# symmetric — Symmetric Memory

Parent: [`../`](../).

| Subdir / artifact | Focus |
| --- | --- |
| [principles](principles/) | One-sided PGAS story, vs NCCL collectives, lifecycle, refs |
| `test_put_get.py` | Rank1 writes into rank0 + signal |
| `test_roundtrip.py` | Bidirectional put + signal |

**Start here for the story:** [`principles/`](principles/). Two-sided bulk sync lives in [`../collectives/`](../collectives/).

## Mental model (short)

Collectives (`AllReduce`, …) are **two-sided**: every rank enters the same op.  
**Symmetric memory** maps same-shaped buffers so a rank can `put`/`get` peer
memory and sync with **signals** (CUDA P2P / NVSHMEM).

<img src="images/overview.png" width="640" alt="Symmetric vs collectives" />

<img src="images/call_stack.png" width="640" alt="Symmetric call stack" />

| Piece | Role |
| --- | --- |
| `enable_symm_mem_for_group` | turn on symm mem for a process group |
| `symm_mem.empty(...)` | allocate a symmetric tensor |
| `symm_mem.rendezvous(t, group)` | exchange pointers → handle |
| `get_buffer(rank, …)` | view a peer (or local) slice |
| `put_signal` / `wait_signal` | lightweight peer sync |
| `barrier` | group sync on the handle |

## Cases

<img src="images/case_put_get.png" width="640" alt="put/get case" />

```bash
cd distributed/symmetric
./run_put_get.sh       # rank1 → rank0 write + signal
./run_roundtrip.sh     # both ranks exchange
```

Needs 2 GPUs with P2P. Missing P2P / API → `SKIP`.

## When to use it

| Pattern | Prefer |
| --- | --- |
| Standard DP gradient sync | NCCL AllReduce ([collectives](../collectives/)) |
| Custom low-latency peer exchange / fused gather-matmul | Symmetric memory |
| GPU-initiated comm inside long kernels | NVSHMEM-style backends |

## References

See [`principles/README.md`](principles/README.md) for the full Official / NVIDIA / deep-dive list
([Symmetric Memory docs](https://pytorch.org/docs/stable/symmetric_memory.html),
[2.9](https://pytorch.org/blog/pytorch-2-9-release-blog/) / [2.14](https://pytorch.org/blog/pytorch-2-14-release-blog/) blogs,
[NVSHMEM intro](https://docs.nvidia.com/nvshmem/api/introduction.html)).
