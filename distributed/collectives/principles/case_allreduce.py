"""Flexible AllReduce(sum) smoke — any world_size >= 2.

Each rank holds a length-N vector filled with (rank + 1). After AllReduce(SUM)
every rank must see sum_{r=0..W-1}(r+1) = W*(W+1)/2 on every element.

Usage:
  torchrun --nproc_per_node=2 case_allreduce.py
  torchrun --nproc_per_node=4 case_allreduce.py --N 4096 --dtype float16
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Flexible AllReduce sum smoke")
    p.add_argument("--N", type=int, default=1024, help="vector length")
    p.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float16", "float32", "bfloat16"],
    )
    p.add_argument("--backend", type=str, default="nccl")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if "RANK" not in os.environ:
        print("SKIP: launch with torchrun (RANK not set)", file=sys.stderr)
        return
    if not torch.cuda.is_available():
        print("SKIP: CUDA not available")
        return

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if world_size < 2:
        print("SKIP: need WORLD_SIZE >= 2")
        return

    dtype = getattr(torch, args.dtype)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend=args.backend, rank=rank, world_size=world_size)

    inp = torch.full((args.N,), float(rank + 1), dtype=dtype, device=device)
    out = inp.clone()
    dist.all_reduce(out, op=dist.ReduceOp.SUM)

    expected = float(world_size * (world_size + 1) / 2)
    ok = bool(torch.allclose(out, torch.full_like(out, expected), atol=1e-2 if dtype != torch.float32 else 1e-5))
    if rank == 0:
        print(
            f"PASS={ok} world_size={world_size} N={args.N} dtype={args.dtype} "
            f"expected={expected} out[0]={out[0].item()}",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()
    if not ok:
        raise SystemExit("AllReduce check failed")


if __name__ == "__main__":
    main()
