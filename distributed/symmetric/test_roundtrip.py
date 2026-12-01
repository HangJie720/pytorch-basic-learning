"""Symmetric memory round-trip: each rank writes into the peer's buffer.

Rank r writes (100 + r) into peer's buffer via get_buffer(peer), signals,
then waits for the peer's signal and checks local == 100 + peer.

Requires: >=2 GPUs with CUDA P2P.

Usage:
  torchrun --nproc_per_node=2 test_roundtrip.py
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem


def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("SKIP: need >=2 CUDA devices with P2P")
        return

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    assert world_size == 2, f"expects world_size=2, got {world_size}"

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    peer = 1 - rank
    if not torch.cuda.can_device_access_peer(local_rank, 1 - local_rank):
        print(f"SKIP: no P2P between local devices")
        dist.destroy_process_group()
        return

    group = dist.group.WORLD
    symm_mem.enable_symm_mem_for_group(group.group_name)

    t = symm_mem.empty(256, dtype=torch.float32, device=device)
    hdl = symm_mem.rendezvous(t, group=group)
    local = hdl.get_buffer(rank, (256,), torch.float32)
    local.zero_()
    hdl.barrier()

    remote = hdl.get_buffer(peer, (256,), torch.float32)
    remote.fill_(float(100 + rank))
    hdl.put_signal(dst_rank=peer)
    hdl.wait_signal(src_rank=peer)

    expected = float(100 + peer)
    ok = bool(local.eq(expected).all().item())
    print(f"[rank{rank}] local[0]={local[0].item()} expected={expected} ok={ok}", flush=True)

    hdl.barrier()
    dist.destroy_process_group()
    if not ok:
        raise SystemExit("round-trip symmetric check failed")
    if rank == 0:
        print("PASS: bidirectional put + signal round-trip", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP/ERR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
