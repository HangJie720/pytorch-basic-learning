"""Smoke: carve a GreenContext and run a tiny op on its stream.

Requires:
  - CUDA device
  - PyTorch built with green context support (torch.cuda.green_contexts.SUPPORTED)
  - Typically CUDA >= 12.8 + cuda.bindings (see torch.cuda docs)

Usage:
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_greenctx_basic.py
"""
from __future__ import annotations

import sys

import torch


def _skip(msg: str) -> None:
    print(f"SKIP: {msg}")


def _make_ctx(num_sms: int, device_id: int):
    from torch.cuda.green_contexts import GreenContext

    # Prefer documented constructor / create(); tolerate API churn (beta).
    try:
        return GreenContext(num_sms=num_sms, device_id=device_id)
    except TypeError:
        pass
    try:
        return GreenContext.create(num_sms=num_sms, device_id=device_id)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"GreenContext create failed: {type(exc).__name__}: {exc}") from exc


def main() -> None:
    if not torch.cuda.is_available():
        _skip("CUDA not available")
        return

    try:
        from torch.cuda.green_contexts import GreenContext, SUPPORTED
    except ImportError as exc:
        _skip(f"torch.cuda.green_contexts missing ({exc})")
        return

    if not SUPPORTED:
        _skip(
            "PyTorch build reports green_contexts.SUPPORTED=False "
            "(need a build with _CUDAGreenContext + suitable CUDA/cuda.bindings)"
        )
        return

    device_id = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device_id)
    total_sms = int(getattr(props, "multi_processor_count", 0) or 0)
    if total_sms <= 0:
        _skip("cannot read multi_processor_count")
        return

    # Carve a small slice; leave most SMs alone. Clamp for tiny GPUs.
    num_sms = max(1, min(8, total_sms // 4 or 1))
    print(f"device={device_id} total_sms={total_sms} requesting num_sms={num_sms}")

    try:
        ctx = _make_ctx(num_sms=num_sms, device_id=device_id)
    except Exception as exc:  # noqa: BLE001
        _skip(f"cannot create GreenContext ({type(exc).__name__}: {exc})")
        return

    sm_count = getattr(ctx, "sm_count", None)
    if sm_count is not None:
        print(f"ctx.sm_count={sm_count}")

    stream = ctx.Stream()
    x = torch.randn(256, 256, device=f"cuda:{device_id}")
    with torch.cuda.stream(stream):
        y = x @ x
        # Keep a side effect so the op is not DCE'd by a future optimizer.
        y.add_(1)
    stream.synchronize()

    print(
        f"PASS: greenctx matmul on ctx.Stream() "
        f"y[0,0]={y[0, 0].item():.4f} stream={stream}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP/ERR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
