# pytorch-basic-learning

Source-oriented notes on how PyTorch is put together: Python APIs, bindings,
ATen / c10, the Dispatcher, compile, the CUDA caching allocator, CUDA Graphs,
and distributed runtimes.

Path names refer to a normal upstream tree (`torch/`, `torch/csrc/`, `aten/`,
`c10/`). Each topic directory aims to read like a short **principle blog**:

- core mechanisms explained in English (often distilled from official docs,
  NVIDIA guides, or solid CN write-ups)
- architecture / flow diagrams next to the prose
- official + community **References**
- a small **runnable case** where useful

## Topics

- [architecture](architecture/) — layered source map
- [compile](compile/) — `torch.compile` / Dynamo / Inductor
- [c10_aten](c10_aten/) — Dispatcher & DispatchKey
- [allocator](allocator/) — CUDACachingAllocator ([basics](allocator/basics/) · [expandable_segments](allocator/expandable_segments/))
- [cudagraph](cudagraph/) — CUDA Graph capture / replay
- [distributed](distributed/) — c10d / NCCL / FSDP / …
- [tensor](tensor/) · [autograd](autograd/) · [nn](nn/) · [cuda](cuda/) · [export](export/)
