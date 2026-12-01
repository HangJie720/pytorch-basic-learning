# architecture — which layer owns the call

## Role

This note is the map of a normal PyTorch tree, not a subsystem. One eager
op crosses four bands: **Python** (`torch/`), the **binding**
(`torch/_C`, `torch/csrc/`), the **libraries** (ATen + c10), and a
**device runtime** (CPU, CUDA, NCCL, …). `torch.compile` is a **side path**
off the Python band. It may emit fused kernels, and anything it does not
capture still enters the same ATen Dispatcher eager uses.

The topic folders next to this file are guided readings of those bands.
`case_import_map.py` only checks that `torch` and `torch._C` import, then
prints the folder names.

## Diagrams

<img src="images/pytorch_architecture.jpg" width="640" alt="PyTorch architecture" />

Read the figure top-down: user Python, then the C++ binding, then ATen
dispatch and kernels, with c10 (tensor, allocator, device) underneath. The
compile stack sits beside eager and rejoins at generated code or at the
same Dispatcher.

```text
your script
    │
    ▼
torch/                          Python API
    Tensor, nn, autograd, optim, distributed, cuda
    │
    ├──── side path: torch.compile
    │       _dynamo → fx → _functorch (AOTAutograd) → _inductor
    │       graph break / fallback ──────────────┐
    ▼                                            ▼
torch/_C  +  torch/csrc/                ATen Dispatcher
    pybind, autograd engine,            aten/  +  c10/
    c10d, JIT, CUDA helpers             TensorImpl, kernels, allocator
    │
    ▼
runtime     CPU / oneDNN    CUDA / cuDNN / NCCL    other backends
```

## How the layers connect

1. **Python front end** — `torch/`. `Tensor` methods, `nn.Module`,
   `autograd.Function`, `optim`, `torch.cuda`, `torch.distributed`. This is
   the code you import. It decides *which* op runs, not which kernel.
2. **Binding** — `torch/_C` is the extension module actually loaded by
   `import torch`. `torch/csrc/` is the C++ behind it: autograd engine,
   module bindings, c10d, the legacy JIT, CUDA stream helpers.
3. **ATen** — `aten/`. Op schemas (`native_functions.yaml`), the
   Dispatcher, and native / CUDA / cuDNN kernels. `torchgen/` generates the
   wrappers from that yaml at build time.
4. **c10** — `c10/`. `TensorImpl`, `Storage`, `DispatchKey`, `Device`,
   the CUDA caching allocator, stream guards. ATen kernels call into c10;
   they do not reimplement ownership.
5. **Runtime** — the driver and libraries under the kernels: CUDA runtime,
   cuBLAS, cuDNN, NCCL, MKL / oneDNN, or a CPU fallback.

An eager `y = x + 1` that needs grad is then: Python `Tensor.__add__` →
`_C` → Dispatcher (`Autograd` key records a `grad_fn`, then the device
key runs the kernel) → c10 storage. Subsystem notes own the detail:
[`../tensor`](../tensor/), [`../autograd`](../autograd/),
[`../c10_aten`](../c10_aten/).

### Compile stays a side path

`torch.compile` (PyTorch 2.0: Dynamo + AOTAutograd + PrimTorch +
Inductor) hooks bytecode **before** the binding. On a cache hit the process
runs generated Triton / C++ instead of a Python op loop. On a graph break,
or when a kernel is not fused, execution falls through into step 3 above —
the same Dispatcher. Export ([`../export`](../export/)) reuses Dynamo and
AOTAutograd to *freeze* a whole graph; AOTInductor is that side path run
ahead of time. Neither replaces `torch/_C`.

| Tree | Role |
| --- | --- |
| `torch/` | Python API, including `_dynamo`, `fx`, `_inductor`, `export` |
| `torch/csrc/` | C++ bindings, autograd engine, c10d, JIT, CUDA helpers |
| `aten/` | Schemas, Dispatcher, native and CUDA kernels |
| `c10/` | `TensorImpl`, `DispatchKey`, allocator, streams |
| `torchgen/` | YAML → bindings and autograd wrappers |

## Where to read next

| Question | Topic |
| --- | --- |
| Views, strides, storage | [`../tensor`](../tensor/) |
| `grad_fn` chain and the Engine | [`../autograd`](../autograd/) |
| `Module`, `F.linear`, `state_dict` | [`../nn`](../nn/) |
| How an op selects a kernel | [`../c10_aten`](../c10_aten/) |
| Dynamo → AOTAutograd → Inductor | [`../compile`](../compile/) |
| Sound `ExportedProgram`, AOTInductor | [`../export`](../export/) |
| Streams, device, peer access | [`../cuda`](../cuda/) |
| Caching allocator, expandable segments | [`../allocator`](../allocator/) |
| Capture / replay | [`../cudagraph`](../cudagraph/) |
| c10d, NCCL, FSDP | [`../distributed`](../distributed/) |

## Why the layering is the API

- Call sites in Python stay stable while new backends register another
  `DispatchKey` (see [Extending PyTorch](https://pytorch.org/docs/stable/notes/extending.html)).
- Autograd, AMP, and functionalization are dispatcher keys, so they wrap
  every backend without a second copy of each kernel.
- The compiler is opt-in. Eager remains the semantics both compile and
  export are checked against.
- c10 owning `TensorImpl` and the allocator means CUDA Graphs, NCCL, and
  the caching allocator share one definition of "a tensor on a device."

## What this map does *not* tell you

1. **Importing `torch` does not say which backends were built.** `torch._C`
   is present in every install. CUDA kernels, NCCL, and cuDNN are optional
   and show up as `torch.cuda.is_available()` / missing symbols, not as a
   failed `import torch`.
2. **`torch/_C` is not the C++ tree.** It is the compiled extension. The
   sources it came from are `torch/csrc`, `aten`, and `c10`.
3. **Compile is not a layer underneath `nn`.** A module runs eagerly until
   something wraps it with `torch.compile` or `torch.export`.
4. **Topic directories are not installed packages.** `allocator/` and
   `c10_aten/` exist in this repo as notes. The matching upstream code is
   `c10/cuda/CUDACachingAllocator.cpp` and `aten/src/ATen/core/`.
5. **The figure is not a single-op trace.** One op's dispatch keys and
   kernel choice are the c10 / ATen note; one backward's ready queue is
   the autograd note.

## Cases

| Case | Idea |
| --- | --- |
| `case_import_map.py` | print whether `torch` and `torch._C` import, then list sibling topic dirs |

```bash
cd architecture
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_import_map.py
```

## Upstream

| Topic | Path |
| --- | --- |
| Python package | `torch/__init__.py` (loads `torch._C`) |
| Extension | `torch/_C`, sources in `torch/csrc/` |
| Ops and dispatch | `aten/`, `aten/src/ATen/native/native_functions.yaml` |
| Runtime core | `c10/` |
| Codegen | `torchgen/` |
| Compile side path | `torch/_dynamo/`, `torch/fx/`, `torch/_functorch/`, `torch/_inductor/` |

## References

### Official / first-party

- [PyTorch design notes](https://pytorch.org/docs/stable/community/design.html) — library boundaries, Dispatcher, autograd, c10
- [PyTorch 2.0 release](https://pytorch.org/blog/pytorch-2.0-release/) — compile as an addition beside eager, not a replacement runtime
- [Extending PyTorch](https://pytorch.org/docs/stable/notes/extending.html) — custom `Function`s and native ops, and which layer they plug into
- [Get started with PyTorch 2.0](https://pytorch.org/get-started/pytorch-2.0/) — user-facing `torch.compile` entry to the side path

### Community

- [PyTorch internals (ezyang)](https://blog.ezyang.com/2019/05/pytorch-internals/) — tensor library, dispatch trinity (device / layout / dtype), and where autograd sits on that map
