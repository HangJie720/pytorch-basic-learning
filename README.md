# pytorch-basic-learning

Source-oriented notes on how PyTorch is put together: Python APIs, bindings,
ATen / c10, the Dispatcher, compile, the CUDA caching allocator, CUDA Graphs,
and distributed runtimes.

Path names refer to a normal upstream tree (`torch/`, `torch/csrc/`, `aten/`,
`c10/`). Each topic aims to read like a short **principle blog** (see
[`allocator/expandable_segments`](allocator/expandable_segments/) as the
reference shape):

- a **story** of the problem and the mechanism that solves it
- **flow / architecture diagrams** next to the prose
- what the feature helps with — and **what it does not fix**
- a small **runnable case**
- **References**: official docs/blogs, NVIDIA where relevant, solid community
  deep dives

## Topics

| Topic | Story in one line |
| --- | --- |
| [architecture](architecture/) | Layered map of `torch/` → `csrc` → ATen/c10 → runtime |
| [tensor](tensor/) | `TensorImpl` + `Storage`; view vs clone; strides |
| [autograd](autograd/) | `grad_fn` chain → Engine → leaf `.grad` |
| [nn](nn/) | `Module` state + `__call__` → `F.*` → ATen |
| [c10_aten](c10_aten/) | DispatchKeySet → peel wrappers → backend kernel |
| [compile](compile/) | Dynamo → AOTAutograd → Inductor (fusion / graphs) |
| [export](export/) | Sound `ExportedProgram` vs compile vs TorchScript |
| [cuda](cuda/) | Streams, events, P2P; link to allocator / graphs |
| [greenctx](greenctx/) | CUDA Green Contexts — SM carveout vs stream priority |
| [allocator](allocator/) | Caching pools ([basics](allocator/basics/)) + VMM ([expandable_segments](allocator/expandable_segments/)) |
| [cudagraph](cudagraph/) | Capture once, `cudaGraphLaunch` replay; static addresses |
| [distributed](distributed/) | c10d / NCCL primitives → FSDP / mesh / pipeline / … |

**Suggested path:** `architecture` → `tensor` → `c10_aten` → `autograd` /
`nn` → `cuda` → `greenctx` → `allocator` → `cudagraph` → `compile` /
`export` → `distributed`.
