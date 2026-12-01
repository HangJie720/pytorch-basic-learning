# export — a sound `ExportedProgram`, then an optional deploy compile

## Role

`torch.export` captures a module **once**, ahead of time, into an
**`ExportedProgram`**: one functional FX graph plus the weights it closed
over. The capture is designed to be **sound**. If `export` returns, every
input that fits the declared shapes and dtypes runs as that graph. There is
no silent graph break and no guard that will later fall back to a different
Python path.

That is a different job from the two neighbors people confuse it with.

| | `torch.compile` | `torch.export` | TorchScript (`torch.jit`) |
| --- | --- | --- | --- |
| When | every process, first calls | once, ahead of time | once, legacy toolchain |
| Graph | partial FX regions | whole-program `ExportedProgram` | TorchScript IR |
| On Python it cannot trace | **graph break**, eager resumes | **error** — you rewrite or declare the missing piece | `trace` bakes one path; `script` accepts a subset |
| Goal | in-process speed | a stable program you can lower and ship | older C++ / mobile runtimes |
| Where to read | [`../compile`](../compile/) | this note | `torch/jit/`, `torch/csrc/jit/` |

PyTorch 2.0 put compile (Dynamo, AOTAutograd, Inductor) next to eager.
Export is the 2.x **capture contract** for deployment. The 2.2 line that
turns an exported graph into a shipped artifact is **AOTInductor**.

## Diagrams

<img src="images/export_flow.jpg" width="640" alt="export vs compile vs TorchScript" />

The stages below match the figure (and stay useful as plain text):

```text
nn.Module.forward
        │
        ├─ torch.compile ───────────── in-process speed (../compile)
        │     Dynamo (guards, graph breaks OK)
        │       → AOTAutograd → Inductor
        │            → replay or fall back to eager
        │
        ├─ torch.export.export ─────── sound ExportedProgram
        │     Dynamo traces the *whole* region (no break)
        │       → AOTAutograd functionalizes to Core ATen
        │       → FX graph + lifted state + signature
        │            ├─ ep.module()(*args)          eager replay of the graph
        │            ├─ torch.export.save / load    packaged program
        │            └─ AOTInductor
        │                  aoti_compile_and_package → .pt2
        │                  (2.2 also: aot_compile → .so)
        │                       → Python loader or C++ runner
        │
        └─ torch.jit.trace / script ── TorchScript IR (legacy)
              trace = one concrete path
              script = the TorchScript subset
```

## How `export` builds an `ExportedProgram`

```text
ep = torch.export.export(model, args, dynamic_shapes=...)
```

Under the hood, in the terms of the 2.2 export docs:

1. **TorchDynamo** traces via the frame-evaluation hook. Export asks for the
   entire callable. Unsupported Python stops the capture with an error
   instead of splitting the region.
2. **AOTAutograd** functionalizes the trace: in-place ops become pure ops,
   and the graph is lowered to the **Core ATen** op set plus registered
   custom operators. This is the same functionalization compile uses, aimed
   at a single deployable graph rather than a guarded cache.
3. **FX** stores the result. Submodules are inlined. Parameters, buffers,
   and constants are **lifted** to graph inputs (no `get_attr` weight nodes
   of the kind `fx.symbolic_trace` left behind). User tensors stay inputs.

The object you get back:

| Field | What it holds |
| --- | --- |
| `ep.graph` | FX nodes: functional ATen (and custom) ops, with stack metadata |
| `ep.graph_signature` | which inputs are user data, parameters, buffers, or constants, and which outputs are user outputs vs mutated state |
| `ep.state_dict` | the lifted parameter and buffer tensors |
| `ep.module()` | an `nn.Module` that replays the graph |

Invariants the docs attach to that IR:

- **Sound** — same calling convention as the original program for inputs
  covered by the specs.
- **Normalized** — no Python semantics left inside the graph; one flattened
  computation.
- **Defined op set** — Core ATen plus registered custom ops.
- **Functional** — no intermediate mutation or aliasing left in the graph.
- **Metadata** — stack traces from the original modules, for debugging.

Dynamic shapes are part of the spec (`torch.export.Dim` and
`dynamic_shapes=`). An undeclared varying dimension is not a guard that
recompiles later; you name it at export time. Data-dependent control flow
(`if tensor.item()`) is outside the trace: rewrite it with `torch.cond` /
`torch.where`, or keep that logic outside the exported function.

`case_export_basic.py` exports a `Linear(4, 2)` module, replays
`ep.module()`, and checks it against eager. If this build of `torch.export`
raises, the case prints `SKIP` and returns.

## AOTInductor, the deployment path

Export produces a program. It does not by itself fuse kernels or cut launch
overhead. **AOTInductor** is Inductor run ahead of time on an
`ExportedProgram`, writing an artifact a server can load without re-tracing.

- **2.2** introduced that path: take the exported model, compile to a shared
  library, run it from C++ (`AOTIModelContainerRunner` /
  `AOTIModelContainerRunnerCuda`). The original entry point in those docs is
  `torch._export.aot_compile(..., options={"aot_inductor.output_path": "model.so"})`.
- Later tutorials package the same lowering with
  `torch._inductor.aoti_compile_and_package(ep)` → a `.pt2` file, loaded in
  Python by `torch._inductor.aoti_load_package` (or the `torch._export`
  loader alias those notes mention). Inductor flags you already know from
  `torch.compile` (`max_autotune`, CUDA graphs on static regions) apply at
  this compile, still before the process that serves traffic.

The split to keep straight: **export** decides what the program *is*;
**AOTInductor** decides how that program is *codegen'd* for a device.
`torch.compile` remains the in-process compiler and is allowed to graph-break.
A deployable artifact wants the export contract first so the packaged graph
cannot mean "sometimes run leftover Python."

TorchScript stays in-tree for existing `torch.jit.trace` / `torch.jit.script`
pipelines. `trace` records a single execution, so a data-dependent branch
that did not run is simply absent. Export's failure mode is the opposite:
it refuses the program until the branch is representable.

## Why a separate capture API

- Deployment wants one artifact whose meaning does not depend on this
  process's guard cache.
- A sound graph can be lowered again (AOTInductor, other backends) without
  re-running user Python.
- Lifting weights into the signature makes the computation and the
  checkpoint explicit: the graph is code, `state_dict` is data.
- Errors at export time are cheaper than a graph break discovered after a
  model has been shipped.

## What export does *not* do

1. **It does not speed the model up.** Replay via `ep.module()` is still
   ATen eager. Performance work is Inductor / AOTInductor after a successful
   export.
2. **It does not graph-break.** Anything Dynamo cannot put in one region
   fails the export. `torch.compile` would have split it and kept going.
3. **It does not infer unbounded dynamism.** Rank is fixed unless you say
   otherwise. Dynamic dims are the `Dim`s you passed in.
4. **It does not capture the training loop.** The dataloader, the optimizer
   step, and Python metric code stay outside. Export the callable that is
   the model (typically `eval()` / `inference_mode` for the AOTInductor
   path).
5. **It does not absorb side effects.** `print`, NumPy, or filesystem calls
   are not Core ATen nodes.
6. **Custom ops need a registration the tracer can see** (a meta / fake
   kernel, and a decomposition if the backend will not see the op). An
   opaque Python function is not an operator.
7. **The packaging API has moved, the contract has not.** 2.2's
   `aot_compile` → `.so` and the later `aoti_compile_and_package` → `.pt2`
   are both "Inductor, ahead of time, on an `ExportedProgram`." Pin the
   entry point to the version you ship; do not treat either name as the
   soundness story.

## Cases

| Case | Idea |
| --- | --- |
| `case_export_basic.py` | export `Tiny` (`Linear 4→2`), compare `ep.module()` to eager, print FX node count; `SKIP` if export is unavailable |

```bash
cd export
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_export_basic.py
```

## Upstream

| Topic | Path |
| --- | --- |
| Export | `torch/export/` — `export`, `ExportedProgram`, save/load |
| Dynamo | `torch/_dynamo/` |
| Functionalization / AOT | `torch/_functorch/aot_autograd.py` |
| FX | `torch/fx/` |
| AOTInductor | `torch/_inductor/` (`aoti_compile_and_package`, C++ runner headers) |
| Legacy JIT | `torch/jit/`, `torch/csrc/jit/` |

## References

### Official / first-party

- [`torch.export`](https://pytorch.org/docs/stable/export.html) — soundness, Core ATen, functional graph, lifted parameters
- [Export programming-model tutorial](https://pytorch.org/tutorials/intermediate/torch_export_tutorial.html) — `export`, dynamic shapes, inspecting the graph
- [PyTorch 2.0 release](https://pytorch.org/blog/pytorch-2.0-release/) — Dynamo, AOTAutograd, Inductor; the compile stack export reuses
- [PyTorch 2.2](https://pytorch.org/blog/pytorch2-2/) — AOTInductor as the ahead-of-time path for exported models
- [AOTInductor (2.2 docs)](https://docs.pytorch.org/docs/2.2/torch.compiler_aot_inductor.html) — `aot_compile` → `.so`, C++ `AOTIModelContainerRunner`
- [AOTInductor Python runtime tutorial](https://pytorch.org/tutorials/recipes/torch_export_aoti_python.html) — `aoti_compile_and_package` → `.pt2`

### Community

- [PyTorch internals (ezyang)](https://blog.ezyang.com/2019/05/pytorch-internals/) — the eager tensor/autograd stack an exported graph is deliberately flattening into operators
