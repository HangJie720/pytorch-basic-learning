# compile (`torch.compile`)

## Role

Eager PyTorch launches **one kernel per op**. A pointwise chain such as
`relu(x + bias)` is a read of `x` from HBM, a write of the sum, another read,
and another write — plus a CPU launch between each kernel. Most of those
bytes are dead the moment the next op starts.

`torch.compile` is the opt-in compiler that tries to **erase those
round-trips**. TorchDynamo captures a region of Python into an FX graph,
AOTAutograd records forward and backward, and TorchInductor fuses the
pointwise chain into **one Triton kernel**: load inputs, do the math in
registers, store the result once. The API stays additive — a graph break or a
backend miss falls back to the same eager Dispatcher path, so the result stays
correct even when the speedup does not show up.

Official framing ([PyTorch 2.0 blog](https://pytorch.org/blog/pytorch-2.0-release/)):
TorchDynamo + AOTAutograd + PrimTorch + TorchInductor under one user API.
The [HF / TIMM post](https://pytorch.org/blog/accelerating-hugging-face-and-timm-models/)
uses `sin` / `relu` as the picture: each eager pointwise op is its own kernel;
Inductor vertical-fuses them.

<img src="images/torch_compile_flow.jpg" width="640" alt="torch.compile path from Dynamo through Inductor to Triton" />

## Eager pointwise vs fused Triton

| | Eager | Compiled (Inductor) |
| --- | --- | --- |
| `y = relu(x + 1)` | two kernels, two HBM round-trips | one Triton kernel |
| Intermediate | a full tensor written then read back | lives in registers |
| Launch | CPU pays a launch per op | one launch for the chain |
| Matmul / conv | cuBLAS / cuDNN call | usually the same library call, with an **epilogue** fused on |
| Miss | — | op stays an ATen Dispatcher call |

Fusion is the win on **memory-bound** elementwise code. A matmul that already
saturates the GPU does not become a Triton GEMM just because you compiled it;
Inductor fuses the cheap tail (bias, activation) onto the library kernel when
it can.

## How a compiled call works

Think of the first call (or a call after guards fail) as four cooperating
stages. Later calls replay the artifact when the guards still hold.

### 1. TorchDynamo — capture the Python program

| | |
| --- | --- |
| **Job** | Turn a region of Python into an FX graph *safely* |
| **How** | Frame-evaluation hooks (`PEP 523`) intercept bytecode; unsupported / dynamic Python causes a **graph break** and resumes eagerly |
| **Output** | FX `GraphModule` + **guards** (dtype / device / shape / stride / const assumptions) |
| **Code** | `torch/_dynamo/eval_frame.py`, `torch/_dynamo/` |

Guards decide whether a later call can reuse the compiled artifact. If
metadata drifts, Dynamo recompiles (or breaks) instead of silently running
wrong code.

### 2. AOTAutograd — ahead-of-time forward + backward

| | |
| --- | --- |
| **Job** | Trace training graphs once, not on every step |
| **How** | Overload the autograd engine as a tracing autodiff; produce joint or split forward / backward FX graphs |
| **Why** | Eager autograd builds the backward graph dynamically; AOT records it so Inductor can optimize **both** directions |
| **Code** | `torch/_functorch/aot_autograd.py` |

Inference can skip much of this path; training is where AOTAutograd pays off.

### 3. PrimTorch / decompositions — shrink the op surface

| | |
| --- | --- |
| **Job** | Canonicalize ~2000 PyTorch ops toward a smaller primitive set (~250) |
| **Why** | Inductor targets primitives instead of every composite op |
| **Code** | decompositions under `torch/_decomp/` |

### 4. TorchInductor — schedule + codegen

| | |
| --- | --- |
| **Job** | Turn the FX graph into fast kernels |
| **GPU** | OpenAI Triton (and vendor stacks) with fusion / tiling / autotune |
| **CPU** | C++ / OpenMP / vectorization where applicable |
| **Fallback** | Ops Inductor cannot handle still call into the ATen Dispatcher |
| **Code** | `torch/_inductor/` |

Optional: Inductor may wrap static regions in **CUDA Graphs** (see
[`../cudagraph`](../cudagraph/)) depending on `mode=`.

```text
torch.compile(fn)          # install Dynamo eval hook
fn(*args)                  # 1st call
  ├─ Dynamo: bytecode → FX + guards
  ├─ AOTAutograd: fwd (+ bwd) graphs   [training]
  ├─ Decompose / PrimTorch
  ├─ Inductor: fusion / codegen / autotune / optional cudagraph
  └─ run compiled artifact
fn(*args)                  # later call
  ├─ guards OK  → replay compiled path
  └─ guards fail → recompile or graph-break to eager
```

## Graph breaks

A **graph break** is Dynamo ending the FX graph early, running the offending
Python in the eager interpreter, then **resuming** capture afterward. Each
piece can still be compiled. Fusion, though, stops at the break: the two
Triton kernels cannot see each other's intermediates.

Typical causes:

- Data-dependent control flow (`if x.sum() < 0`, `tensor.item()`).
- A CPU sync or a print that Dynamo will not trace into the graph.
- A C / Python builtin Dynamo has no trace rule for.

`fullgraph=True` turns that break into an **error** instead of a silent
resume. Use it when you need one graph (and when you want the break's reason
immediately). Default `fullgraph=False` keeps the program running.

## Seeing the break (`TORCH_COMPILE_DEBUG`)

```bash
cd compile
TORCH_LOGS=graph_breaks,recompiles python case_compile_basic.py
TORCH_COMPILE_DEBUG=1 python case_compile_basic.py
```

- `TORCH_LOGS=graph_breaks` prints **where** the region split and **why**.
- `TORCH_LOGS=recompiles` prints which guard failed when a later call misses.
- `TORCH_COMPILE_DEBUG=1` dumps the FX graph and generated Triton / C++ into a
  debug-trace directory (the log line prints the path).

Longer runs are easier to read with `TORCH_TRACE` +
[`tlparse`](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html)
than with a raw debug dump.

## Runtime modes (`torch.compile(..., mode=...)`)

| Mode | Intent | Typical extras |
| --- | --- | --- |
| `"default"` | Balanced compile time vs speed | Core Dynamo + Inductor |
| `"reduce-overhead"` | Cut CPU launch overhead | Favors CUDA Graphs on static regions |
| `"max-autotune"` | Peak kernel performance | Triton autotune + cudagraphs (longer compile) |
| `"max-autotune-no-cudagraphs"` | Autotune without graph capture | Useful when pointer / mutation constraints break cudagraphs |

You can also pass `backend=` / `options=` for finer control (e.g. inductor config).
`fullgraph=True` forces a single graph (errors on graph break) — useful for
debugging capture completeness.

## What compile does *not* guarantee

1. **A speedup.** Launch overhead matters when kernels are short. A tiny MLP
   is a correctness check. Compile time itself can dwarf the run, and a
   graph-broken model can be slower than eager.
2. **Bitwise equality with eager.** Fusion, reductions, TF32, and autotune move
   numerics. Compare with a tolerance (the case uses `rtol` / `atol` `1e-4`).
3. **A single graph.** The default allows breaks and resumes in eager.
   `fullgraph=True` is the opt-in that errors instead.
4. **Every op becoming Triton.** Matmul and conv usually stay library calls
   (epilogue fusion only). Anything Inductor cannot lower hits the Dispatcher.
5. **Stable addresses or a CUDA graph.** `reduce-overhead` / `max-autotune`
   skip or fail capture when storage is mutated or shapes move. See
   [`../cudagraph`](../cudagraph/).
6. **No recompiles.** Guards specialize on shape, dtype, and device. A new
   shape recompiles. Dynamic shapes reduce that; they do not delete guards.
7. **Collectives fused into the same kernel.** NCCL stays a library call. It
   can sit inside a CUDA graph; compile does not rewrite `ProcessGroup`.

## Cases

`case_compile_basic.py` — eager vs `torch.compile` on a tiny
`Linear → ReLU → Linear` MLP. `fullgraph=False`. Prints `PASS` when outputs
match within `1e-4`, or `SKIP` if compile is unavailable.

```bash
cd compile
python case_compile_basic.py
```

## Upstream map

| Topic | Path |
| --- | --- |
| Entry | `torch/_dynamo/eval_frame.py`, `torch/__init__.py` (`compile`) |
| Dynamo | `torch/_dynamo/` |
| AOTAutograd | `torch/_functorch/aot_autograd.py` |
| FX | `torch/fx/` |
| Inductor | `torch/_inductor/` |
| C++ helpers | `torch/csrc/dynamo/`, `torch/csrc/inductor/` |

## References

### Official / first-party

- [PyTorch 2.0 release blog](https://pytorch.org/blog/pytorch-2.0-release/) — Dynamo / AOTAutograd / PrimTorch / Inductor
- [Get started with `torch.compile`](https://pytorch.org/get-started/pytorch-2.0/) — loop-level IR, Triton and C++/OpenMP targets
- [torch.compiler docs](https://pytorch.org/docs/stable/torch.compiler.html)
- [Dynamo Overview](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_dynamo_overview.html) — PEP 523, guards, resume-after-break
- [Introduction to `torch.compile` (tutorial)](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) — graph breaks as lost fusion, not silent wrongness
- [`torch.compile` troubleshooting](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_troubleshooting.html) — `TORCH_LOGS`, `TORCH_COMPILE_DEBUG`, `tlparse`
- [Accelerating Hugging Face and TIMM models with PyTorch 2.0](https://pytorch.org/blog/accelerating-hugging-face-and-timm-models/) — pointwise fusion walkthrough on real models
- [Accelerating Generative AI IV](https://pytorch.org/blog/accelerating-generative-ai-4/) — compile + CUDA Graph pointer / shape constraints
- [Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) — why `reduce-overhead` reaches for graphs
- [PyTorch 2.2 blog](https://pytorch.org/blog/pytorch2-2/) — AOTInductor / export-related compile path

### Design discussion

- [TorchInductor: a PyTorch-native compiler with define-by-run IR and symbolic shapes](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747) — Jason Ansel; Triton + C++/OpenMP, vertical fusion, `TensorBox` / `StorageBox`
