# autograd — forward builds the `grad_fn` chain, the Engine runs it

## Role

Eager PyTorch differentiates by **recording while it computes**. A tensor
created with `requires_grad=True` carries `AutogradMeta` (`grad_`, `grad_fn_`,
`grad_accumulator_`) and no graph yet. The first differentiable op that
touches it allocates a **`Node`** — the object you see as `tensor.grad_fn` —
and an **`Edge`** back to each input. The forward pass *is* the trace: when
it returns, the output's `grad_fn.next_functions` is already a DAG whose
leaves are `AccumulateGrad` nodes sitting on your parameters.

`loss.backward()` does not rebuild that DAG. It hands the roots to the
**Engine** (`Engine::execute` in `torch/csrc/autograd/engine.cpp`). The Engine
walks the nodes in dependency order, applies each vector-Jacobian product, and
`AccumulateGrad` adds the result into leaf `.grad`.

The same chain is the extension point for your own math.
`torch.autograd.Function.apply` inserts a **`PyNode`** whose `forward` /
`backward` you wrote; the Engine schedules it like any generated
`MulBackward0`. **AOTAutograd** (the training stage of
[`../compile`](../compile/)) does not invent a second derivative system: it
traces this graph ahead of time into FX forward and backward graphs so
Inductor can compile both. Uncaptured eager code still runs here.

## Diagrams

<img src="images/autograd_call_stack.jpg" width="640" alt="Autograd call stack" />

`Tensor.backward` → `torch.autograd.backward` →
`Variable._execution_engine.run_backward` → `Engine::execute`. Each node's
VJP re-enters the Dispatcher for the actual kernels; the Engine only owns
scheduling and accumulation.

<img src="images/backward_stack.png" width="640" alt="backward stack" />

One **`GraphTask`** holds dependency counts, an **`InputBuffer`** per node
that is still waiting, and a **`ReadyQueue`** per device. A node runs after
every edge that feeds it has contributed a gradient.

<img src="images/custom_function.png" width="640" alt="custom Function" />

`Function.apply` builds a `PyNode`, runs your static `forward`, and keeps
tensors you passed to `ctx.save_for_backward` for the matching `backward`.

## How a forward builds the chain

Grad mode has to be on (`torch.no_grad()` and `inference_mode()` compute
values and attach nothing). For an ATen op whose wrapper was generated from
`tools/autograd/derivatives.yaml`, the wrapper then:

1. Runs the forward kernel and materializes the output value.
2. Allocates the backward `Node` named in the yaml (`MulBackward0`,
   `ExpBackward0`, … — see `torch/csrc/autograd/generated/`).
3. Saves the tensors that formula needs (inputs, output, or a flag).
4. Fills `next_functions`: an `Edge` to each input's `grad_fn`, or to that
   leaf's `grad_accumulator` when `grad_fn` is `None`.
5. Stores the node on the output tensor's `grad_fn`.

Leaves stay `is_leaf=True` with `grad_fn is None`. Intermediates are the
chain. For `y = (x * 3).exp()` the top node is the exp backward; its
`next_functions` entry points at the mul backward; that one points at
`AccumulateGrad` for `x`. `case_grad_fn_chain.py` prints those two links.
The graph is discarded after the step and **rebuilt on the next forward**,
which is why a Python `if` that picks different ops this iteration yields a
different DAG.

`detach()` returns a tensor with history removed, so later ops do not grow
an edge into the old chain. Views share storage; inplace ops bump a version
counter that backward checks before using a saved tensor.

## How the Engine executes

`backward()` / `torch.autograd.grad` pass roots and an initial gradient
(ones for a scalar `.backward()`) into `Engine::execute`:

1. **`GraphTask`.** One root can seed its `InputBuffer` directly. Several
   roots share a `GraphRoot`. `exec_info_` drops nodes that cannot affect the
   tensors you asked for.
2. **Dependencies.** Each node stays in `not_ready_` until every producer
   edge has arrived. A tensor used in two places does not run its backward
   until both grads have been summed into its buffer.
3. **`NodeTask` on a `ReadyQueue`.** The task is `(fn, InputBuffer)`. The
   caller thread drains CPU work; each accelerator has a worker. Queue choice
   follows the first non-CPU tensor in the buffer (`ReadyQueue` in
   `engine.h`).
4. **`Node::apply`.** Generated formulas come from `derivatives.yaml`. A
   custom op calls back into Python through `PyNode`. The outputs are grads
   for the forward inputs — a VJP, not a materialized Jacobian.
5. **Propagate.** Those grads are added into the next buffers. A node whose
   remaining count hits zero is enqueued. `AccumulateGrad::apply` writes the
   leaf buffer into `.grad`, summing with anything already stored, then runs
   leaf hooks.

`retain_graph=True` keeps the nodes for another execution; the default frees
them. `create_graph=True` records the backward ops themselves so a later
`backward()` can differentiate the gradient. A `backward()` invoked from
inside a running node is a reentrant call (the worker device is already set);
the Engine supports it, hooks and locks included.

## Custom `Function`

```python
class MulByTwo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out * 2
```

`MulByTwo.apply(x)` is the call that registers the node. A direct
`MulByTwo.forward` computes the value and leaves no `grad_fn`. `backward`
returns one gradient per forward argument (`None` when that input does not
need one). `ctx.save_for_backward` is the channel that participates in
saved-tensor hooks and version checks; hanging tensors on `ctx` as ordinary
attributes skips both.

`case_custom_function.py` checks the VJP: input `[1.5, -2]` produces grad
`[2, 2]`. That `PyNode` is the same kind of `Node` the yaml-generated
wrappers use, which is why the Engine needs no special case beyond "call
`apply`".

## Where AOTAutograd uses this chain

Eager rebuilds nodes and interprets them on every `backward()`. In the
compile stack, **AOTAutograd** (`torch/_functorch/aot_autograd.py`) traces
the forward, functionalizes mutations, and applies these same VJPs to emit
a joint graph, then partitions it into forward and backward FX graphs.
Inductor compiles those graphs. Custom `Function`s participate when their
`backward` is traceable. Dynamo, guards, and codegen are covered in
[`../compile`](../compile/). Regions that graph-break fall back to this
Engine.

## Why the split works

- Control flow stays ordinary Python: the recorded DAG is whatever this
  forward actually ran.
- Op authors ship a VJP (yaml or `Function`). Fan-in, device threads, and
  `.grad` accumulation stay in the Engine.
- Higher-order derivatives are "run the VJP while recording"
  (`create_graph=True`), using the same nodes.
- Training compile can lower the identical formulas once, instead of
  interpreting a `PyNode` per op per step.

## What autograd does *not* do

1. **No history under `no_grad` / `inference_mode`.** Values are computed;
   `grad_fn` stays unset.
2. **No implicit zeroing.** `AccumulateGrad` adds into `.grad`. The next
   step mixes with the previous one until something calls `zero_grad()`.
3. **No kept graph after a normal `backward()`.** A second backward on the
   same tensors needs `retain_graph=True` or a fresh forward.
4. **No full Jacobian.** The contract is one VJP for the gradient you passed
   in (ones, for a scalar loss).
5. **Inplace is constrained.** Inplace on a leaf that requires grad is an
   error. Inplace on a tensor saved for backward bumps a version counter and
   fails the backward if the old value is gone.
6. **Ops without a formula end the chain.** Integer work and other
   non-differentiable ops do not grow `grad_fn`.
7. **A custom VJP is trusted.** The Engine runs `backward`; it does not
   prove it matches `forward`. `torch.autograd.gradcheck` is the check.
8. **Compiled regions do not go through this interpreter.** AOTAutograd +
   Inductor execute the lowered graphs. This Engine still runs eager and
   graph-break leftovers.

## Cases

| Case | Idea |
| --- | --- |
| `case_grad_fn_chain.py` | `(x * 3).exp()` — print `grad_fn` and `next_functions` |
| `case_custom_function.py` | `MulByTwo.apply` — forward ×2, backward ×2 into `x.grad` |

```bash
cd autograd
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_grad_fn_chain.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_custom_function.py
```

## Upstream

| Topic | Path |
| --- | --- |
| Python API | `torch/autograd/__init__.py`, `torch/autograd/function.py` |
| Metadata | `AutogradMeta` in `torch/csrc/autograd/variable.h` |
| Engine | `Engine::execute`, `GraphTask`, `ReadyQueue` in `torch/csrc/autograd/engine.cpp` |
| Generated VJPs | `tools/autograd/derivatives.yaml` → `torch/csrc/autograd/generated/` |
| Custom node | `PyNode` in `torch/csrc/autograd/python_function.cpp` |
| AOT trace | `torch/_functorch/aot_autograd.py` |

## References

### Official / first-party

- [How Computational Graphs are Constructed in PyTorch](https://pytorch.org/blog/computational-graphs-constructed-in-pytorch/) — `AutogradMeta`, edges, generated wrappers, `PyNode`
- [How Computational Graphs are Executed in PyTorch](https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/) — `GraphTask`, ready queues, `AccumulateGrad`
- [Overview of PyTorch Autograd Engine](https://pytorch.org/blog/overview-of-pytorch-autograd-engine/) — reverse-mode VJP and fan-in accumulation
- [Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html) — how history is encoded, grad modes, in-place, hooks
- [A Gentle Introduction to torch.autograd](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) — `requires_grad`, `backward`, `grad_fn`
- [Extending PyTorch](https://pytorch.org/docs/stable/notes/extending.html) — `Function.forward` / `backward`, `ctx.save_for_backward`

### Community

- [PyTorch internals (ezyang)](https://blog.ezyang.com/2019/05/pytorch-internals/) — reverse-mode picture: each forward line paired with a VJP, without a source-to-source transform
