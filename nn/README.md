# nn — `Module` holds state and composition; ATen does the math

## Role

`torch.nn.Module` is the object a training loop actually owns: a tree of
**parameters**, **buffers**, and **submodules**, plus hooks and a
`state_dict`. It is not a kernel library. `nn.Linear.forward` calls
`F.linear`, and `F.linear` is a thin wrapper onto `aten::linear` — the same
Dispatcher path a hand-written `addmm` would take.

Construction and execution are different doors. `__init__` (through
`Module.__setattr__`) **registers** state. Calling the module as
`module(x)` goes through **`__call__`**, which runs hooks around your
`forward`. Calling `module.forward(x)` computes the same math and skips
those hooks. Optimizers iterate `parameters()`. Checkpoints store
`state_dict()` and restore it with `load_state_dict()`. Autograd, covered
in [`../autograd`](../autograd/), records the `grad_fn` chain on the
tensors `forward` returns; the module only owns the leaves.

## Diagrams

<img src="images/nn_call_stack.jpg" width="640" alt="nn.Module call stack" />

`module(x)` → `_call_impl` → pre-hooks → `forward` → `F.linear` →
`aten::linear` → Dispatcher → backend GEMM. The Python class stops being
special once the op hits ATen.

<img src="images/module_forward.png" width="640" alt="module forward" />

`__call__` is the public entry. `forward` is the override. Pre-hooks see
the inputs; forward hooks see the outputs. Backward hooks attach to the
autograd graph of those outputs and fire later, inside the Engine.

<img src="images/param_register.png" width="640" alt="parameter registration" />

Assignment in `__init__` is the registration API. A `Parameter` lands in
`_parameters`, a child `Module` in `_modules`, and `register_buffer` fills
`_buffers`. A plain tensor attribute is just a Python field.

## How registration builds the tree

`Module.__setattr__` inspects what you assign after `super().__init__()`:

| You write | Stored in | `parameters()` | `state_dict` | `.to(device)` |
| --- | --- | --- | --- | --- |
| `self.w = nn.Parameter(t)` | `_parameters` | yes | yes | yes |
| `self.fc = nn.Linear(...)` | `_modules` | children, recursively | children, recursively | yes |
| `register_buffer("running_mean", t)` | `_buffers` | no | yes if `persistent=True` (the default) | yes |
| `register_buffer(..., persistent=False)` | `_buffers` | no | no | yes |
| `self.cache = t` (plain `Tensor`) | instance `__dict__` | no | no | no |

`nn.Parameter` is a `Tensor` subclass that defaults to `requires_grad=True`
and must be a leaf. `parameters()` / `named_parameters()` walk
`_parameters` and then each child. Names are dotted paths:
`fc.weight`, or `0.weight` inside an `nn.Sequential`. Buffers exist for
state that moves with the module and is not optimized — BatchNorm running
stats are the usual example. They do not show up in `parameters()`, so an
optimizer will not step them.

`train()` and `eval()` flip `self.training` on this module and every child.
Layers such as `Dropout` and `BatchNorm` read that flag inside `forward`.
Nothing in the base class changes math by itself.

## `__call__` versus `forward`

`Module.__call__` delegates to `_call_impl`. The order that matters:

1. **Forward pre-hooks** (`register_forward_pre_hook`) may replace the
   arguments.
2. **`forward(*args, **kwargs)`** — the method you override.
3. **Forward hooks** (`register_forward_hook`) may replace the output.
4. The outputs return to the caller. **Full backward hooks** are not run
   here; they are registered on the autograd nodes of those outputs and run
   during `backward()`.

Always invoke `module(x)` from user code. `module.forward(x)` is the inner
function: same tensor math, no hooks, and easy to misuse once a wrapper
(activation checkpointing, compile, a logger hook) is installed on
`__call__`.

`nn.Linear.forward` is only:

```python
def forward(self, input):
    return F.linear(input, self.weight, self.bias)
```

`F.linear` checks tensor subclasses, then calls `torch._C._nn.linear`, i.e.
`aten::linear`. For an input shaped `(N, *, in_features)` and a weight
shaped `(out_features, in_features)` the op computes
`input @ weight.T + bias`. The 2-D case is lowered toward `addmm` / GEMM.
cuBLAS, MKLDNN, or another backend is selected by the Dispatcher the same
way as if you had called the functional op yourself.
`case_linear_forward.py` locks that down: `m(x)` and
`F.linear(x, m.weight, m.bias)` match, and the registered names are
`weight` and `bias`.

## `state_dict`

`state_dict()` walks parameters and persistent buffers recursively and
returns an ordered dict of detached tensors keyed by dotted name. It also
picks up `get_extra_state()` when a module defines it. It does not store
the Python class, the optimizer, or unregistered attributes.

`load_state_dict(sd)` copies by key. `strict=True` (the default) errors on
missing or unexpected keys, which is what you want when the module tree and
the checkpoint disagree. `case_state_dict.py` builds
`Sequential(Linear, ReLU, Linear)`, copies the dict onto a second instance,
and checks both forwards match. ReLU owns nothing, so the keys are
`0.weight`, `0.bias`, `2.weight`, `2.bias`.

A typical checkpoint splits two dicts: `model.state_dict()` and
`optimizer.state_dict()`. Loading only the first restores weights, not Adam
moments.

## Why Module sits where it does

- One tree is enough for an optimizer (`parameters()`), a device move
  (`.to` / `.cuda` / `.half`), and a mode switch (`train` / `eval`).
- Researchers override `forward` and keep writing ordinary PyTorch ops.
  Kernels, dispatch, and autograd stay underneath the functional call.
- Hooks are the supported way to observe or wrap a module without editing
  `forward` (logging, LoRA, checkpointing).
- `state_dict` is a stable tensor map: the code that rebuilds the `Module`
  tree can change layout later, as long as the keys still match.

## What `nn` does *not* do

1. **`forward()` is not the public call.** Hooks registered on the module
   do not run. Use `module(x)`.
2. **Unregistered tensors are invisible.** A cache stored as `self.x = tensor`
   is skipped by `state_dict`, `parameters()`, and `.to()`. It silently stays
   on the old device.
3. **`state_dict` is not a full checkpoint.** No optimizer state, no RNG, no
   class body. You reconstruct an equivalent module, then load.
4. **Buffers are not parameters.** They move and save, and they are not
   stepped. `persistent=False` buffers move and do not save.
5. **The module does not pick the kernel.** `F.linear` → `aten::linear` →
   Dispatcher. Backend choice lives in [`../c10_aten`](../c10_aten/).
6. **The module does not record the backward.** Leaves require grad;
   [`../autograd`](../autograd/) builds the `grad_fn` chain from the ops
   `forward` happened to run. `eval()` does not turn grad off; `no_grad`
   does.
7. **`nn.Module` is not a captured program.** Export and compile consume a
   module; they are separate stacks ([`../export`](../export/),
   [`../compile`](../compile/)).

## Cases

| Case | Idea |
| --- | --- |
| `case_linear_forward.py` | `nn.Linear` forward matches `F.linear` on the same weight and bias |
| `case_state_dict.py` | `Sequential` round-trip; keys skip the parameter-free `ReLU` |

```bash
cd nn
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_linear_forward.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_state_dict.py
```

## Upstream

| Topic | Path |
| --- | --- |
| `Module` | `torch/nn/modules/module.py` — `__setattr__`, `_call_impl`, `state_dict` |
| `Linear` | `torch/nn/modules/linear.py` |
| Functional | `torch/nn/functional.py` — `linear` → `torch._C._nn.linear` |
| ATen entry | `aten::linear` (2-D path toward `addmm`) |

## References

### Official / first-party

- [What is torch.nn really?](https://pytorch.org/tutorials/beginner/nn_tutorial.html) — from raw tensors and manual grad to `Parameter`, `Module`, and optimizers
- [Neural networks tutorial](https://pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html) — `forward`, loss, `backward`, `state_dict` sketch
- [`nn.Module`](https://pytorch.org/docs/stable/generated/torch.nn.Module.html) — registration, hooks, `state_dict` / `load_state_dict`, `train` / `eval`
- [Saving and loading models](https://pytorch.org/tutorials/beginner/saving_loading_models.html) — module dict vs optimizer dict

### Community

- [PyTorch internals (ezyang)](https://blog.ezyang.com/2019/05/pytorch-internals/) — the tensor / autograd substrate a `Module` is organizing; kernels still enter through dispatch
