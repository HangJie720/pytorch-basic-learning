# c10 + ATen — the Dispatcher

## Role

Every eager call (`torch.add`, `F.linear`, a factory like `torch.empty`) has to
answer the same question: **which function pointer runs?** The answer depends on
the device of the arguments, on whether grad is enabled, and on thread-local
modes such as autocast or functionalization. Folding all of that into one
`add()` would make every kernel a pile of special cases — which is what the
pre-1.3 `Type` vtable did, one virtual method per operator per backend.

**c10** is the shared core (`TensorImpl`, `Storage`, `DispatchKey`, CUDA
guards). **ATen** is the operator library: schemas, the **Dispatcher**, and the
`native` kernels. The dispatcher is a per-operator table of function pointers.
A call builds a **DispatchKeySet**, jumps to the **highest-priority** key that
has a kernel, and **wrapper** keys (Autograd, Functionalize, Autocast) do their
work and **redispatch** with themselves masked out. A **backend** kernel (CPU,
CUDA, PrivateUse1, …) finally runs and returns.

## Mechanism (picture)

<img src="images/dispatcher_mechanism.jpg" width="640" alt="DispatchKeySet union, kernel table, redispatch loop" />

The active set for a call is:

```text
(union of each tensor's DispatchKeySet  ∪  TLS included keys)  −  TLS excluded keys
```

TLS **included** keys are modes (`torch.autocast`, functionalization,
`__torch_dispatch__`). TLS **excluded** keys are the re-entrancy guard: a
wrapper removes itself before it redispatches, so the same key cannot fire
again on the inner ops. Keys are totally ordered; the highest one that has a
kernel wins. There is no search.

<img src="images/dispatch_keys.png" width="640" alt="KeySet union, then peel Autograd before CUDA or CPU" />

## How one call is resolved

1. **Union.** Each tensor argument contributes the keys stored on its
   `TensorImpl` (the backend bit such as `CUDA`, plus the matching autograd
   key when grad applies). Modes currently on this thread are OR-ed in.
2. **Highest priority.** `aten::add.Tensor` (and every other op) owns a kernel
   table filled at registration. The dispatcher indexes that table with the
   top key. `BackendSelect` is a fallthrough on `add` (no factory logic), so
   it does not stick.
3. **Wrapper redispatches.** A kernel for `AutogradCUDA` / `Functionalize` /
   `Autocast` records history, rewrites inplace ops, or casts dtypes — then
   calls `redispatch` with **that key removed**. It must not call
   `at::native::add_cuda` directly: keys that sit between Autograd and CUDA
   (autocast, profiler, …) would be skipped.
4. **Backend kernel.** `CUDA` / `CPU` / `PrivateUse1` runs the math and
   returns. No further redispatch. On CUDA the launch goes to the current
   stream ([`../cuda`](../cuda/)); a new output storage comes from the caching
   allocator ([`../allocator`](../allocator/)).

Eager `torch.add` on two CUDA tensors that require grad is the short form of
that loop: **AutogradCUDA** saves `AddBackward`, redispatches, **CUDA**
launches. Functionalize is the same kind of wrapper, but it is in the set only
when a mode put it there (compile, `torch.func`), not on every eager add.

<img src="images/dispatcher_eager_stack.jpg" width="640" alt="Python torch.add through Dispatcher::call to a backend kernel" />

<img src="images/dispatcher_backend_routing.jpg" width="640" alt="Autograd peels off; CUDA, CPU, and PrivateUse1 are backend kernels" />

| | Wrapper key | Backend key |
| --- | --- | --- |
| Examples | `AutogradCUDA`, `Functionalize`, `Autocast`, `Python` | `CPU`, `CUDA`, `MPS`, `PrivateUse1` |
| What runs | bookkeeping, then redispatch with this key excluded | the mathematical kernel, then return |
| How it is registered | alias (`Autograd`) or a TLS mode | `native_functions.yaml`, `TORCH_LIBRARY_IMPL`, `torch.library` |
| On eager `add` | `AutogradCUDA` when grad is on | `CUDA` or `CPU` from the tensor |

`Autograd` in the pictures is the registration **alias**. At runtime the bit
is per backend (`AutogradCPU`, `AutogradCUDA`, …), so XLA-style backends can
override backward without replacing everyone else's.

`CompositeImplicitAutograd` and `CompositeExplicitAutograd` are also
registration aliases, not bits in the runtime set. Implicit means “one formula
written as other ATen ops”; autograd is whatever those inner ops already have,
and an exact `CUDA` kernel **overrides** that cell for CUDA only. Explicit
means the forward decomposes the same way, but backward is a separate formula
(used when differentiating the decomposition is numerically worse).

**Factories** (`torch.empty`, `torch.zeros`) have no tensor arguments, so the
union is empty. `BackendSelect` (always considered, real kernel only on
factories) reads `TensorOptions.device` and redispatches straight at `CUDA` or
`CPU`.

## Boxed vs unboxed

| | Unboxed | Boxed |
| --- | --- | --- |
| Entry | `Dispatcher::call` | `Dispatcher::callBoxed` |
| Arguments | the C++ types in the schema | a stack of `IValue`s |
| Kernel | typed function pointer | `void(OperatorHandle&, DispatchKeySet, Stack*)` |
| Who uses it | generated ATen, C++ extensions | JIT interpreter, generic fallbacks, many Python `torch.library` kernels |
| Cost | one indirect call | pack and unpack; an adapter is inserted when the two sides differ |

`IValue` is a tagged two-word box (payload + tag). The unboxed API stays
available, so a typed caller hitting a typed kernel never builds a stack. A
boxed fallback — one kernel for every operator, which is how a backend can
decompose ops it does not implement — **needs** that box, because a single
function cannot be a C++ template over every schema. Registration of an
unboxed kernel also stores a generated boxed wrapper, so the JIT can call it.

## Why the peel helps

- Python and C++ call sites stay device-agnostic. A new backend is a column in
  the table, not a new `if` inside `add`.
- Autograd, autocast, tracing, and `__torch_dispatch__` (DTensor and other
  subclasses) are ordinary keys. They compose by priority instead of nesting
  inside every kernel.
- `PrivateUse1` is the out-of-tree backend slot (same shape as `CUDA`). The
  key space is a bitset, so new in-tree backend keys are scarce on purpose.

## What the dispatcher does *not* fix

1. **It selects one kernel.** Mixed CPU and CUDA arguments do not run both
   backends. The higher-priority backend key wins; that kernel copies or
   errors. Pointwise ops still require a single device
   ([`../cuda`](../cuda/) for the copy).
2. **It does not order GPU work.** The CUDA kernel uses the current stream and
   the caching allocator. Overlap, events, and `record_stream` are
   [`../cuda`](../cuda/) and [`../allocator`](../allocator/).
3. **A direct native call is not a redispatch.** Skipping the exclude-set
   step either loops (the wrapper sees itself again) or drops every key
   between the wrapper and the backend.
4. **Boxing is not free.** A boxed Python kernel on a hot op pays `IValue`
   traffic that an unboxed `TORCH_LIBRARY_IMPL` does not.
5. **A `CUDA`-only kernel is not a composite.** It does not give you CPU,
   meta, or autograd. `CompositeImplicitAutograd` does; a handwritten CUDA
   kernel does not.
6. **`PrivateUse1` is one slot**, not a new key per vendor. Out-of-tree
   devices share it; see the multi-device note below.
7. **Views and inplace aliasing** are metadata and autograd version counters
   ([`../tensor`](../tensor/), [`../autograd`](../autograd/)), not dispatch.

## Cases

`case_dispatch_dump.py` prints the kernel table for `aten::add.Tensor`
(`torch._C._dispatch_dump`): which keys have a real kernel, which fall
through, which are composite. `TORCH_DEVICE_BACKEND_AUTOLOAD=0` keeps
out-of-tree accelerator plugins from loading on `import torch`, so the dump
is the in-tree table.

```bash
cd c10_aten
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_dispatch_dump.py
```

## Upstream map

| Topic | Path |
| --- | --- |
| Key enum and priority | `c10/core/DispatchKey.h`, `c10/core/DispatchKeySet.h` |
| Dispatcher | `aten/src/ATen/core/dispatch/Dispatcher.h` |
| Per-op table | `aten/src/ATen/core/dispatch/OperatorEntry.h` |
| Schemas and codegen | `aten/src/ATen/native/native_functions.yaml` |
| Registration macros | `torch/library.h` (`TORCH_LIBRARY`, `TORCH_LIBRARY_IMPL`) |
| Python registration | `torch/library.py` |
| CUDA kernels | `aten/src/ATen/native/cuda/` |
| Tensor key set | `c10/core/TensorImpl.h` |

## References

### Official / first-party

- [How does the dispatcher work? (PyTorch DevLog, 2026-04-16)](https://docs.pytorch.org/devlogs/dispatcher/2026-04-16-how-does-the-dispatcher-work/) — builds the same design as nine constraints; key-set formula `(tensor ∪ TLS included) − TLS excluded`; autocast, functionalize, `__torch_dispatch__`; `native_functions.yaml`
- [Challenges in PyTorch multi-device integration](https://pytorch.org/blog/pt-multidevice-integration/) — `DispatchKey` as the routing bitset; why `PrivateUse1` is the out-of-tree backend; accelerator autoload
- [Extending dispatcher for a new backend in C++](https://pytorch.org/tutorials/advanced/extend_dispatcher.html) — `PrivateUse1` end to end (guard, allocator, kernels, autograd)
- [Extending PyTorch](https://pytorch.org/docs/stable/notes/extending.html) — custom ops and which key to register (`CompositeImplicitAutograd` vs a backend key)
- [PyTorch custom operators (`torch.library`)](https://pytorch.org/docs/stable/library.html) — Python and C++ registration into the same table
- [Custom C++ and CUDA extensions](https://pytorch.org/tutorials/advanced/cpp_extension.html) — an unboxed kernel that lands in the CUDA column

### Deep dives

- [Let's talk about the PyTorch dispatcher (Edward Z. Yang, 2020)](https://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/) — dispatch table vs C++ vtables; include / exclude sets; `BackendSelect`; catch-all vs fallback registration; boxed `IValue` vs unboxed call, and why fallbacks require boxing

### Community

- [The C10 Dispatcher (Calvin Woo)](https://calwoo.github.io/notes/concepts/pytorch-internals/dispatcher/) — `DispatchKeySet` layout, boxed vs unboxed adapters, `CompositeImplicitAutograd` vs `CompositeExplicitAutograd`, full `torch.add` stack, why redispatch masks a key instead of calling `at::native` directly
