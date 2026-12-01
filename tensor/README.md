# tensor — Storage, views, and strides

## Role

A `Tensor` looks like a dense N-dimensional array. A lot of “shape” ops never
touch the bytes. `view`, `transpose`, `narrow`, and `expand` allocate a new
**TensorImpl** that **shares Storage** and only rewrites sizes, strides, and
the storage offset. `clone` allocates a **new** buffer and copies. That split
is why `base[0, 0] = -1` shows up in a view and not in a clone — and why a
transpose can make the next kernel slow, or force a hidden copy, without
changing a single value.

The handle you pass around is not the buffer. **`at::Tensor`** is an intrusive
pointer to **`TensorImpl`** (metadata + a `DispatchKeySet`). **`Storage`** owns
the bytes (`DataPtr` from the CPU allocator or the CUDA caching allocator).
Copying a `Tensor` in C++ bumps a refcount. It does not copy elements.

Arithmetic does not get a special path. `a + b` is still `aten::add` through
the Dispatcher ([`../c10_aten`](../c10_aten/)). A view does not change the
backend key: a CUDA view is still `DispatchKey::CUDA`.

## View path vs copy (picture)

<img src="images/tensor_call_stack.jpg" width="640" alt="view/reshape through the dispatcher to a metadata kernel or a new Storage" />

<img src="images/view_vs_clone.png" width="640" alt="view shares Storage; clone allocates and copies" />

| | `view` / `t` / `narrow` / `expand` | `clone` | `contiguous` |
| --- | --- | --- | --- |
| TensorImpl | new | new | unchanged if already contiguous |
| Storage | same `data_ptr` | new buffer + copy | new buffer only when strides are not packed |
| Fails or copies | `view` **throws** if the strides cannot be re-read as the new shape | always copies | no-op when `is_contiguous()` |
| Autograd | alias of the base; inplace bumps the version counter | differentiable **copy** (own storage, still connected) | like `clone` when it actually copies |

`reshape` is the hybrid: it returns a view when that is possible and a copy
when it is not. Use `view` when you need a guaranteed alias, `clone` when you
need a guaranteed copy.

Under the view ops, `as_strided` is the primitive: same storage, new sizes,
strides, and offset. `storage_offset` is why a `narrow` does not start at byte
0 of the buffer. `data_ptr()` is `storage + offset * element_size`.

## Strides and contiguity

A contiguous row-major tensor of shape `(n0, n1, …, nk)` has

```text
stride[k] = 1
stride[i] = stride[i+1] * size[i+1]
```

Size-1 dimensions are skipped, so they may carry any stride.
`is_contiguous()` is that check (memory format `Contiguous`), not “the storage
happens to be dense”.

The two cases use `arange(12)`:

| Tensor | Shape | Stride | Storage |
| --- | --- | --- | --- |
| `base` / `x` | `(3, 4)` | `(4, 1)` | 12 packed floats, contiguous |
| `base.view(4, 3)` | `(4, 3)` | `(3, 1)` | **same** `data_ptr` — 12 elements still pack in the new index order |
| `base.clone()` | `(3, 4)` | `(4, 1)` | **different** `data_ptr` |
| `y = x.t()` | `(4, 3)` | `(1, 4)` | same bytes; a row step jumps 4 elements |
| `y.contiguous()` | `(4, 3)` | `(3, 1)` | **new** packed buffer |

`y[i, j]` is `x[j, i]`. Neighbors along a row of `y` are not neighbors in
memory, so `y` is not contiguous. `contiguous()` allocates and repacks;
after that, writes through `x` do not show up in the result.

`is_non_overlapping_and_dense()` is the weaker test: every storage element is
visited once, which is true of a transpose. Some kernels accept that and skip
the copy. Many still call `.contiguous()` internally and allocate. A layout
surprise shows up as an extra allocation, not as a wrong `DispatchKey`.

`expand` is a view with a **0 stride**. Indexing repeats an element without
reading new bytes. Inplace into an expanded tensor writes that one element
through every repeated index.

## Aliasing pitfalls

1. **Inplace hits every alias.** In `case_view_copy.py`, `base[0, 0] = -1` is
   visible through `viewed` and invisible on `cloned` (clone's `[0, 0]` stays
   `0`).
2. **Lifetime is the Storage.** `del base` does not free the buffer while any
   view still holds it. On CUDA, `memory_allocated` tracks that storage
   ([`../allocator`](../allocator/)), not the Python name.
3. **`reshape` may copy.** After `t()`, `view(-1)` throws because stride
   `(1, 4)` is not a flat contiguous span. `reshape(-1)` allocates.
   `contiguous().view(-1)` makes the copy explicit.
4. **`view(dtype)` is not `to(dtype)`.** The dtype view reinterprets the same
   bytes. `to(dtype)` converts and copies.
5. **`detach` is not `clone`.** `detach` shares storage and drops the graph.
   `clone` copies and stays differentiable. `detach` then inplace-write is a
   classic way to mutate an activation the backward still needs.
6. **Saved views and inplace.** Autograd's version counter trips if you
   inplace-update a tensor (or a view of it) that backward still needs. See
   [`../autograd`](../autograd/).
7. **Two streams, one storage.** Views do not make aliasing stream-safe. The
   event / `record_stream` rules in [`../cuda`](../cuda/) apply to every alias
   of the block, not only the tensor you allocated.

## Arithmetic still hits the Dispatcher

<img src="images/dispatch_add.png" width="640" alt="a + b through the Dispatcher to a CUDA or CPU kernel" />

`a + b` in Python is `aten::add.Tensor`:

1. `torch._C` parses the arguments and calls `at::add`.
2. The dispatcher unions the operands' key sets and picks the highest key
   with a kernel. With grad enabled that is `AutogradCUDA` / `AutogradCPU`
   first; it redispatches to the backend ([`../c10_aten`](../c10_aten/)).
3. The picture's last step is that backend split: **CUDA** if the tensors
   live on device, **CPU** if they live on host. A non-contiguous layout does
   not select a different key.
4. The kernel (often `TensorIterator`) either addresses memory with the
   strides or materializes a contiguous temporary and then runs.

Device placement of the **storage** chooses the kernel. Strides choose how
expensive that kernel is.

## What views do *not* fix

1. **They do not copy**, so they do not break aliasing, and they do not move
   a tensor across devices or dtypes (`to` does).
2. **`contiguous()` drops the alias** when it copies. Later writes to the base
   are invisible, which is the point of the copy and a surprise if you still
   hold the old view.
3. **A packed layout is not a faster device.** Contiguous CUDA data still
   launches through the same dispatcher entry; it just gives the kernel a
   stride-1 inner dimension.
4. **`expand` does not allocate the broadcast.** A later `clone` or
   `contiguous` is what materializes the repeated elements.
5. **Sharing storage is not a synchronization mechanism** across streams or
   threads.

## Cases

`case_view_copy.py` checks `untyped_storage().data_ptr()`: `view(4, 3)`
matches the base, `clone` does not, and the inplace `-1` follows the shared
storage only.

`case_stride_contiguity.py` checks that `t()` flips `(4, 1)` to `(1, 4)` and
clears `is_contiguous()`, and that `contiguous()` restores a packed stride
with a new layout.

`TORCH_DEVICE_BACKEND_AUTOLOAD=0` skips out-of-tree accelerator plugins on
import. Both cases run on CPU.

```bash
cd tensor
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_view_copy.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_stride_contiguity.py
```

## Upstream map

| Topic | Path |
| --- | --- |
| Tensor handle | `aten/src/ATen/core/TensorBody.h` |
| Metadata, key set, sizes, strides | `c10/core/TensorImpl.h` |
| Byte buffer | `c10/core/Storage.h`, `c10/core/StorageImpl.h` |
| `view`, `reshape`, `transpose`, `contiguous`, `as_strided` | `aten/src/ATen/native/TensorShape.cpp` |
| Python methods | `torch/_tensor.py` |
| `aten::add` kernels | `aten/src/ATen/native/cpu/`, `aten/src/ATen/native/cuda/` via the dispatcher |

## References

### Official / first-party

- [Tensor views](https://pytorch.org/docs/stable/tensor_view.html) — which ops are views, and when a view is impossible
- [`Tensor.view`](https://pytorch.org/docs/stable/generated/torch.Tensor.view.html) — same-storage reshape; throws if the strides do not fit
- [`Tensor.clone`](https://pytorch.org/docs/stable/generated/torch.Tensor.clone.html) — new storage, copy, still on the autograd graph
- [`Tensor.stride`](https://pytorch.org/docs/stable/generated/torch.Tensor.stride.html) — per-dimension step in elements
- [Tensor tutorial](https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) — shape, dtype, device on the user-facing object
- [Deep Learning with PyTorch: A 60 Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) — tensors as the first object the rest of the stack sits on
- [Memory format tutorial](https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html) — contiguous vs channels-last; when “contiguous” depends on the format
- [Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html) — inplace ops, views, and the version counter

### Deep dives

- [PyTorch internals (Edward Z. Yang, 2019)](http://blog.ezyang.com/2019/05/pytorch-internals/) — Tensor vs Storage, strides, offset, and why a transpose is a metadata change. The dispatcher essay assumes this post

### Community

- [The C10 Dispatcher — tracing `torch.add` (Calvin Woo)](https://calwoo.github.io/notes/concepts/pytorch-internals/dispatcher/) — from the Python binding through `TensorImpl`'s key set to the CUDA kernel; the arithmetic path a view still takes
