# greenctx — CUDA Green Contexts (`torch.cuda.green_contexts`)

## Role

GPU apps increasingly run **several independent components in one process**:
a latency-sensitive kernel (NCCL/comms, small critical op) beside a
throughput worker (GEMM / decode), or preprocessing beside inference. They
share one device’s **SMs** and **workqueues**.

Existing tools are blunt:

| Tool | What it does | Gap |
| --- | --- | --- |
| Default / primary context | Whole device for the process | No SM carveout |
| Stream **priority** | Scheduler prefers high-prio work | **Cannot preempt** a block already on an SM |
| Heavyweight CUDA contexts | Old multi-context model | Context-switch cost; not designed for fine partitions |

**Green contexts** fix the targeting problem: a lightweight context bound, at
creation, to a **provisioned subset of resources**. Work on streams created
from that green context can only use those SMs (and optional workqueues), so a
critical partition can start **without waiting for bulk blocks to drain**.

This story follows NVIDIA’s blog
[Control How Your GPU Shares Work with Green Contexts](https://developer.nvidia.com/blog/control-how-your-gpu-shares-work-with-green-contexts/)
and maps each Runtime step to PyTorch’s Python wrapper.

## Why priority is not enough (blog numbers)

Stream priority is still useful — but it has a **ceiling**. When bulk kernels
saturate every SM, the critical kernel’s thread blocks wait for the next free
SM. Priority does not kick a running block off hardware.

On a **Blackwell** GPU with **148 SMs**, same critical + bulk workload:

| Mode | Critical kernel latency |
| --- | --- |
| Green-ctx (**8** SMs critical / **140** bulk) | **0.007 ms** |
| Default ctx, **high-priority** critical | 0.140 ms |
| Default ctx, **equal** priority | 3.727 ms |

Priority alone ≈ **27×** better than equal priority; green-ctx carveout is
another ≈ **20×** on top of priority, because critical SMs are never filled by
bulk. Tradeoff: bulk sees fewer SMs.

<img src="images/priority_vs_greenctx.jpg" width="640" alt="Priority drain wait vs Green Context dedicated SMs" />

Typical targets: **comm ∩ GEMM overlap**, multi-component inference, Holoscan-
style pipelines that must start ASAP.

## Two resources green contexts control

1. **SMs** — spatial partition of streaming multiprocessors. Kernels on a
   green-ctx stream are limited to the provisioned SM set.
2. **Workqueues (WQs)** — independent stream-ordered workloads can otherwise
   land on the **same** underlying queues and get **false serialization** even
   when SMs are free. Provisioning WQ configs (`balanced` scope, concurrency
   limit) expresses expected concurrency and reduces that interference.

Green contexts are **lightweight** to create/destroy and do **not** implicitly
synchronize unrelated GPU work. They are **opt-in / additive**: full-device
eager code keeps working; you adopt carveouts where predictability matters.

## Explicit programming model (blog)

**Traditional Runtime** — stream target is **implicit** (current device /
primary context when the stream was created):

```c
cudaSetDevice(device);
cudaStream_t s;
cudaStreamCreate(&s);
kernel<<<grid, block, 0, s>>>();
```

**Green-context Runtime** — stream target is **explicit** (handle from
`cudaGreenCtxCreate`):

```c
cudaExecutionContext_t greenCtx;
cudaGreenCtxCreate(&greenCtx, desc, device, 0);
cudaStream_t s;
cudaExecutionCtxStreamCreate(&s, greenCtx, cudaStreamNonBlocking, priority);
kernel<<<grid, block, 0, s>>>();
```

The rest of the app stays stream-based. Full-device APIs that need a handle can
use `cudaDeviceGetExecutionCtx()`.

PyTorch’s `ctx.Stream()` + `torch.cuda.stream(stream)` is the same idea:
**do not rely on deprecated `set_context` / `pop_context`** for new code.

## Call path (`torch.cuda.green_contexts`)

From the Python wrapper down to the Driver APIs that actually provision SMs
and bind streams:

<img src="images/greenctx_call_stack.jpg" width="640" alt="GreenContext Python API through pybind, ATen, resource carve, cuGreenCtxCreate, stream create, CUDA driver" />

1. **`torch.cuda.green_contexts`** — `GreenContext.create(...)` / `ctx.Stream()`
   / (legacy) `set_context` · `pop_context` in `torch/cuda/green_contexts.py`.
2. **`torch/csrc/cuda/GreenContext.cpp`** — pybind class
   `torch._C._CUDAGreenContext`; `Stream()` returns
   `torch.cuda.ExternalStream` wrapping the raw `CUstream`.
3. **`at::cuda::GreenContext`** — `ATen/cuda/CUDAGreenContext.cpp` owns the
   `CUgreenCtx`, converted `CUcontext`, and a small stream pool
   (`kStreamPerGreenContextPool`).
4. **Resource carve** — `cuDeviceGetDevResource` (SM and optional WQ) →
   `cuDevSmResourceSplitByCount` → pack resources →
   `cuDevResourceGenerateDesc`.
5. **`cuGreenCtxCreate`** — provision the green context
   (`CU_GREEN_CTX_DEFAULT_STREAM`); then `cuCtxFromGreenCtx` for the
   convertible primary-like handle used by set/pop.
6. **`cuGreenCtxStreamCreate`** — non-blocking side stream bound to that green
   ctx; wrapped as `CUDAStream` / `ExternalStream` for Python.
7. **CUDA Driver** — kernels / memops launched under
   `with torch.cuda.stream(stream)` run only on the provisioned SMs/WQs.

`create` covers steps 4–5; `Stream()` is step 6. The Runtime names in the
blog (`cudaGreenCtxCreate`, `cudaExecutionCtxStreamCreate`, …) are the same
surface with `cuda*` prefixes — PyTorch’s ATen path uses the Driver `cu*`
entry points via `c10::cuda::DriverAPI`.

## CUDA Runtime recipe (blog §Example) ↔ PyTorch

NVIDIA’s critical/bulk sample does four host steps. PyTorch collapses most of
them inside `GreenContext.create` / `split`, but the **same objects** exist
underneath.

<img src="images/python_vs_runtime.jpg" width="640" alt="Python API mapped to CUDA Runtime steps" />

### Step-by-step correspondence

| # | CUDA Runtime (blog) | What it does | PyTorch (`torch.cuda.green_contexts`) |
| --- | --- | --- | --- |
| 1 | `cudaDeviceGetDevResource(dev, &all_sm, cudaDevResourceTypeSm)` | Fetch the device’s full SM resource | Hidden inside `create` / `SMPartition.from_device()` |
| 2 | `cudaDevSmResourceSplit(&critical, 1, &all_sm, &remaining, …)` with `smCount = smCoscheduledAlignment` (or your counts) | Carve **disjoint** SM groups + remainder | `GreenContext.split(num_sms=(8, 140), …)` or `SMPartition.split(...)` |
| 3 | Build `cudaDevResource` WQ config (`sharingScope = GreenCtxBalanced`, `wqConcurrencyLimit = 2`); `cudaDevResourceGenerateDesc` packing **SM + WQ** | Descriptor = provisioned resource set | `workqueue_scope="balanced"`, `workqueue_concurrency_limit=…` |
| 4 | `cudaGreenCtxCreate(&ctx, desc, device, 0)` | **Provision** resources → `cudaExecutionContext_t` | `GreenContext` / `GreenContext.create(...)` |
| 5 | `cudaExecutionCtxStreamCreate(&stream, ctx, NonBlocking, prio)` | Stream **bound** to that green ctx | `stream = ctx.Stream()` |
| 6 | Launch on `crit_stream` / `bulk_stream`; time with `cudaEvent*` | Work only sees its SM/WQ partition | `with torch.cuda.stream(stream): ...` + `torch.cuda.Event` |

Coscheduled alignment (`smCoscheduledAlignment`) matters: SM group sizes are
hardware-constrained. CUDA validates counts; PyTorch does **not** silently
round in the documented split path — invalid sizes fail at create/split time.

### Minimal PyTorch usage

```python
from torch.cuda.green_contexts import GreenContext

# Carve N SMs (+ optional workqueue isolation)
ctx = GreenContext.create(
    num_sms=8,
    workqueue_scope="balanced",          # maps to GreenCtxBalanced WQ scope
    workqueue_concurrency_limit=2,       # maps to wqConcurrencyLimit
    device_id=0,
)
# Actual allocation may differ from request on some stacks — check when exposed:
# print(ctx.sm_count)

stream = ctx.Stream()                    # ≈ cudaExecutionCtxStreamCreate
with torch.cuda.stream(stream):          # launches target this green ctx
    y = x @ w
```

### Disjoint partitions (preferred for critical + bulk)

Independent `create(num_sms=…)` calls **do not guarantee** non-overlapping SMs.
For the blog’s critical/bulk pattern, split once:

```python
# Requires newer CUDA driver/bindings (see torch.cuda docs; often 13.1+)
crit, bulk = GreenContext.split(
    num_sms=(8, 140),                    # example sizes — use your GPU’s SM count
    coscheduled_sm_count=…,              # optional alignment hint
    device_id=0,
)
crit_stream = crit.Stream()
bulk_stream = bulk.Stream()

# saturate bulk partition …
with torch.cuda.stream(bulk_stream):
    ...
# critical work on dedicated SMs …
with torch.cuda.stream(crit_stream):
    ...
```

To keep a **remainder** for later subdivision, use `SMPartition.from_device()` →
`split` → wrap pieces in `GreenContext(sm_partition=…)`.

<img src="images/greenctx_lifecycle.jpg" width="640" alt="Create → Stream → run → event sync" />

### Synchronization (unchanged rules)

Green-ctx streams are still **custom CUDA streams**. Ordering vs other streams
(or another green ctx) is **not** automatic — use events / `wait_stream`
([`../cuda`](../cuda/)), same as the blog’s `cudaEventRecord` around the
critical kernel.

## Requirements / availability

| Piece | Typical bar |
| --- | --- |
| CUDA Driver green ctx | ≥ **12.4** (Driver API) |
| CUDA Runtime exposure | **13.1+** strongly recommended (blog “Getting started”) |
| PyTorch docs path | CUDA ≥ **12.8** + [`cuda.bindings`](https://nvidia.github.io/cuda-python/) |
| Workqueue knobs | Newer stack (docs: often **13.1+**) |
| Build flag | `torch.cuda.green_contexts.SUPPORTED` / `torch._C._CUDAGreenContext` |

Always check `SUPPORTED` before create; this module’s case **SKIP**s when the
stack cannot provision a green context.

## What greenctx does *not* fix

1. **Bulk throughput** — SMs given to critical work are gone from the bulk
   partition (explicit tradeoff in the blog).
2. **Automatic overlap** — you still must launch both sides and keep streams
   busy; carveout only removes SM contention / drain wait.
3. **Overlapping `create` calls** — use `split` / `SMPartition` for disjointness.
4. **MPS / dynamic parallelism caveats** — CUDA may allow extra SMs in some
   configs; see the Programming Guide.
5. **Graphs / allocator policy** — orthogonal; see [`../cudagraph`](../cudagraph/),
   [`../allocator`](../allocator/).
6. **API stability** — PyTorch marks the wrapper **beta**; prefer
   `Stream()` over deprecated `set_context` / `pop_context`.

## Cases

```bash
cd greenctx
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python case_greenctx_basic.py
```

Smoke flow: check `SUPPORTED` → `create(num_sms=…)` → `ctx.Stream()` → tiny
matmul → SKIP with a clear reason if CUDA/bindings/build are missing.

## Upstream map

| Topic | Path / symbol |
| --- | --- |
| Python | `torch/cuda/green_contexts.py` |
| pybind | `torch/csrc/cuda/GreenContext.cpp` → `torch._C._CUDAGreenContext` |
| ATen | `aten/src/ATen/cuda/CUDAGreenContext.{h,cpp}` · `at::cuda::GreenContext` |
| Driver create | `cuGreenCtxCreate` (+ `cuCtxFromGreenCtx`) |
| Driver stream | `cuGreenCtxStreamCreate` → `ExternalStream` / `CUDAStream` |
| Resource query/split | `cuDeviceGetDevResource`, `cuDevSmResourceSplitByCount`, `cuDevResourceGenerateDesc` |
| Runtime equivalents (blog) | `cudaGreenCtxCreate`, `cudaExecutionCtxStreamCreate`, `cudaDeviceGetDevResource`, … |
| Full device ctx | `cudaDeviceGetExecutionCtx` |

## References

### NVIDIA (primary)

- [Control How Your GPU Shares Work with Green Contexts](https://developer.nvidia.com/blog/control-how-your-gpu-shares-work-with-green-contexts/) — priority ceiling, Runtime vs traditional model, critical/bulk recipe + Table 1
- [CUDA Programming Guide — §4.7 Green Contexts](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html)
- [CUDA Runtime — Execution Context / `cudaGreenCtxCreate`](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION__CONTEXT.html)
- [CUDA Driver API — Green Contexts](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)
- [cuda.bindings](https://nvidia.github.io/cuda-python/)

### PyTorch

- [`torch.cuda` — Green Contexts (experimental)](https://pytorch.org/docs/main/cuda.html)
- [`GreenContext`](https://pytorch.org/docs/main/generated/torch.cuda.green_contexts.GreenContext.html) · [`SMPartition`](https://pytorch.org/docs/main/generated/torch.cuda.green_contexts.SMPartition.html)
- [PR #159104](https://github.com/pytorch/pytorch/pull/159104)

### Related in this repo

- Streams / events: [`../cuda`](../cuda/)
- Graphs: [`../cudagraph`](../cudagraph/)
- Distributed overlap: [`../distributed`](../distributed/)
