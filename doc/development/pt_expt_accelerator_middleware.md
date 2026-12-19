# `pt_expt` accelerator middleware SPI

This documents the opt-in interfaces that let an out-of-tree accelerator
package drive `dp --pt-expt train` / `freeze` / `test` without editing DeePMD
source. The interfaces are device-agnostic and stay inert on a stock host.

## 1. Training-engine SPI (fail-closed)

`deepmd.pt_expt.accelerator` exposes a lazy registry:

- `register_engine(name, factory, *, api_version=1)` registers a factory
  without importing the accelerator runtime. Names must match
  `[a-z][a-z0-9_-]{0,63}`; re-registering the same name with a different
  factory raises `ValueError`.
- A factory returns an engine object that must expose `api_version == 1`,
  `supports(request) -> bool`, and `train_step(request, ...)`.
- `resolve_engine(name, policy)` owns discovery. `policy` is one of
  `off`, `auto`, `required`:
  - `off` returns before any entry-point discovery.
  - `auto` resolves a missing, unavailable or contract-invalid provider to the
    native path and logs one `resolved=native` warning.
  - `required` raises (never silently degrades): missing provider ->
    `ImportError`, contract/API-version violation -> `RuntimeError`/`TypeError`.
- Entry-point group: `deepmd.pt_expt.training_engine`; a provider may instead
  be registered in-process before resolution.

A provider signals its own refusal with `EngineUnavailableError`; under
`required` this propagates before any training step or checkpoint is written.

`deepmd.pt_expt.engine_spi` carries the shared `TrainingEngineRequest` /
`TrainingEngineResult` dataclasses and `validate_and_assign_gradients`, which
checks the returned gradient map against the live parameters before assigning.

Configuration is validated in `deepmd.utils.argcheck` as
`training.acceleration.{policy,engine}`. The default is `policy="off"`, so a
host without any provider is unchanged.

## 2. Evaluation graph-replay SPI

`deepmd.pt_expt.infer.graph_replay` lets an opt-in provider replay a bounded,
pure, evaluation-only graph lower across repeated frames. It is discovery-based,
supports a cached provider lookup, and returns `None` (native path) on any
preflight refusal before caller inputs or persistent state are touched. Replay
failures after the graph has started propagate and are never retried.

## 3. Frame-pool contract

`deepmd.pt_expt.train.frame_pool` defines the fixed-capacity frame field rules
used by multi-frame `auto:<N>` batches: only the `E` axis may be padded, the
padded tail carries legal indices/nonzero vectors/a false mask, frame counts are
copied to fixed addresses, and CSR/spin/side arguments are ineligible.

## 4. Zero-hardcode principle

The byte-level consumer tree introduces **no `torch.musa` reference**. The
shared changes are device-agnostic:

- DPA4C graph edge precision is aligned in `deepmd/dpmodel`/`graph_lower`.
- Masked loss reductions stay in the input FP32 dtype (`safe_denominator` and
  the FP32 masked-reduction mode) so a generic FP32 backend does not promote to
  FP64 `torch.where`.
- Sampler state is preserved across validation restarts.
- Entry-point discovery, the training-acceleration schema, the `auto:N`
  ceiling rule (`batch_size.ceil_div`) and the zero-safe denominator are each
  defined once and shared by all call sites.

An accelerator package registers itself through the SPI and never patches
DeePMD internals.

## 5. Test method

From a built checkout:

```sh
python -m pytest -q source/tests/pt_expt/test_accelerator_spi.py
python -m pytest -q source/tests/pt_expt/infer/test_graph_replay.py
python -m pytest -q source/tests/pt_expt/train/test_frame_pool.py
python -m pytest -q source/tests/pt_expt/test_sampler_checkpoint.py
python -m pytest -q source/tests/pt_expt/descriptor/test_dpa4c_edge_dtype.py
python -m pytest -q source/tests/common/dpmodel/test_loss_ener.py source/tests/common/dpmodel/test_loss_reduction.py
```

`test_accelerator_spi.py` covers default-`off` (no discovery), `auto` native
fallback, `required` refusal, the engine contract/API-version checks and the
`training.acceleration` schema. The loss/sampler/edge tests are device-free and
run on CPU.
