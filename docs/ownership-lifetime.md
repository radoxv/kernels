# Ownership, Lifetime (`-gc none`), Precision, and Error Atomicity

This document specifies the memory ownership, `-gc none` cleanup, concurrency,
floating-point/ISA discipline, and error-atomicity contracts for
`radoxv/kernels` under both **V default GC** and **`-gc none`** (0 leaks and 0
ASan/UBSan findings verified on Linux x86-64 across all native module test
suites and `examples/basic` via `make lsan`; DRIFT bridge adapters run separately
under `-gc none` via `make drift-gate`).

---

## 1. Dual-Mode Ownership Matrix (GC Default & `-gc none`)

| Category | Public types | Cleanup under `-gc none` | Copy rule |
| --- | --- | --- | --- |
| **Pure value structs & enums (0 heap)** | `FpMode`, `OverflowPolicy`, `NanPolicy`, `KernelBackend`, `Arch`, `Feature`, `Features`, `Topology`, `CacheInfo`, `DispatchPolicy`, `DispatchChoice`, `Sha256Hasher`, `WithinOutcome`, `MyersPatternU8`, `MyersPatternU32`, `Algorithm`, `Seed`, `Rng`, `Dimension`, `Unit`, `Quantity`, `Bytes`, `ByteUnit`, `Rate`, `RoundingMode`, `Decimal`, `DecimalContext`, `Currency`, `Money`, `FastDivider32`, `FastDivider64`, `Accumulator`, `RootMethod`, `Bracket`, `RootOptions`, `RootResult`, `Moments`, `OutOfRangePolicy`, `QuantileConfig`, `RankPolicy`, `FitOptions`, `LinearFit` | None | Freely copyable (note: copying an `Rng` forks its deterministic stream from that exact state; use `rng.split()` for independent worker streams) |
| **Input descriptor with borrowed `string`** | `cpu.KernelCandidate` (`name string` is caller-owned input metadata only) | Caller retains ownership of `name`; `choose_kernel` returns value-only `DispatchChoice` (never borrowing `name`) | Pass by slice; valid for the duration of `choose_kernel` |
| **Non-owning borrowed views (reused from `memory`)** | `memory.View[T]`, `memory.MutView[T]` | Never free/destroy | `View.is_valid()` checks construction validity, not live-owner liveness. Following `radoxv/memory` exclusivity, multi-view arithmetic (`add_view_into_f64`, `add_assign_view_f64`) requires strictly disjoint `MutView` and `View` spans; in-place scaling uses single-handle `scale_in_place_view_f64` |
| **Single-owner heap containers** | `stats.Histogram`, `stats.QuantileSketch`, `stats.DDSketch`, `stats.OlsFit` | Call `destroy()` idempotently once owned use ends | **Single owner only (copying forbidden by contract):** shallow copies alias internal slice pointers and become dangling/UAF if the original is destroyed; `QuantileSketch.destroy()` frees every inner compactor level slice before freeing the outer slice array; `DDSketch.destroy()` frees both positive and negative bin slices |
| **Owned formatted strings** | Strings returned by `Decimal.format()`, `Money.format()!`, `Currency.code()!` | Caller owns returned `string` and frees it under `-gc none` (or uses zero-alloc `format_into(mut buf []u8)` / `Currency.code_bytes()`) | Independent heap allocation per call |
| **Errors (`IError`)** | All `base.errors.new_literal(...)` returns | Release with `base.errors.destroy_error(err)` when handling errors without propagating | Static-literal message payload (0 message string leaks; `IError` interface box itself is heap-allocated on error paths and freed by `errors.destroy_error`) |

---

## 2. Explicit Lifetime, Aliasing, and Concurrency Rules

### A. Uniform Slice Aliasing Law (`memory.AliasPolicy`)
1. All `*_into` slice kernels across `kernels`, `kernels.bits`, `kernels.bytes`, and `kernels.arith` take `mut out` as their first parameter and an explicit `memory.AliasPolicy` (`.unset` fails closed with `err_invalid_policy`).
2. Under `AliasPolicy.forbid_overlap`, any byte-range overlap between `out` and any input slice is detected in O(1) before writing a single element, returning `err_overlap_denied` with `out` completely untouched.
3. Under `AliasPolicy.allow_overlap`, **only strictly disjoint OR identical-start in-place spans (`out.data == src.data`)** are permitted. Any partial staggered overlap (`out` overlaps an input slice with `out.data != src.data`) is rejected atomically with `err_overlap_denied` before mutating a single byte.
4. For `memory.View`/`memory.MutView` entrypoints (`add_view_into_f64`, `add_assign_view_f64`), `radoxv/memory` forbids holding overlapping `View` and `MutView` handles during mutation; therefore view operations unconditionally require strictly disjoint spans and reject any overlap with `err_overlap_denied`.
5. All `*_into` slice kernels perform **0 heap allocations on the success path** (and 0 scratch allocations on failure; only the returned `IError` box allocates on failure and must be freed with `errors.destroy_error(err)` under `-gc none`).

### B. Non-Cryptographic PRNG Concurrency (`kernels.random`)
1. `Rng` has **0 global mutable state** and **0 heap allocations**.
2. A single `Rng` instance is thread-confined (not internally locked). For concurrent workers, derive independent streams upfront with `mut child := parent.split()!` and hand each worker exclusive ownership of its `Rng`.
3. `make tsan` exercises concurrent `cpu.features()` / `cpu.topology()` / `cpu.cache_info()` reads and concurrent split-stream `Rng` workers under ThreadSanitizer to verify 0 data races.

### C. Heap Containers in `kernels.stats`
1. `Histogram` pre-allocates `edges []f64` and `counts []u64` once during `new_histogram`; `observe()` and `merge()` perform **0 heap allocations**. `destroy()` frees both slices and resets `initialized = false` idempotently.
2. `QuantileSketch` owns a pre-allocated 64-slot `levels [][]f64` table and deterministic `rng_seed`/`rng_step` state (reseeded per compaction via `kernels.random.seeded` so the pinned V compiler does not heap-promote the struct under `-gc none`). Every inner slice is sized explicitly and freed before freeing the outer `levels` slice in `destroy()` to prevent leaks and use-after-free.
3. `OlsFit` owns `coeffs []f64` (exact length `cols`). Both temporary QR matrices and `coeffs` (until ownership transfer) are freed via `defer` on every error exit path (0 leaks on rank-deficient, overflow, or NaN rejection).

---

## 3. Error Atomicity Matrix

| Module | Operations | State on Error |
| --- | --- | --- |
| `kernels` | `add_into_f64`, `scale_into_f64`, `add_view_into_f64`, `sum_*`, `dot_*` | `out` completely unchanged on `.unset` policy, length mismatch, overlap denied, or rejected NaN/Inf (preflight scan runs before any write) |
| `kernels.cpu` | `choose_kernel` | Pure selection; rejects `.unset` policy or empty/missing-fallback candidate list without side effects |
| `kernels.bits` | `bitwise_*_into`, `decode_set_bits_into` | `out` / `dst` completely unchanged on `.unset` policy, length mismatch, disallowed/staggered overlap, invalid `bit_len`, or insufficient `dst.len` |
| `kernels.bytes` | `xor_into`, `and_into`, `or_into`, `equal_mask_slice`, `validate_utf8` | `out` completely unchanged on `.unset` policy, length mismatch, or disallowed/staggered overlap |
| `kernels.edit` | `distance_*_into`, `within_*_into`, `compile_myers_*`, `MyersPattern*.{distance,within,distance_batch_into,within_batch_into}`, `myers_*_batch_into`, `block_myers_*_into`, `wfa_*_into`, `hirschberg_script_u8_into` | `scratch` and output slices (`out`/`dst`) completely unchanged on negative `max_dist`, undersized `scratch`/`out`/`dst`, length mismatch, pattern > 64, uninitialized receiver, or overflow; exceeding `max_dist` returns `WithinOutcome{ within: false, distance: 0 }`, not an error |
| `kernels.arith` | `axpy_into`, `fma_slice_into`, `reciprocal_into`, `prefix_sum_*_into`, `FastDivider*.divide_slice_into` | `out` / `y` completely unchanged on `.unset` policy, length mismatch, disallowed/staggered overlap, NaN/Inf rejection, or integer overflow (preflight validates before mutating `out`) |
| `kernels.random` | `seeded`, `split`, `next_*`, `normal`, `uniform_f64`, `exponential`, `bernoulli`, `shuffle`, `sample_indices_into` | Invalid parameters or uninitialized `Rng` fail closed before advancing RNG state or mutating `items`/`out` |
| `kernels.units` | `new_quantity`, `convert`, `add`, `sub`, `mul`, `div`, `Bytes.*`, `duration_*_checked`, `new_rate` | Pure value operations; overflow, NaN/Inf, zero divisor, and dimension mismatches fail closed with no mutation |
| `kernels.decimal` | `parse`, `format_into`, `round`, `DecimalContext.{add,sub,mul,divide}`, `Money.*` | Pure value operations; `format_into` and `split_equal_into` leave destination slice unchanged on failure; currency mismatch, division by zero, `.exact` inexactness, and overflow fail closed |
| `kernels.numeric` | `Accumulator.add`, `Accumulator.merge`, `sum_*`, `dot_compensated`, `norm_l2`, `mean`, `variance`, `std_dev`, `covariance`, `root` | `Accumulator.add` leaves receiver unchanged on `.reject` non-finite or `u64` count overflow; `Accumulator.merge` is pure value-returning |
| `kernels.stats` | `Moments.add`, `Moments.merge`, `Histogram.{observe,merge}`, `QuantileSketch.{observe,merge}`, `DDSketch.{add,merge}`, `fit_linear`, `fit_ols` | `Moments.add`, `Histogram.{observe,merge}`, `QuantileSketch.{observe,merge}`, and `DDSketch.{add,merge}` leave receiver completely unchanged on non-finite rejection, edge/policy/config mismatch, out-of-range `.reject`, `u64` count overflow, or uninitialized receiver; `Moments.merge` is pure value-returning; `fit_ols` frees all scratch buffers on failure |

---

## 4. Semantic Lint Rules & Pinned-V `-gc none` Invariants

`vlint.toml` sets `gc_none = true`, matches `v_version` to `.v-version`, and
configures the build, FFI, and memory rules. Key invariants:
- **`mem-loop-alloc`, `mem-append-uncapped-alloc`, `mem-loop-clone-alloc`:**
  Avoid hidden allocations and unbounded `<<` growth in loops; pre-size slices.
- **`mem-or-err-leak`:** Every `or {}` block handling an owned `IError` either
  propagates it or frees it via `errors.destroy_error(err)`.
- **`mem-error-return-leak`:** Register cleanup before a later fallible call can
  return early. Use a helper for per-iteration ownership rather than a loop-scoped `defer`.
- **`ffi-float-cast-unchecked`:** Every `f64`/`f32` value is explicitly
  guarded with finite (`!math.is_nan(x) && !math.is_inf(x, 0)`) and range
  checks before any integer cast.
- **`build-prod-fp-contract-hazard`, `build-fast-math-fp-conflict`:** No
  `-ffast-math`, `-Ofast`, or `-prod` builds without `-ffp-contract=off` in `Makefile`.
- **`ffi-isa-header-hazard`:** No translation-unit-wide ISA `#flag` directives
  or unguarded ISA intrinsic header includes.
- **`mem-direct-array-oob`, `mem-typed-array-uaf`, `mem-push-free-uaf`,
  `mem-borrowed-slice-uaf`, `mem-elem-deep-free-uaf`, `mem-view-owner-free-uaf`:**
  Check bounds on public indexing, free only owned storage, and never use a
  borrowed view after its owner is destroyed.

### Pinned V `-gc none` Escape-Analysis Note
On the pinned V baseline (`.v-version`, `vlib/v/transform/call_provenance_borrow.v`), unwrapping narrow-scalar
Results (`!u8`, `!u16`, `!i32`, `!bool`) inside a function that also owns
stack-allocated resource structs can cause the compiler to heap-promote
(`memdup`) local wrappers without freeing them under `-gc none`. Isolate
narrow-scalar Result unwraps in helper functions taking `mut T` / `&T`
parameters whenever combining them with heap-owning structs under `-gc none`.
