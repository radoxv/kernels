# Module `kernels` (P1 — Layer 2 Root)

- **Import:** `import kernels`
- **Files:** `kernels.v`, `kernels_f64_simd.h` (`module kernels`)
- **Runtime imports:** `kernels.cpu`, `kernels.bits`, `kernels.bytes`, `memory`, `base.errors`, `math`
- **Canonical owner of:** `version`, `FpMode`, `OverflowPolicy`, `NanPolicy`, `KernelBackend`, `simd_compiled`, `backend_for`, `active_backend`, high-level slice & `memory.View`/`MutView` reductions and vector ops (`sum_f64`, `sum_i64`, `dot_f64`, `add_into_f64`, `scale_into_f64`, `sum_view_f64`, `dot_view_f64`, `add_view_into_f64`, `find_byte`, `find_byte_view`, `popcount_words`, `popcount_bytes`).

Provides shared explicit floating-point, NaN, and integer overflow policy enums
together with high-level slice and `memory.View` computational kernels backed
by exact scalar reference paths, confined x86-64 GCC/Clang AVX2/FMA kernels
(`kernels_f64_simd.h`), and delegated `kernels.bits`/`kernels.bytes` primitives.

## Error Codes (`20000..20099`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `20001` | `.invalid_input` | `.unset` `FpMode`, `OverflowPolicy`, `NanPolicy`, or `memory.AliasPolicy` |
| `err_length_mismatch` | `20002` | `.invalid_input` | Input/output slice or view lengths do not match |
| `err_nan_or_inf` | `20003` | `.invalid_input` | `NaN` or `±Inf` encountered under `NanPolicy.reject` |
| `err_overflow` | `20004` | `.invalid_input` | Signed integer overflow under `OverflowPolicy.checked` |
| `err_overlap_denied` | `20005` | `.conflict` | Overlapping output and input memory under `memory.AliasPolicy.forbid_overlap` |
| `err_invalid_view` | `20006` | `.invalid_input` | Uninitialized (`is_valid() == false`) `memory.View` or `memory.MutView` |

## Constants & Policy Enums

- `pub const version` — module version string matching `v.mod`.
- `pub enum FpMode { unset, strict, approx }` — zero value `.unset` fails closed with `err_invalid_policy`.
  - `.strict`: deterministic left-to-right IEEE-754 scalar order (`math.fma` where specified), exact reproducibility across platforms.
  - `.approx`: explicit multi-accumulator (4-way unrolled) reduction or refined approximation with documented relative/ULP bound.
- `pub enum OverflowPolicy { unset, checked, saturating, wrapping }` — zero value `.unset` fails closed with `err_invalid_policy`.
- `pub enum NanPolicy { unset, propagate, reject }` — zero value `.unset` fails closed with `err_invalid_policy`.
  - `.reject`: rejects any `NaN` or `±Inf` input (and any non-finite intermediate/result if produced) with `err_nan_or_inf` before mutating outputs.
  - `.propagate`: follows IEEE-754 non-finite propagation rules without failing.
- `pub enum KernelBackend { scalar, swar, sse2, sse42, avx2, avx2_fma }` — informational highest-tier execution backend summary (`sse2` is the native amd64 baseline; individual kernels always dispatch independently on their own required host ISA feature bits via `cpu.host_dispatch_mask()`).
- `pub fn simd_compiled() bool` — delegates to `cpu.simd_compiled()`, reporting whether compiled hardware SIMD kernels are active in this binary.
- `pub fn backend_for(features cpu.Features, compiled_simd bool) KernelBackend` — pure deterministic selection from `(features, compiled_simd)`: when `compiled_simd && features.arch() == .amd64`, returns `.avx2_fma` (`avx2 && fma`), `.avx2` (`avx2`), `.sse42` (`sse42`), or `.sse2` (amd64 baseline); otherwise returns `.swar` (64-bit little-endian) or `.scalar`.
- `pub fn active_backend(features cpu.Features) KernelBackend` — returns `backend_for(features, cpu.simd_compiled())` (informational summary; executable kernels always use host features from `cpu.host_dispatch_mask()`, never synthetic features).

## Public Operations

All functions perform **0 heap allocations on the success path**, are pure /
externally synchronized on caller-supplied `mut out`, and validate policies,
lengths, aliasing, and `.reject` non-finites **before** writing any element to
`out` (error atomicity).

### Slice Kernels
- `pub fn sum_f64(values []f64, mode FpMode, nan_policy NanPolicy) !f64`
  - Returns `0.0` for empty slice after validating `mode` and `nan_policy`.
  - `.strict`: deterministic left-to-right IEEE-754 sum; `.approx`: 4-way multi-accumulator sum + deterministic tail reduction.
- `pub fn sum_i64(values []i64, overflow OverflowPolicy) !i64`
  - Returns `0` for empty slice after validating `overflow`.
  - `.checked`: fails with `err_overflow` on signed 64-bit overflow (exact check, never UB).
  - `.saturating`: clamps each left-to-right addition step to `[min_i64, max_i64]` (so `[max_i64, 1, -1]` saturates to `max_i64` at step 1 and yields `max_i64 - 1` at step 2).
  - `.wrapping`: two's-complement wraparound via `u64` arithmetic (0 signed-overflow UB).
- `pub fn dot_f64(a []f64, b []f64, mode FpMode, nan_policy NanPolicy) !f64`
  - Rejects `a.len != b.len` with `err_length_mismatch`. Returns `0.0` when both empty.
  - `.strict`: left-to-right `acc = math.fma(a[i], b[i], acc)`.
  - `.approx`: 4-way multi-accumulator `math.fma` + tail combine.
- `pub fn add_into_f64(mut out []f64, a []f64, b []f64, alias_policy memory.AliasPolicy, nan_policy NanPolicy) !`
  - Requires `a.len == b.len && out.len == a.len`. Rejects `.unset` policies.
  - Enforces the uniform aliasing law (`docs/ownership-lifetime.md` §2A): `.forbid_overlap` rejects any overlap; `.allow_overlap` permits disjoint or identical-start in-place spans (`out.data == a.data` / `out.data == b.data`) and rejects partial staggered overlap atomically with `err_overlap_denied`.
- `pub fn scale_into_f64(mut out []f64, a []f64, factor f64, alias_policy memory.AliasPolicy, nan_policy NanPolicy) !`
  - Requires `out.len == a.len`. Under `.reject`, rejects non-finite `factor`, `a[i]`, or product `a[i] * factor` before mutating `out`.
- `pub fn find_byte(buf []u8, needle u8) ?int` — delegates directly to `kernels.bytes.find(buf, needle)`.
- `pub fn popcount_words(words []u64) u64` — delegates directly to `kernels.bits.popcount_u64_slice(words)`.
- `pub fn popcount_bytes(buf []u8) u64` — delegates directly to `kernels.bits.popcount_bytes(buf)`.

### `memory.View` / `memory.MutView` Entrypoints (Zero-Copy Interop)
`View.is_valid()` checks construction validity (not live-owner liveness).
Following `radoxv/memory` exclusivity, multi-view mutating functions
require strictly disjoint `MutView` and `View` spans and reject any overlap
with `err_overlap_denied`:
- `pub fn sum_view_f64(view memory.View[f64], mode FpMode, nan_policy NanPolicy) !f64`
- `pub fn dot_view_f64(a memory.View[f64], b memory.View[f64], mode FpMode, nan_policy NanPolicy) !f64`
- `pub fn add_view_into_f64(mut out memory.MutView[f64], a memory.View[f64], b memory.View[f64], nan_policy NanPolicy) !`
- `pub fn add_assign_view_f64(mut dst memory.MutView[f64], rhs memory.View[f64], nan_policy NanPolicy) !`
- `pub fn scale_in_place_view_f64(mut dst memory.MutView[f64], factor f64, nan_policy NanPolicy) !`
- `pub fn find_byte_view(view memory.View[u8], needle u8) !(int, bool)` — returns `(index, true)` on first match, `(0, false)` when absent, and fails with `err_invalid_view` when `!view.is_valid()`.
