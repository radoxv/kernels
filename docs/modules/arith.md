# Module `kernels.arith` (P2 — Layer 4, V6 `kernels.math` Surface)

- **Import:** `import kernels.arith`
- **Files:** `arith/arith.v`, `arith/arith_simd.h` (`module arith`)
- **Runtime imports:** `kernels.cpu`, `kernels`, `kernels.numeric`, `memory`, `base.errors`, `math`, `math.bits`
- **Canonical owner of:** `axpy_into`, `fma_slice_into`, `FastDivider32`, `FastDivider64`, `reciprocal_into`, `prefix_sum_i64_into`, `prefix_sum_u64_into`, `prefix_sum_f64_into`, `prefix_sum_compensated_f64_into`.

Implements the V6 `kernels.math` numeric slice kernel surface with explicit
floating-point (`kernels.FpMode`), NaN (`kernels.NanPolicy`), overflow
(`kernels.OverflowPolicy`), and aliasing (`memory.AliasPolicy`) policies.
On native x86-64 GCC/Clang builds, `arith/arith_simd.h` accelerates `axpy_into`
and `fma_slice_into` (including vectorized `.reject` finiteness preflight) via
`target("avx2,fma")` for `.strict` and `target("avx2")` with explicit compiler
contraction barriers (`optimize("fp-contract=off")` on GCC plus inline assembly
optimization barriers between multiply and add for both GCC and Clang) for
unfused `.approx`, preserving bit-exact IEEE-754 results for every non-NaN value.
Named `kernels.arith` because the pinned V compiler (`.v-version`) resolves any `<root>/math/` subdirectory
as shadowing `vlib/math` across the entire repository (see
`docs/architecture.md`). All functions perform **0 heap allocations on the
success path**.

## Error Codes (`20400..20499`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `20401` | `.invalid_input` | `.unset` `FpMode`, `NanPolicy`, `OverflowPolicy`, or `memory.AliasPolicy` |
| `err_length_mismatch` | `20402` | `.invalid_input` | Input/output slice lengths differ |
| `err_overlap_denied` | `20403` | `.conflict` | Disallowed or conflicting overlap between output and inputs |
| `err_nan_or_inf` | `20404` | `.invalid_input` | `NaN` or `±Inf` encountered under `NanPolicy.reject` |
| `err_zero_divisor` | `20405` | `.invalid_input` | `divisor == 0` in `FastDivider32` / `FastDivider64` |
| `err_overflow` | `20406` | `.invalid_input` | Integer overflow in `prefix_sum_i64_into` or `prefix_sum_u64_into` under `.checked` |
| `err_uninitialized` | `20407` | `.invalid_input` | Operation on zero-value `FastDivider32{}` or `FastDivider64{}` |

## Public Types & Operations

### FMA & AXPY (`y[i] = a * x[i] + y[i]`)
- `pub fn axpy_into(mut y []f64, a f64, x []f64, mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) !`
  - Requires `y.len == x.len` and non-unset policies.
  - Preflight validates uniform aliasing (`docs/ownership-lifetime.md` §2A) and (under `NanPolicy.reject`) finite `a`, finite `x[i]`, finite `y[i]`, and finite result before writing any element to `y`.
  - `.strict`: computes exact single-rounding IEEE-754 fused multiply-add `math.fma(a, x[i], y[i])` (e.g. `a=1+2^-27, x=1-2^-27, y=-1.0 -> -2^-54`).
  - `.approx`: computes two-rounding IEEE-754 `(a * x[i]) + y[i]` (absolute error relative to exact real value bounded by `0.5 * ulp(|a * x[i]|) + 0.5 * ulp(|(a * x[i]) + y[i]|)`; can suffer catastrophic cancellation when `a * x[i] ≈ -y[i]`, yielding `0.0` on the vector above).
- `pub fn fma_slice_into(mut out []f64, a []f64, b []f64, c []f64, mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) !`
  - Computes `out[i] = a[i] * b[i] + c[i]` (exact `math.fma` in `.strict`, two-rounding unfused in `.approx`), error-atomic on length mismatch, disallowed/staggered overlap, or `.reject` non-finite.

### Magic Integer Division (`FastDivider32`, `FastDivider64`)
Granlund-Montgomery precomputed multiplier/shift unsigned division, 100% exact
over the full `u32` (`0..max_u32`) and `u64` (`0..max_u64`) domains, including
`d == 1`, powers of two, `d >= 2^63`, and `n == max_u64`. Zero-value
`FastDivider32{}` / `FastDivider64{}` has `is_valid() == false` and fails closed.

- `pub struct FastDivider32` (private fields: `div u32`, `mul u64`, `shift u8`, `add_flag bool`, `is_pow2 bool`, `valid bool`)
  - `pub fn new_fast_divider_u32(divisor u32) !FastDivider32` — rejects `divisor == 0` with `err_zero_divisor`.
  - `pub fn (d FastDivider32) is_valid() bool`
  - `pub fn (d FastDivider32) divisor() u32`
  - `pub fn (d FastDivider32) divide(n u32) !u32` — returns `n / d.divisor()` exactly; fails with `err_uninitialized` if `!d.is_valid()`.
  - `pub fn (d FastDivider32) mod(n u32) !u32` — returns `n % d.divisor()` exactly.
  - `pub fn (d FastDivider32) div_mod(n u32) !(u32, u32)` — returns `(q, r)` with `q * d + r == n && r < d`.
  - `pub fn (d FastDivider32) divide_slice_into(mut out []u32, input []u32, alias_policy memory.AliasPolicy) !`
- `pub struct FastDivider64` (private fields: `div u64`, `mul u64`, `shift u8`, `add_flag bool`, `is_pow2 bool`, `valid bool`, using `math.bits.mul_64` / `div_64`)
  - `pub fn new_fast_divider_u64(divisor u64) !FastDivider64` — rejects `divisor == 0` with `err_zero_divisor`.
  - `pub fn (d FastDivider64) is_valid() bool`
  - `pub fn (d FastDivider64) divisor() u64`
  - `pub fn (d FastDivider64) divide(n u64) !u64`
  - `pub fn (d FastDivider64) mod(n u64) !u64`
  - `pub fn (d FastDivider64) div_mod(n u64) !(u64, u64)`
  - `pub fn (d FastDivider64) divide_slice_into(mut out []u64, input []u64, alias_policy memory.AliasPolicy) !`

### Reciprocal + Newton-Raphson (`reciprocal_into`)
- `pub fn reciprocal_into(mut out []f64, x []f64, mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) !`
  - Requires `out.len == x.len` and non-unset policies.
  - **Special-value contract:**
    - Under `NanPolicy.reject`: rejects any `NaN`, `±Inf`, or `±0.0` (whose reciprocal is `±Inf`), and any tiny subnormal whose reciprocal overflows to `±Inf`, with `err_nan_or_inf` **before** modifying `out`.
    - Under `NanPolicy.propagate`: preserves IEEE-754 special values and sign bits (`+0.0 -> +Inf`, `-0.0 -> -Inf`, `+Inf -> +0.0`, `-Inf -> -0.0`, `NaN -> NaN`).
  - **Accuracy contract:**
    - `.strict`: exact IEEE-754 `1.0 / x[i]`.
    - `.approx`: seeds with `f64(f32(1.0) / f32(x[i]))` for normal magnitudes in `[1e-35, 1e35]` (falling back to scaled exact `1.0 / x[i]` outside `f32` normal range, including subnormal inputs and `max_f64` whose reciprocal is subnormal) followed by 2 Newton-Raphson iterations `r = r * math.fma(-x[i], r, 2.0)`. Guaranteed relative error `<= 4.0 * 2^-52` (`<= 8.9e-16`), verified separately from ULP distance (note: `.approx` exists as the portable reference for hardware approximate-reciprocal + NR refinement; it does not claim to outperform hardware scalar `divsd`).

### Inclusive Prefix Scan (`prefix_sum_*_into`)
- `pub fn prefix_sum_i64_into(mut out []i64, x []i64, overflow kernels.OverflowPolicy, alias_policy memory.AliasPolicy) !`
  - Inclusive scan: `out[i] = sum(x[0..i+1])`. Preflight validates overflow across the entire sequence under `.checked` before mutating `out` (100% error-atomic even when `out` aliases `x` in-place; partial staggered overlap fails closed with `err_overlap_denied`). Under `.saturating`, saturates step-by-step left-to-right.
- `pub fn prefix_sum_u64_into(mut out []u64, x []u64, overflow kernels.OverflowPolicy, alias_policy memory.AliasPolicy) !`
- `pub fn prefix_sum_f64_into(mut out []f64, x []f64, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) !`
  - Deterministic left-to-right IEEE-754 inclusive prefix sum; final element is bit-identical to `kernels.sum_f64(x, .strict, nan_policy)`.
- `pub fn prefix_sum_compensated_f64_into(mut out []f64, x []f64, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) !`
  - Neumaier-compensated inclusive prefix sum with explicit non-finite precedence (`.propagate` preserves lone `±Inf` without manufacturing `NaN`).
