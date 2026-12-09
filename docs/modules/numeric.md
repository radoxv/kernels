# Module `kernels.numeric` (P1 — Layer 3)

- **Import:** `import kernels.numeric`
- **File:** `numeric/numeric.v` (`module numeric`)
- **Runtime imports:** `kernels`, `base.errors`, `math` (vlib)
- **Canonical owner of:** `Accumulator`, `sum_compensated`, `sum_pairwise`, `dot_compensated`, `norm_l2`, `mean`, `variance`, `std_dev`, `covariance`, `RootMethod`, `RootFn`, `Bracket`, `RootOptions`, `RootResult`, `root`.

Provides numerically stable compensated reductions, overflow/underflow-safe
Euclidean norm, single-pass Welford moments with explicit degrees of freedom
(`ddof`), and bracketed scalar root finding (bisection and Brent's method).
All types are pure value structs and all operations perform **0 heap
allocations**.

## Error Codes (`20800..20899`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `20801` | `.invalid_input` | `.unset` `kernels.NanPolicy` or `RootMethod` |
| `err_nan_or_inf` | `20802` | `.invalid_input` | Non-finite input or evaluation encountered under `NanPolicy.reject` (or in `root`) |
| `err_empty_input` | `20803` | `.invalid_input` | Empty slice where at least one sample is required (`mean`) |
| `err_length_mismatch` | `20804` | `.invalid_input` | Slice lengths differ (`dot_compensated`, `covariance`) |
| `err_invalid_ddof` | `20805` | `.invalid_input` | `ddof < 0` or `values.len <= ddof` in `variance` / `std_dev` / `covariance` |
| `err_uninitialized` | `20806` | `.invalid_input` | Operation on zero-value `Accumulator{}` |
| `err_policy_mismatch` | `20807` | `.conflict` | `Accumulator.merge` called with mismatched `NanPolicy` |
| `err_invalid_bracket` | `20808` | `.invalid_input` | `low >= high`, non-finite endpoints, nil `RootFn`, or `f(low) * f(high) > 0` |
| `err_invalid_options` | `20809` | `.invalid_input` | Non-positive / non-finite tolerances or `max_iters <= 0` in `RootOptions` |
| `err_max_iters` | `20810` | `.limit_exceeded` | `root` did not reach tolerance within `max_iters` |
| `err_overflow` | `20811` | `.invalid_input` | `u64` observation count overflow in `Accumulator.add` or `Accumulator.merge` |

## Public Types & Operations

### `Accumulator` (Neumaier Compensated Summation, 0 heap allocs)
- Private fields: `sum_val f64`, `comp f64`, `n u64`, `pol kernels.NanPolicy`, `initialized bool`.
- Zero value `Accumulator{}` fails closed with `err_uninitialized`.
- `pub fn new_accumulator(policy kernels.NanPolicy) !Accumulator` — rejects `.unset`.
- `pub fn (a Accumulator) is_valid() bool`, `count() u64`, `policy() kernels.NanPolicy`, `sum() !f64` (returns `sum_val + comp`).
- `pub fn (mut a Accumulator) add(value f64) !` — rejects `a.n == max_u64` (`err_overflow`) and (under `.reject`) non-finite `value` or non-finite updated sum before mutating `a` (error-atomic). Under `.propagate`, non-finite precedence ensures a lone `+Inf` yields `+Inf` (never manufacturing `NaN` from `+Inf - +Inf` in Neumaier's compensation term), while `+Inf` combined with `-Inf` or any `NaN` yields `NaN`.
- `pub fn (a Accumulator) merge(other Accumulator) !Accumulator` — pure value-returning merge; rejects uninitialized receivers, mismatched `policy` (`err_policy_mismatch`), or `a.n > max_u64 - other.n` (`err_overflow`).

### Stable Slice Reductions
- `pub fn sum_compensated(values []f64, policy kernels.NanPolicy) !f64` — Neumaier compensated sum over `values` (`[] -> 0.0`) with explicit `.propagate` non-finite precedence.
- `pub fn sum_pairwise(values []f64, policy kernels.NanPolicy) !f64` — deterministic binary midpoint pairwise reduction tree (`mid = len / 2`, base case `len <= 16` sequential left-to-right sum; 0 heap allocs, explicitly uniquely defined for all lengths including 17 and 33).
- `pub fn dot_compensated(a []f64, b []f64, policy kernels.NanPolicy) !f64` — Ogita-Rump-Oishi `Dot2` compensated dot product using `math.fma(a[i], b[i], -p)` for exact `TwoProd` error terms and `TwoSum` accumulation (preserving `.propagate` non-finite precedence).
- `pub fn norm_l2(values []f64, policy kernels.NanPolicy) !f64` — single-pass scaled sum-of-squares (`scale * sqrt(ssq)`) preventing intermediate overflow (`1e200`) and underflow (`1e-200`). Under `.propagate`, applies explicit NaN-first precedence (`NaN` dominates; else any `±Inf` yields `+Inf`).

### Single-Pass Welford Moments (Explicit `ddof` — No Hidden Default!)
- `pub fn mean(values []f64, policy kernels.NanPolicy) !f64` — rejects empty slice (`err_empty_input`).
- `pub fn variance(values []f64, ddof int, policy kernels.NanPolicy) !f64` — rejects `ddof < 0` or `values.len <= ddof` (`err_invalid_ddof`); clamps negative floating-point noise (`-0.0`) to `0.0`.
- `pub fn std_dev(values []f64, ddof int, policy kernels.NanPolicy) !f64` — `math.sqrt(variance(values, ddof, policy)!)`.
- `pub fn covariance(x []f64, y []f64, ddof int, policy kernels.NanPolicy) !f64` — requires `x.len == y.len` (`err_length_mismatch`) and `x.len > ddof && ddof >= 0` (`err_invalid_ddof`); single-pass online Welford co-moment formula.

### Scalar Root Finding (`root`)
- `pub type RootFn = fn (f64, voidptr) f64` — non-boxed function pointer + caller context (0 closure heap allocations under `-gc none`).
- `pub enum RootMethod { unset, bisection, brent }` — zero value `.unset` fails closed.
- `pub struct Bracket { pub: low f64, high f64 }`
- `pub struct RootOptions { pub: method RootMethod, abs_tol f64, rel_tol f64, max_iters int }`
  - `pub fn (o RootOptions) validate() !` — requires `method != .unset`, finite `abs_tol > 0`, finite `rel_tol >= 0`, and `max_iters > 0`.
- `pub struct RootResult { pub: root f64, f_val f64, iterations int, bracket_width f64, converged bool }`
- `pub fn root(f RootFn, ctx voidptr, bracket Bracket, opts RootOptions) !RootResult`
  - Rejects nil `f`, invalid `opts`, non-finite `bracket.low`/`bracket.high`, `bracket.low >= bracket.high`, non-finite `f(low)`/`f(high)`.
  - Checks exact endpoint roots (`f(low) == 0.0` or `f(high) == 0.0`) first (returning in 0 iterations), then compares signs directly (`(f_low > 0.0 && f_high > 0.0) || (f_low < 0.0 && f_high < 0.0)`) — never multiplying `f_low * f_high` (avoiding underflow false-acceptance at `1e-200`).
  - Uses overflow-safe midpoint calculation (`0.5 * a + 0.5 * b` when `b - a` overflows).
  - Rejects non-finite interior `f(x)` evaluations with `err_nan_or_inf`.
  - Converges when `|f(m)| <= opts.abs_tol`, OR full bracket width `|b - a| <= opts.abs_tol + opts.rel_tol * |m|`, OR no representable `f64` lies strictly between `a` and `b` (`mid == a || mid == b`); fails with `err_max_iters` if `opts.max_iters` is exhausted. Note: `abs_tol` bounds both residual `|f(m)|` and bracket width; for objectives with very small output scale (e.g. `|f(x)| << 1`), choose `abs_tol` smaller than the objective scale so residual convergence does not trigger prematurely.
