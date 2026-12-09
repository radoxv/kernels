# Module `kernels.stats` (P1 — Layer 4)

- **Import:** `import kernels.stats`
- **File:** `stats/stats.v` (`module stats`)
- **Runtime imports:** `kernels`, `kernels.numeric`, `kernels.random`, `base.errors`, `math` (vlib)
- **Canonical owner of:** `Moments`, `OutOfRangePolicy`, `Histogram`, `QuantileConfig`, `QuantileSketch`, `RankPolicy`, `FitOptions`, `LinearFit`, `OlsFit`, `fit_linear`, `fit_ols`.

Provides online streaming moments with exact parallel merge, explicit-edge
histograms, deterministic bounded KLL quantile sketches, and Householder QR
least-squares regression with explicit rank diagnostics. Heap-owning types
(`Histogram`, `QuantileSketch`, `OlsFit`) have explicit single ownership and
idempotent `destroy()` under `-gc none`.

## Error Codes (`20900..20999`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `20901` | `.invalid_input` | `.unset` `kernels.NanPolicy`, `OutOfRangePolicy`, or `RankPolicy` |
| `err_uninitialized` | `20902` | `.invalid_input` | Operation on zero-value or destroyed `Moments`, `Histogram`, `QuantileSketch`, or `OlsFit` |
| `err_nan_or_inf` | `20903` | `.invalid_input` | Non-finite value under `NanPolicy.reject` (or in edges/regression inputs) |
| `err_empty_input` | `20904` | `.invalid_input` | Query (`mean`/`min`/`max`/`estimate`) on empty stream or empty regression input |
| `err_invalid_ddof` | `20905` | `.invalid_input` | `ddof < 0` or `count <= ddof` in `Moments.variance` / `std_dev` |
| `err_policy_mismatch` | `20906` | `.conflict` | `merge` called across instances with incompatible policies or histogram edges |
| `err_invalid_edges` | `20907` | `.invalid_input` | Fewer than 2 histogram edges, non-finite edge, or non-strictly-increasing edges |
| `err_out_of_range` | `20908` | `.invalid_input` | Sample outside `[edges[0], edges[last])` under `OutOfRangePolicy.reject`, or invalid bin index / quantile `q` outside `[0.0, 1.0]` |
| `err_invalid_config` | `20909` | `.invalid_input` | Invalid `QuantileConfig` (`k < 8` or `k > max_quantile_k`) or invalid `FitOptions` (`rank_tol < 0` or non-finite) |
| `err_length_mismatch` | `20910` | `.invalid_input` | Mismatched `x`/`y` lengths or `design.len != rows * cols` in regression |
| `err_rank_deficient` | `20911` | `.invalid_input` | Rank-deficient / singular design matrix under `RankPolicy.require_full_rank` |
| `err_overflow` | `20912` | `.invalid_input` | `u64` observation/bin count overflow in `Moments`, `Histogram`, or `QuantileSketch` |

## Public Types & Operations

### `Moments` (Online Chan/Welford — Value Struct, 0 Heap Allocs)
- Zero value `Moments{}` fails closed with `err_uninitialized`.
- `pub fn new_moments(policy kernels.NanPolicy) !Moments` — rejects `.unset`.
- `pub fn (m Moments) is_valid() bool`, `count() u64`, `policy() kernels.NanPolicy`.
- `pub fn (mut m Moments) add(x f64) !` — error-atomic on `.reject` non-finite or `u64` count overflow (`err_overflow`).
- `pub fn (m Moments) merge(other Moments) !Moments` — pure value-returning parallel Chan/Pébay merge combining `(n_a, mean_a, m2_a, min_a, max_a)` and `(n_b, mean_b, m2_b, min_b, max_b)` cleanly without `n_a * n_b` `u64` overflow (`delta * (f64(n_a)/f64(n_total)) * f64(n_b)`), rejecting mismatched policies (`err_policy_mismatch`) or `n_a > max_u64 - n_b` (`err_overflow`).
- `pub fn (m Moments) mean() !f64`, `min() !f64`, `max() !f64` — fail with `err_empty_input` when `count == 0`.
- `pub fn (m Moments) variance(ddof int) !f64`, `std_dev(ddof int) !f64` — explicit `ddof >= 0`, fail with `err_invalid_ddof` when `count <= u64(ddof)` (checked in integer space before casting).

### `Histogram` (Explicit Edges — Single-Owner Heap Container)
- `pub enum OutOfRangePolicy { unset, count_extremes, reject }` — zero value `.unset` fails closed.
- Non-finite observations (`NaN`, `±Inf`) are unconditionally rejected with `err_nan_or_inf` (cannot be placed in half-open finite bins).
- Bins are half-open `[edges[i], edges[i+1])` for `0 <= i < edges.len - 1`:
  - `x < edges[0]` -> underflow (counted under `.count_extremes`, rejected with `err_out_of_range` under `.reject`).
  - `x >= edges[edges.len - 1]` -> overflow (counted under `.count_extremes`, rejected with `err_out_of_range` under `.reject`).
- `pub fn new_histogram(edges []f64, out_of_range OutOfRangePolicy) !Histogram` — requires `edges.len >= 2`, all finite, strictly increasing (`edges[i] < edges[i+1]`). Clones `edges` and pre-allocates `counts` once.
- `pub fn (h Histogram) is_valid() bool`, `bucket_count() int`, `underflow() u64`, `overflow() u64`, `total() u64`, `bin_count(index int) !u64`.
- `pub fn (mut h Histogram) observe(x f64) !` — O(log B) binary search, **0 heap allocations on success**, error-atomic on non-finite, out-of-range `.reject`, or `u64` count overflow.
- `pub fn (mut h Histogram) merge(other &Histogram) !` — requires matching `out_of_range` policy, bit-identical edges (`err_policy_mismatch`), and preflight-checked `u64` sum bounds (`err_overflow`); adds all bin/underflow/overflow counts atomically.
- `pub fn (mut h Histogram) destroy()` — idempotent cleanup under `-gc none`. Do not copy a constructed `Histogram`.

### `QuantileSketch` (Deterministic Bounded KLL — Single-Owner Heap Container)
- `pub const min_quantile_k = 8`, `pub const max_quantile_k = 4096`.
- `pub struct QuantileConfig { pub: k int, seed u64 }` — explicit `k` (`8 <= k <= 4096`), explicit `seed` (drives internal `kernels.random.Rng` for reproducible halving coin flips). Non-finite observations are unconditionally rejected with `err_nan_or_inf` because `NaN` has no total order.
- `pub fn new_quantile_sketch(cfg QuantileConfig) !QuantileSketch`
- `pub fn (q QuantileSketch) is_valid() bool`, `is_exact() bool`, `count() u64`, `capacity_k() int`.
- `pub fn (q QuantileSketch) nominal_rank_error() f64` — returns `0.0` while `is_exact()` (`count <= u64(k)`), and the nominal KLL probabilistic rank-error scale `1.65 / f64(k)` (`~99%` confidence on independent streams) once compaction has occurred. Explicitly **not** a deterministic worst-case bound on adversarial streams.
- `pub fn (mut q QuantileSketch) observe(x f64) !` — rejects non-finite `x` (`err_nan_or_inf`) or `u64` count overflow (`err_overflow`) before mutating state.
- `pub fn (mut q QuantileSketch) merge(other &QuantileSketch) !` — merges items from `other` into `q` (rejects uninitialized, mismatched `k`, or `u64` count overflow).
- `pub fn (q QuantileSketch) estimate(quantile f64) !f64` — requires `0.0 <= quantile <= 1.0` (finite, else `err_out_of_range`) and `count > 0` (else `err_empty_input`). Returns exact order statistic (nearest-rank `ceil(q * n) - 1` clamped to `[0, n - 1]`) when uncompacted, weighted KLL level order statistic when compacted.
- `pub fn (mut q QuantileSketch) destroy()` — frees every inner level slice before freeing outer `levels` slice, idempotently under `-gc none`. Do not copy a constructed `QuantileSketch`.

### Column-Pivoted Householder QR Least-Squares Regression (`fit_linear`, `fit_ols`)
- `pub enum RankPolicy { unset, require_full_rank, diagnose_rank }` — zero value `.unset` fails closed.
- `pub struct FitOptions { pub: rank_tol f64, rank_policy RankPolicy }` — requires `rank_policy != .unset` and finite `rank_tol >= 0.0`. Non-finite `x`, `y`, or `design` values are unconditionally rejected with `err_nan_or_inf`.
- Uses **Businger-Golub column-pivoted Householder QR** with scaled subcolumn reflectors (preventing overflow on extreme scales such as `1e308`) so leading zero or collinear columns (e.g. `[[0, 1], [0, 0]]`) are pivoted cleanly to reveal exact numerical rank (`r_diag_max > 0.0` and `|R[j, j]| > opts.rank_tol * r_diag_max`).
- Under `RankPolicy.diagnose_rank`, computes the **basic (pivoted) least-squares solution** (deficient pivoted variables set to `0.0`, unpermuted back to original column order — not claiming minimum-norm SVD pseudoinverse).
- `diag_ratio` reports `r_diag_max / r_diag_min` when `is_full_rank && r_diag_min > 0.0`, else `0.0` (a lower bound on the 2-norm condition number, not an exact SVD condition number).
- `r_squared`: scale-invariant `1.0 - (res_norm / sst_norm)^2` when `y` is non-constant (immune to `2^±600` squaring overflow/underflow); for constant `y` (`all y[i] == y[0]`), returns `1.0` if `res_norm <= 1e-12 * |y[0]| * sqrt(rows)` (exact `0.0` when `y[0] == 0.0`), else `0.0` (never `NaN`).
- `pub struct LinearFit { pub: intercept f64, slope f64, rank int, is_full_rank bool, r_diag_min f64, r_diag_max f64, diag_ratio f64, residual_l2 f64, r_squared f64 }`
- `pub fn fit_linear(x []f64, y []f64, opts FitOptions) !LinearFit`
- `pub struct OlsFit` (single-owner heap container owning `coeffs []f64`; `is_valid()`, `coeff_count()`, `coeff_at(i)!`, `destroy()`).
- `pub fn fit_ols(design []f64, rows int, cols int, y []f64, opts FitOptions) !OlsFit` — row-major `rows x cols` design matrix (`design.len == rows * cols`, `y.len == rows`, `cols >= 1`, `rows >= cols`).
