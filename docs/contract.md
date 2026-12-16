# Behaviour Contracts and DRIFT Assurance

DRIFT schema `0.3` is the sole authoritative source for approved behavioural
contracts (pinned CLI version in `tools/drift/cli-version` and source revision
in `tools/drift/revision`). `README.md` and `docs/modules/*.md` explain the
API; they never override approved contracts.

## Contract Plan (11 Modules)

All 11 contracts use the typed `kernels-api@1` profile
(`.drift/profiles/kernels-api@1.toml`), where:
- `when.operation`, `when.text_arg`, `when.text_secondary`, `when.int_input`,
  `when.int_arg`, `when.int_limit`, `when.float_input`, `when.float_arg`,
  `when.float_tol`, `when.samples`, `when.samples_b`, `when.flag` describe the
  deterministic scenario and inputs;
- `then.ok`, `then.int_output`, `then.int_secondary`, `then.int_tertiary`,
  `then.float_output`, `then.float_secondary`, `then.bool_output`,
  `then.bool_secondary`, `then.text_output`, `then.items` record the concrete
  expected projection;
- `then.error_code` records the stable local decimal error code as text (`""`
  on success) and `then.category` records the canonical `base.errors.Code`
  category name — never fragile diagnostic prose.

| Contract file | Module | Code binding | Core verified properties |
| --- | --- | --- | --- |
| `.drift/contracts/kernels-core.toml` | `kernels` | `kernels.v`, `kernels_f64_simd.h`, `kernels_test.v`, `kernels_laws_test.v`, `kernels_simd_test.v` | Strict dot product, NaN rejection vs propagation, `sum_i64` checked/saturating/wrapping policies, `.forbid_overlap` error atomicity on `add_into_f64`, `.unset` policy rejection, deterministic `backend_for`, delegated `find_byte`/`popcount_words` |
| `.drift/contracts/kernels-cpu.toml` | `kernels.cpu` | `cpu/**` | Host probe invariants (`logical_cores >= 1`, `avx2 => os_avx_state`), `choose_kernel` priority & feature-subset selection, OSXSAVE-absent rejection of AVX2 candidate, mandatory scalar fallback, `.unset` policy & missing-fallback rejection |
| `.drift/contracts/kernels-bits.toml` | `kernels.bits` | `bits/**` | Popcount over words & bytes (including zero), `extract_u64`/`deposit_u64` bit order & extra-bit ignoring, Castagnoli `crc32c("123456789") == 0xE3069283` + streaming split equivalence, sparse CTZ `decode_set_bits_into` partial-word masking & buffer atomicity, bulk `bitwise_xor_into` length mismatch atomicity |
| `.drift/contracts/kernels-bytes.toml` | `kernels.bytes` | `bytes/**` | Exact lane mapping in `equal_mask_*` & length-cap rejection in `equal_mask_slice`, SWAR/SIMD `find`/`find_any`, Two-Way `find_subslice` periodic/NUL/prefilter fallback, strict RFC 3629 SIMD/scalar `validate_utf8` with exact start-byte offsets, FIPS 180-4 `sha256` single-shot & streaming, `xor_into` `.forbid_overlap` atomicity & `.allow_overlap` |
| `.drift/contracts/kernels-edit.toml` | `kernels.edit` | `edit/**` | Affix-trimmed Levenshtein (`'aba'` vs `'a'`), small-`k` (`k <= 3`) and Ukkonen banded `WithinOutcome`, `[]u8` and `[]u32` exactness, Myers64 bit-63 & `> 64` rejection, compiled reuse, multi-word Block Myers word boundaries & active band, exact WFA, linear-space Hirschberg replay & deterministic tie-breaking, multi-lane SIMD batch parity, and atomic scratch/output/length errors |
| `.drift/contracts/kernels-arith.toml` | `kernels.arith` | `arith/**` | Strict FMA `axpy_into` & length-mismatch atomicity, `FastDivider32`/`FastDivider64` exactness & zero-divisor rejection, `reciprocal_into` approx bound & special values (`±0`, `NaN`), `prefix_sum_i64_into` exact scan & checked overflow atomicity |
| `.drift/contracts/kernels-random.toml` | `kernels.random` | `random/**` | Seeded determinism for `pcg32_v1` & `xoshiro256ss_v1`, `.unset` & uninitialized fail-closed, `split()` stream divergence, bounded range & invalid-bound rejection (state unchanged), `normal`/`bernoulli` parameter validation, Fisher-Yates `shuffle` & `sample_indices_into` bounds |
| `.drift/contracts/kernels-units.toml` | `kernels.units` | `units/**` | Linear SI & affine K/C/F conversions, incompatible dimension rejection, dimensional `mul`/`div`, IEC `mib(1)` vs SI `mb(1)` distinction & `Bytes` overflow rejection, checked `time.Duration` overflow, `Rate` positive-period enforcement |
| `.drift/contracts/kernels-decimal.toml` | `kernels.decimal` | `decimal/**` | Strict `parse` & malformed input rejection, `round` `.half_even` tie-to-even vs `.half_up`, `DecimalContext.divide` zero-divisor & `.exact` inexact rejection, checked overflow, `Money` same-currency addition, cross-currency rejection & `split_equal_into` conservation |
| `.drift/contracts/kernels-numeric.toml` | `kernels.numeric` | `numeric/**` | Neumaier `sum_compensated` catastrophic-cancellation preservation (`[1e16, 1.0, -1e16] == 1.0`), `Accumulator.merge`, `dot_compensated`, overflow-safe `norm_l2`, Welford `variance` explicit `ddof` & insufficient-sample rejection, Brent `root` convergence & invalid-bracket rejection |
| `.drift/contracts/kernels-stats.toml` | `kernels.stats` | `stats/**` | Chan/Welford `Moments` parallel `merge` equivalence, `Histogram` half-open edge placement & `.reject` vs `.count_extremes` out-of-range, `QuantileSketch` deterministic quantile estimation & invalid-`q` rejection, bounded-bin `DDSketch` domain-qualified zero/relative-error/collapse/merge & non-finite policies, `fit_linear` exact recovery & `fit_ols` rank-deficiency rejection/diagnostics |

## Governance Rules

- All 11 contracts in `.drift/contracts/kernels-*.toml` and `.drift/config.toml`
  require owner approval and verification via `make drift-check` and `make drift-gate`
  (all 11 contracts must be green, current, and verified before release).
- **Owner-only approval:** agents never execute `drift approve` on behalf of
  the owner, never fabricate `tools/drift/cli.sha256`, and never emit fake
  event shards or receipts.
- **No production dependency on DRIFT:** `tools/check_imports.py` fails if any
  production source imports `drift_v`.
- `verified` covers only declared predicates under the pinned bridge protocol;
  `killed` measures contract-mutant sensitivity, not implementation mutation
  score. See `docs/governance.md` and `docs/evidence.md`.
