# Verification Strategy — `radoxv/kernels`

Verification separates native tests, Linux `-gc none` sanitizer checks,
ThreadSanitizer concurrency checks, static policy linting, documentation and
import audits, external consumer probes, and owner-controlled DRIFT gates.

## Verification Gates

| Command | Scope | Pass criterion |
| --- | --- | --- |
| `make check-imports` (`python3 tools/check_imports.py`) | All production `.v` files across root, 10 submodules, and `examples/` | 0 import cycles, 0 `collections`/`data`/`flow`/`storage`/`ai`/`check`/`drift_v` production imports, strictly allow-listed `base` + `memory` + audited `vlib` |
| `make check-docs` | Version parity, Markdown links, module doc coverage, DRIFT counts, and README Quick Start | Documentation checks pass and Quick Start compiles with `-W -gc none -check` |
| `make ext-probe` | External `VMODULES` consumer importing `kernels`, all 10 submodules, `vlib/math`, and `vlib/bytes` | Compiles with `-W` under both default GC and `-gc none` with zero shadowing |
| `make ext-probe-gcc` | External `VMODULES` consumer compiled with GCC `-O2 -ffp-contract=off` (SIMD active) | Compiles and links all 5 C headers under both default GC and `-gc none` |
| `make fmt` | `kernels.v`, `*_test.v`, 10 submodules, `examples/` | 0 formatting diffs (`v fmt -verify`) |
| `make vet` | `kernels.v`, `*_test.v`, 10 submodules, `examples/` | 0 diagnostics (empty stdout/stderr) |
| `make test` (`python3 tools/test.py`) | Every `*_test.v` + `examples/**/main.v` (GC default) | All unit, boundary, negative, model, and law tests pass; examples exit 0 |
| `make test-gcc` | Every `*_test.v` + `examples/**/main.v` under GCC `-O2 -ffp-contract=off` | All SIMD equivalence, downmasked tier, and law tests pass with hardware SIMD enabled |
| `make bench` | `tools/bench/simd_bench.v` under `-prod -cc gcc -cflags '-ffp-contract=off'` | Verifies scalar-vs-SIMD exact equivalence and reports throughput/speedup |
| `make lsan` | Every module `*_test.v` and `examples/*/main.v` compiled under `-gc none` with GCC ASan/LSan/UBSan | **0 leaks** (`LSAN_OPTIONS=exitcode=23`), 0 ASan/UBSan/UAF/OOB findings |
| `make tsan` | `cpu/cpu_test.v` and `random/random_test.v` under `-gc none` with GCC ThreadSanitizer and `setarch -R` | 0 data races reported |
| `make lint` | Validate `vlint.toml` and run its semantic build, FFI, and memory rules (`gc_none = true`); organization CI uses the latest compatible release | 0 errors and 0 warnings |
| `make drift-check` | `.drift/` config, profile, and 11 module contracts | `drift check .drift` passes with 0 findings |
| `make drift-gate` / `make drift-gate-gcc` | `tools/drift/tests/` bridge suite + contract mutants (TCC and GCC `-O2` SIMD) | All 11 contracts `verified` and mutants `killed` |
| `make bridge-provenance` | `tools/drift/bridges/drift_v/PROVENANCE.sha256` | All vendored bridge SHA-256 digests match |

## Test Categories Required per Module

Every module ships focused unit/boundary/negative tests (`<mod>_test.v`) and
mathematical law / reference-oracle tests (`<mod>_laws_test.v`):

1. **Boundary & negative inputs:** zero values (`Struct{}`), `.unset` policy
   enums, empty and tail-length slices (`0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129`),
   unaligned sub-slices at every offset `0..7`, `NaN`/`+Inf`/`-Inf`/`-0.0`/subnormals,
   `min_i64`/`max_i64`/`max_u64` overflow boundaries, zero divisors, invalid
   UTF-8 classes (overlongs, surrogates, `> U+10FFFF`, truncated tails),
   currency/dimension mismatches, insufficient sample counts for `ddof`,
   rank-deficient OLS design matrices.
2. **Error atomicity:** every mutating operation (`*_into`, `Accumulator.add`,
   `Moments.add`, `Histogram.observe`, `QuantileSketch.observe`, `Rng.*`)
   leaves observable state completely identical on rejected calls.
3. **Independent oracles & pinned seeds:** naive bit-by-bit popcount and CRC,
   linear byte search, widened 128-bit integer arithmetic, two-pass variance,
   sorted exact quantile array, and orthogonal closed-form QR solutions.
   All randomized tests use fixed seeds printed on failure.
4. **Numeric accuracy distinctions:** tests distinguish exact integer/decimal
   equality, bit-exact `.strict` IEEE equality, bounded ULP/relative accuracy
   for `.approx` kernels (`reciprocal_into`), nominal probabilistic KLL rank
   error scale (`nominal_rank_error()`), and chi-squared uniformity bounds for
   PRNG sampling — never imposing a single global `epsilon`.
5. **Memory safety & concurrency under `-gc none`:** every test releases all
   heap containers (`Histogram`, `QuantileSketch`, `OlsFit`), formatted strings,
   and `IError` values so `make lsan` proves 0 leaked bytes, 0 UAF, and 0 OOB
   across both success and error paths; `make tsan` proves 0 races on concurrent
   CPU probing and split PRNG workers.

## Claim Boundaries

- Fixed-seed tests and law suites are fast falsification, not exhaustive formal
  verification.
- `kernels.random` is strictly non-cryptographic simulation randomness; passing
  statistical uniformity tests does not establish cryptographic unpredictability.
- `kernels.cpu` probing reports host ISA/OS capabilities and best-effort OS
  topology/cache info; virtualized/containerized hosts may omit physical-core
  or cache-line metadata (`physical_known == false`, `line_size_probed == false`).
- Ordinary CI is not the protected DRIFT release gate; see `docs/governance.md`
  and `docs/evidence.md`.
