# Changelog

User-visible changes, newest release first.

## [Unreleased]

- Add a fail-closed Linux CI gate requiring 70% line coverage per instrumented library source file.

## 0.5.0

- **Examples and tooling:** Keep all basic-example checks active in V `-prod` builds, configure the full 96-rule vlint 0.5.4 catalog for V 0.5.3 with `-gc none`, and pin DRIFT 0.19.0 and shared CI/release tooling v1.0.11.
- **`kernels.cpu`:** expose distinct `Feature` bits for `f16c`, `avx512dq`, `avx512bw`, `avx512vl`, and `avx512vnni` with XSAVE+OSXSAVE (`XCR0` `0x06`/`0xE6`) and `avx512f`/`avx2` hierarchy gating in `cpu/cpu_probe.h` and `cpu/cpu.v`, plus lock-free cached hot-path helpers `host_feature_bits()` and `host_has(feat)` (zero `cpuid` after cold init).
- **Tooling (`vlint.toml`):** enable `vlint 0.3.6` rules `mem-spawn-stack-addr-leak = "error"` (`vlang/v#35004`) and `mem-uninit-voidptr-hazard = "warn"` (76/76 rules).

## 0.4.2
- Build: Pass `-fno-lto` in `Makefile` `bench` target `-cflags` alongside `-ffp-contract=off` for monolithic V `-prod` builds (`vlang/v#34194`).
- C SIMD & probe headers: Compile all 6 C headers cleanly under strict GCC C11 (`-std=c11 -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wundef -Werror -O2`), enlarge Linux sysfs path buffers and add overflow/`ERANGE`/suffix/record-bound checks with `errno` preservation and lock-free atomic guard in `cpu/cpu_probe.h`, make `edit/edit_simd.h` fallback stubs `static inline`, fail closed on `(NULL, n > 0)` in `bytes/bytes_simd.h` `kernels_bytes_simd_is_ascii_{avx2,sse2}`, and add an explicit checked dimension multiplication helper (`check_design_len`) in `stats.fit_ols`.
- `kernels.edit`: Make `wfa_within_scratch_len` and `wfa_distance_scratch_len` globally monotone (`k_eff + 1` for positive arguments) so reusable scratch buffers sized for any upper-bound lengths `(max_a, max_b)` always suffice for all smaller pairs `(a <= max_a, b <= max_b)`.
- Tests: Expand defensive boundary and SIMD equivalence regression coverage across `kernels_simd_test.v`, `arith/arith_simd_test.v`, `bytes/bytes_simd_test.v`, `cpu/cpu_test.v`, `edit/edit_test.v`, and `stats/stats_test.v`.

## 0.4.1

- `kernels.edit`: Integrated exact tiny-threshold specialization (`k <= 3`: `O(1)` post-affix-trim `k == 1`, `mbleven` dominating models for `k == 2`, and stack-only `[4]int` diamond wavefront for `k == 3` with 8-byte SWAR match extension) directly into `within_u8_into` and `within_u32_into`.
- `kernels.edit`: Added multi-word Block Myers (`block_myers_scratch_len`, `block_myers_distance_u8_into`, `block_myers_within_u8_into`) extending bit-vector Levenshtein beyond 64 symbols with proved Lipschitz-1 active-band pruning over caller-supplied `[]u64` scratch.
- `kernels.edit`: Added exact unit-cost diamond-pruned Wavefront Alignment (`wfa_distance_scratch_len`, `wfa_within_scratch_len`, `wfa_distance_u8_into`, `wfa_within_u8_into`) in `O(k)` scratch with 8-byte SWAR match extension for low-divergence sequences.
- `kernels.edit`: Added iterative linear-space Hirschberg optimal edit script reconstruction (`EditOpKind`, `EditOp`, `EditScriptResult`, `hirschberg_scratch_len`, `hirschberg_output_len`, `hirschberg_script_u8_into`) with deterministic tie-breaking and preflight error atomicity (`err_output_too_small` `20956`).
- `kernels.edit`: Added multi-lane x86-64 AVX2 (4x `u64`) and SSE2 (2x `u64`) batch Myers64 (`MyersPatternU8.distance_batch_into`, `MyersPatternU8.within_batch_into`, `myers_distance_u8_batch_into`, `myers_within_u8_batch_into`, `err_length_mismatch` `20957`) in confined `edit/edit_simd.h` with zero-allocation heterogeneous-length streaming lane refill, portable scalar fallback, downmasked tier equivalence suite (`edit/edit_simd_test.v`), and `gcc-simd` CI coverage.
- `kernels.stats`: Added bounded-bin relative-error `DDSketch` (`NonFinitePolicy`, `DDSketchCollapsePolicy`, `DDSketchConfig`, `DDSketchEstimate`, `ddsketch_min_gamma_zero`, `new_ddsketch`, `add`, `merge`, `quantile`, `quantile_estimate`, `collapsed_bins`, `min`, `max`, `count`, idempotent `destroy`) with domain-qualified normal binary64 accuracy across separate positive/negative logarithmic stores, explicit zero region (`|x| <= gamma_zero`), exact 128-bit rank precision above `2^53`, and explicit collapse-region provenance.
- Benchmarks & version: Added Wave 9.1 edit/stats benchmark rows to `tools/bench/simd_bench.v` (`make bench`), bumped version to `0.4.0` (`v.mod`, `kernels.v`), updated module/architecture/ownership/laws docs, `tools/check_imports.py` (`kernels.edit` Layer 1), and DRIFT contracts (`kernels-edit.toml` +7 cases, `kernels-stats.toml` +4 cases; 11 contracts / 134 cases).

## 0.3.1

- `kernels.edit`: Relocated local stable error codes (`err_invalid_limit`, `err_scratch_too_small`, `err_pattern_too_long`, `err_uninitialized`, `err_overflow`) from `21001..21005` into `20951..20955` so all 11 modules stay strictly within `kernels`'s registered `20000..20999` error-code block without overlapping `collections`.
- Release workflow: Enabled `attach_drift_evidence: true` on `v-library-release.yml@v1.0.5`.

## 0.3.0

- `kernels.bytes`: Added pure-V zero-allocation FIPS 180-4 SHA-256 (`sha256` and streaming `Sha256Hasher` with `new_sha256`, `update`, `finalize`, and `reset`), verified against official NIST FIPS 180-4 vectors and `-gc none` ASan/LSan/UBSan (`vlang/v#33697`).
- `kernels.edit`: Added new Layer-0 submodule providing zero-allocation exact Levenshtein distance over `[]u8` and `[]u32` via overlapping-safe prefix/suffix trimming and Ukkonen's tight banded DP (`distance_*_into`, `within_*_into`, explicit `WithinOutcome`, `distance_scratch_len`, `within_scratch_len`), plus Myers 64-bit bit-vector search (`MyersPatternU8`, `MyersPatternU32`, `compile_myers_*`, `myers_distance_*`, `myers_within_*`) with zero additional external dependencies (`base` and `memory` only).
- `kernels.bytes`: Accelerated multibyte RFC 3629 UTF-8 validation in `first_invalid_utf8_offset` / `validate_utf8` with Keiser–Lemire lookup-table SIMD kernels (AVX2 32-byte and SSE4.2 16-byte paths in `bytes/bytes_simd.h`) preserving bit-exact start-byte error offsets via verified codepoint-boundary scalar handoff.
- `kernels.bytes`: Added Crochemore–Perrin Two-Way exact substring search (`find_subslice`) with a bounded AVX2/SSE2/SWAR two-byte prefilter for short needles (`2..32` bytes) that falls back to pure Two-Way to guarantee worst-case `O(n + m)` time and `O(1)` space.
- `kernels.bits`: Added sparse CTZ + clear-lowest-bit active-index enumeration (`decode_set_bits_into`) with strict partial-word masking (`bit_len % 64`), popcount preflight error atomicity, and error codes `err_invalid_bit_len` (`20204`) and `err_buffer_too_small` (`20205`).
- CI & packaging: Updated `radoxv/base` pin to `v0.2.4` across both `ci` and `gcc-simd` jobs in `.github/workflows/ci.yml`, updated `Makefile` (`MODULE_DIRS`, `ext-probe`, `ext-probe-gcc`), `tools/check_imports.py`, module docs (`docs/modules/edit.md`, `bytes.md`, `bits.md`), and DRIFT contracts (`kernels-edit.toml`, `kernels-bytes.toml`, `kernels-bits.toml`).

## 0.2.1 — 2026-12-11

- Preserve the exact finite value bits in `kernels.units` `Quantity.convert` when source and target have the same dimension, scale, and offset, avoiding roundoff and intermediate overflow while still rejecting invalid or non-finite inputs.
- Enable `vlint` 0.3.2 rules (`ffi-win-proto-conflict`, `mem-vlib-log-leak`) in `vlint.toml` and link `upstream-v.md` and Assertide in `AGENTS.md`.
- Pin `radoxv/base` v0.2.2 in both CI jobs and enable all five new `vlint` 0.3.1 rules.
- Adopt the semantic `vlint` policy and the organization CI lint default; clean up test allocations on early returns without changing library behavior.

## 0.2.0 — 2026-12-10

Hardware SIMD backends for x86-64 GCC/Clang builds with zero translation-unit-wide ISA flags, bit-exact scalar/SWAR refinement, and lock-free atomic ISA dispatch caching.

- **Breaking (0.x additive enum):** Extended `kernels.KernelBackend` with `.sse2`, `.sse42`, `.avx2`, and `.avx2_fma`; `kernels.active_backend(features)` now reflects compiled SIMD availability on native x86-64 GCC/Clang builds (returning `.swar`/`.scalar` when SIMD is not compiled, such as under TCC or MSVC).
- `kernels.cpu`: Added lock-free relaxed-atomic ISA caching in `cpu/cpu_probe.h` for GCC/Clang builds (verified race-free under TSan), excluded `_M_ARM64EC` from x86-64 probes, required `hw_avx` alongside `os_avx_state` before reporting hardware `avx2`/`fma`, and added `cpu.simd_compiled()` and `cpu.host_dispatch_mask()`.
- `kernels`: Added `kernels.simd_compiled()`, pure `kernels.backend_for(features, compiled_simd)` (requiring `avx && avx2` for AVX2 selection), and confined x86-64 `kernels_f64_simd.h` (AVX2 `.approx` `sum_f64`/`sum_view_f64`, FMA `.strict` and AVX2+FMA `.approx` `dot_f64`/`dot_view_f64`, AVX2 `add_into_f64`/`scale_into_f64` and `memory.View` variants, and vectorized `.reject` finiteness preflight).
- `kernels.bits`: Added confined `bits/bits_simd.h` (SSE4.2 `crc32c_update`, AVX2 PSHUFB nibble `popcount_bytes`/`popcount_u64_slice` with 31-vector lane-overflow guards, POPCNT word/byte popcount, and AVX2/SSE2 bulk `bitwise_*_into`).
- `kernels.bytes`: Added confined `bytes/bytes_simd.h` (AVX2/SSE2 zero-overread `find`, `count_byte` with 255-vector `sad_epu8` chunking, `is_ascii`, UTF-8 ASCII prefix skip in `first_invalid_utf8_offset`, `equal_bytes`, and `xor_into`/`and_into`/`or_into`).
- `kernels.arith`: Added confined `arith/arith_simd.h` (`target("avx2,fma")` for `.strict` and `target("avx2")` with explicit compiler contraction barriers for unfused `.approx` `axpy_into` and `fma_slice_into` with vectorized `.reject` preflight).
- Verification & benchmarks: Added downmasked tier equivalence suites (`*_simd_test.v`), `tools/bench/simd_bench.v` (`make bench`), `VFLAGS` passthrough in `tools/test.py`, `make test-gcc`, `make ext-probe-gcc`, `make drift-gate-gcc`, and a `gcc-simd` CI job in `.github/workflows/ci.yml`.

## 0.1.1 — 2026-12-10

- Align `make vet` with CI coverage for tests and examples, use overflow-safe bounds in unrolled reductions, and guard the 64-bit fast divider against quotient overflow.

## 0.1.0 — 2026-12-09

Initial open-source release under the MIT License.

- `kernels`: shared fail-closed policies (`FpMode`, `OverflowPolicy`, `NanPolicy`, `KernelBackend`), slice and `memory.View`/`MutView` reductions (`sum_f64`, `sum_i64`, `dot_f64`, `add_into_f64`, `scale_into_f64`), delegated `find_byte`, and `popcount_words`/`popcount_bytes`.
- `kernels.cpu`: cross-platform ISA + OS state detection (`Features` verifying CPUID/XCR0/HWCAP), `Topology` (distinguishing logical vs physical cores and uniformity), probed `CacheInfo`, and deterministic `choose_kernel` feature dispatch with mandatory scalar fallback.
- `kernels.bits`: bulk popcount over words and bytes, portable bit-order-preserving `extract`/`deposit` (PEXT/PDEP fallbacks), table-driven Castagnoli `crc32c` with incremental API, alias-checked bulk bitwise slice transforms, and `find_first_set_u64_slice`.
- `kernels.bytes`: exact lane-mapped `equal_mask_*`, zero-overread SWAR `find`/`find_any`/`count_byte`/`is_ascii`, strict RFC 3629 `validate_utf8`, and `memory.AliasPolicy`-checked `xor_into`/`and_into`/`or_into`.
- `kernels.arith` (V6 `kernels.math` surface): strict/approx `axpy_into` and `fma_slice_into`, Granlund-Montgomery `FastDivider32`/`FastDivider64`, `reciprocal_into` with explicit error bounds and special-value handling, and checked/strict `prefix_sum_*_into`.
- `kernels.random`: versioned non-cryptographic simulation PRNG (`pcg32_v1`, `xoshiro256ss_v1`), independent `split()` streams, Lemire unbiased `next_u64_bounded`/`range_i64`, exact 53-bit `next_f64_unit`, `uniform_f64`/`normal`/`exponential`/`bernoulli` distributions, Fisher-Yates `shuffle`, and zero-alloc `sample_indices_into`.
- `kernels.units`: SI/IEC dimensional `Quantity` conversions and algebra, distinct decimal (`KB`/`MB`/`GB`/`TB`) vs binary (`KiB`/`MiB`/`GiB`/`TiB`) checked `Bytes`, checked `time.Duration` arithmetic, and positive-period `Rate`.
- `kernels.decimal`: exact 18-digit scaled `Decimal` with 128-bit intermediate arithmetic, explicit `RoundingMode` and `DecimalContext`, zero-alloc `format_into`, and inline ISO-4217 `Currency` + `Money` rejecting currency mismatches.
- `kernels.numeric`: Neumaier compensated `Accumulator`, `sum_compensated`, fixed-tree `sum_pairwise`, Ogita-Rump-Oishi `dot_compensated`, overflow-safe `norm_l2`, single-pass Welford `mean`/`variance`/`std_dev`/`covariance` with explicit `ddof`, and Brent/bisection `root` finding.
- `kernels.stats`: online Chan/Welford `Moments` with parallel merge, explicit-edge `Histogram`, deterministic bounded KLL `QuantileSketch`, and Householder QR least-squares `fit_linear`/`fit_ols` with explicit rank diagnostics.
- Uses `radoxv/base` and `radoxv/memory` as the sole external runtime dependencies. Verification covers V 0.5.3 (default GC and `-gc none`), `vlint` 0.2.1 (`VL001`–`VL046`), and 10 owner-approved DRIFT behaviour contracts (100 cases).
