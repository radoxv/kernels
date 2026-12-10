# Changelog

User-visible changes, newest release first.

## [Unreleased]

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
