# kernels

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/kernels/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/kernels/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Computational kernels and numeric primitives for V: CPU feature dispatch, bit
and byte scanning (including SHA-256, SIMD UTF-8, and Two-Way search), exact
edit distance, slice arithmetic, simulation PRNGs, dimensional units, exact
decimal/money math, compensated reductions, and online statistics.

- **Explicit numeric rules:** floating-point mode, NaN policy, overflow policy, rounding, and aliasing are passed by the caller; `.unset` values return errors.
- **Portable scalar fallback:** ISA-dispatched SIMD paths sit behind verified host feature probes (`kernels.cpu`) with bit-exact scalar references.
- **Two dependencies:** builds with default GC or `-gc none` on top of `base` and `memory`; Linux CI runs ASan/LSan/UBSan and TSan.

## Installation

Add `kernels`, `memory`, and `base` to your `v.mod` (exact tested refs live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/base',
	]
}
```

For verified multi-module installation from pinned release tarballs, see the
[organization distribution guide](https://github.com/radoxv/.github/blob/main/README.md#ecosystem-bill-of-materials-bom-and-clean-room-smoke-test)
([`ecosystem/versions.json`](https://github.com/radoxv/.github/blob/main/ecosystem/versions.json)
and [`tools/bootstrap_vmodules.py`](https://github.com/radoxv/.github/blob/main/tools/bootstrap_vmodules.py)).

## Quick Start

Probe host CPU features, compute a strict dot product and compensated sum, and
multiply exact base-10 decimals:

```v
module main

import base.errors
import kernels
import kernels.cpu
import kernels.decimal
import kernels.numeric

fn run() ! {
	features := cpu.features()
	_ = kernels.active_backend(features)

	score := kernels.dot_f64([1.5, 2.0, -3.0], [4.0, -0.5, 2.0], .strict, .reject)!
	assert score == -1.0

	total := numeric.sum_compensated([1e16, 1.0, -1e16], .reject)!
	assert total == 1.0

	ctx := decimal.new_context(2, .half_even)!
	unit_price := decimal.parse('12.50')!
	subtotal := ctx.mul(unit_price, decimal.from_i64(3))!
	assert subtotal.equals_numeric(decimal.parse('37.50')!)
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('kernels quick start failed')
		exit(1)
	}
}
```

See [`examples/basic/main.v`](examples/basic/main.v) for SWAR byte scanning,
CRC32C, dimensional units, seeded PRNG streams, and Welford moments (verified
leak-free under `-gc none` with `make lsan`).

## Modules

`kernels.arith` is named to avoid colliding with `vlib/math`.

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Kernels](docs/modules/kernels.md) | `import kernels` | `FpMode`, `NanPolicy`, `OverflowPolicy`, slice and `memory.View` `sum_*`, `dot_*`, `add_*_into`, `find_byte`, `popcount` |
| [CPU](docs/modules/cpu.md) | `import kernels.cpu` | ISA and OS XCR0/HWCAP detection, logical/physical topology, cache line probing, kernel dispatch |
| [Bits](docs/modules/bits.md) | `import kernels.bits` | Bulk popcount, portable PEXT/PDEP (`extract`/`deposit`), Castagnoli `crc32c`, sparse CTZ `decode_set_bits_into`, bulk bitwise ops |
| [Bytes](docs/modules/bytes.md) | `import kernels.bytes` | Lane-exact `equal_mask_*`/`equal_bytes`, SWAR/SIMD `find`/`find_any`, Two-Way `find_subslice`, SIMD RFC 3629 `validate_utf8`, FIPS 180-4 `sha256`, `xor_into` |
| [Edit](docs/modules/edit.md) | `import kernels.edit` | Zero-alloc Levenshtein (`distance_*_into`, small-`k`/Ukkonen `within_*_into`), Myers64 + AVX2/SSE2 batch SIMD, multi-word Block Myers, exact WFA, linear-space Hirschberg edit script |
| [Arith](docs/modules/arith.md) | `import kernels.arith` | `axpy_into`/`fma_slice_into`, Granlund-Montgomery `FastDivider32`/`FastDivider64`, `reciprocal_into`, `prefix_sum_*_into` |
| [Random](docs/modules/random.md) | `import kernels.random` | Non-cryptographic simulation PRNG (`pcg32_v1`, `xoshiro256ss_v1`), `split()`, unbiased sampling, distributions, `shuffle` |
| [Units](docs/modules/units.md) | `import kernels.units` | SI/IEC `Quantity` conversions, binary/decimal `Bytes` (`MiB`/`MB`), checked `time.Duration` math, `Rate` |
| [Decimal](docs/modules/decimal.md) | `import kernels.decimal` | Base-10 `Decimal` (128-bit intermediate math), `RoundingMode`, `DecimalContext`, ISO-4217 `Currency` & `Money` |
| [Numeric](docs/modules/numeric.md) | `import kernels.numeric` | Neumaier `Accumulator`, compensated/pairwise sums, `Dot2`, scaled `norm_l2`, Welford `variance`, Brent/bisection `root` |
| [Stats](docs/modules/stats.md) | `import kernels.stats` | Online Chan/Welford `Moments`, `Histogram`, bounded KLL `QuantileSketch`, relative-error `DDSketch`, Householder QR least-squares regression |

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md)
- [Ownership & Lifetime (`-gc none`)](docs/ownership-lifetime.md) · [Mathematical Laws](docs/laws.md)
- [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`tools/drift/cli-version`](tools/drift/cli-version),
and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (11 contracts / 134
cases). Install `base` and `memory` in `~/.vmodules` or as
sibling checkouts.

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check   # full local verification gate (includes lsan + tsan)
make package                                  # source archive and SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

`make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`, `make bench`, `make lsan`, `make tsan`, `make lint`, `make drift-check`, `make drift-gate`, and `make bridge-provenance`.

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests, Linux ASan/LSan/UBSan and TSan checks,
`vlint`, and DRIFT schema validation. The mutation-backed DRIFT gate runs
locally and on protected releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
