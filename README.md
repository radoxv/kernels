# kernels

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Explicit-policy computational kernels and numeric primitives for **V**:
CPU feature/topology dispatch, portable bit and byte scanning, slice arithmetic
kernels, reproducible simulation PRNG, dimensional units, exact decimal and
money arithmetic, compensated numerical reductions, and online statistics.

- Separate mechanism from policy: floating-point mode (`FpMode`), NaN handling
  (`NanPolicy`), integer overflow (`OverflowPolicy`), rounding (`RoundingMode`),
  and slice aliasing (`memory.AliasPolicy`) are always explicit. Unset or zero
  values fail closed.
- Use default GC or `-gc none` (with ASan/LSan/UBSan 0-leak verification via
  `make lsan`).
  [`radoxv/base`](https://github.com/radoxv/base) and
  [`radoxv/memory`](https://github.com/radoxv/memory) are the only external
  runtime dependencies (Level-3 acyclic DAG).
- Every kernel ships an exact scalar reference path and explicit numerical
  error, overflow, and aliasing contracts.

## Installation

Add `kernels` and its two runtime dependencies to your `v.mod`:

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

## Quick Start

Probe host CPU features once, compute a strict dot product over slices, and
parse exact decimal amounts without binary floating-point rounding drift.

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
	qty := decimal.from_i64(3)
	subtotal := ctx.mul(unit_price, qty)!
	expected := decimal.parse('37.50')!
	assert subtotal.equals_numeric(expected)
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('kernels quick start failed')
		exit(1)
	}
}
```

See the [runnable example](examples/basic/main.v) for CPU feature dispatch,
SWAR byte scanning, CRC32C, dimensional unit conversion, seeded PRNG streams,
and online Welford moments.

## Modules

| Module | Import | Use it for |
| --- | --- | --- |
| [Kernels](docs/modules/kernels.md) | `import kernels` | Shared `FpMode`/`NanPolicy`/`OverflowPolicy`, slice & `memory.View` `sum`, `dot`, `add_into`, `find_byte`, `popcount` |
| [CPU](docs/modules/cpu.md) | `import kernels.cpu` | ISA + OS XCR0/HWCAP feature detection, logical/physical topology, probed cache line size, deterministic kernel dispatch |
| [Bits](docs/modules/bits.md) | `import kernels.bits` | Bulk popcount, portable PEXT/PDEP (`extract`/`deposit`), table-driven Castagnoli `crc32c`, bulk bitwise ops |
| [Bytes](docs/modules/bytes.md) | `import kernels.bytes` | Lane-exact `equal_mask`, SWAR zero-overread `find`/`find_any`, strict RFC 3629 `validate_utf8`, overlap-checked `xor_into` |
| [Arith](docs/modules/arith.md) | `import kernels.arith` | `axpy_into`/`fma_slice_into`, Granlund-Montgomery `FastDivider32`/`FastDivider64`, `reciprocal_into`, `prefix_sum` (V6 `kernels.math` surface; named `arith` to avoid `vlib/math` shadowing) |
| [Random](docs/modules/random.md) | `import kernels.random` | Versioned non-cryptographic simulation PRNG (`pcg32_v1`, `xoshiro256ss_v1`), independent `split()`, unbiased bounded sampling, distributions, Fisher-Yates `shuffle` |
| [Units](docs/modules/units.md) | `import kernels.units` | SI/IEC dimensional `Quantity` conversions, binary vs decimal `Bytes` (`MiB` vs `MB`), checked `time.Duration` math, positive-period `Rate` |
| [Decimal](docs/modules/decimal.md) | `import kernels.decimal` | Exact base-10 scaled `Decimal` (128-bit intermediate math), explicit `RoundingMode` & `DecimalContext`, inline ISO-4217 `Currency` & `Money` |
| [Numeric](docs/modules/numeric.md) | `import kernels.numeric` | Neumaier `Accumulator`, compensated & pairwise reductions, Ogita-Rump-Oishi `Dot2`, scaled `norm_l2`, Welford `variance`/`covariance`, Brent & bisection `root` |
| [Stats](docs/modules/stats.md) | `import kernels.stats` | Online Chan/Welford `Moments` with parallel merge, explicit-edge `Histogram`, deterministic bounded KLL `QuantileSketch`, Householder QR least-squares regression with rank diagnostics |

## Documentation

- [Architecture and import DAG](docs/architecture.md) · [API design](docs/api-design.md)
- [Ownership, lifetime, and `-gc none` safety](docs/ownership-lifetime.md) · [Mathematical laws](docs/laws.md)
- [DRIFT contracts](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md)
- [Release checklist](docs/release.md)

## Verification & Development

Pinned toolchain and dependency versions live in [`.v-version`](.v-version),
[`tools/v-commit`](tools/v-commit), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
(`v_deps`), and [`tools/drift/cli-version`](tools/drift/cli-version)
(10 contracts / 101 cases). Install `radoxv/base` and `radoxv/memory` in
`~/.vmodules` or check them out as siblings named `base` and `memory`.

```sh
make check   # imports, docs and Quick Start, external probe, fmt, vet, tests,
             # ASan/LSan/UBSan, TSan, lint, DRIFT with mutants, bridge provenance
make package # source archive and SHA256SUMS in .build/dist
```

[Organization CI](https://github.com/radoxv/.github) runs documentation checks,
native Linux and Windows tests, and Linux sanitizer and lint checks.
The lint job resolves the latest release compatible with `vlint.toml`.
`make lsan` tests all modules and examples under `-gc none`; `make tsan` tests
concurrent CPU probing and split-stream PRNG workers. The local DRIFT gate is
separate from ordinary CI.

## Community

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- [Sponsor development](https://github.com/sponsors/rad-ox)

Released under the [MIT License](LICENSE).
