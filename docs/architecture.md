# Architecture — `radoxv/kernels`

`radoxv/kernels` is the Level-3 computational kernels and numeric foundation of
the `radoxv` V6 ecosystem. It depends **exclusively** on `radoxv/base`
(`base.errors`) and `radoxv/memory` (`memory`) plus the pinned V `vlib`
(`.v-version`) and platform C ABI, with a strictly acyclic 5-layer internal
import DAG.

## 1. Repository Layout

Root-level V module layout (`v.mod` with `name: 'kernels'` at repo root
alongside `kernels.v` and 10 submodule directories) guarantees identical import
paths (`import kernels`, `import kernels.<submod>`) both inside the repository
and from external `VMODULES` consumers (verified by `make ext-probe`).

```text
kernels.v                       # Layer 2: root module `kernels` (shared policies, slice & memory.View kernels)
kernels_f64_simd.h              # Confined x86-64 GCC/Clang AVX2/FMA f64 SIMD kernels (zero TU-wide ISA flags)
cpu/                            # Layer 0: `kernels.cpu` (ISA + OS XCR0/HWCAP probing, atomic ISA cache, topology, cache info, dispatch)
  cpu.v
  cpu_probe.h                   # Portable C probe header (zero TU-wide ISA flags; OS XSAVE/XCR0 & sysfs/Win32 queries)
random/                         # Layer 0: `kernels.random` (versioned non-crypto PRNG, stream splitting, unbiased sampling)
units/                          # Layer 0: `kernels.units` (SI/IEC dimensional Quantity, Bytes, checked time.Duration, Rate)
decimal/                        # Layer 0: `kernels.decimal` (exact 18-digit scaled Decimal, DecimalContext, Currency, Money)
edit/                           # Layer 1: `kernels.edit` (Ukkonen + small-k Levenshtein, Myers64 + SIMD batch, Block Myers, WFA, Hirschberg)
  distance.v
  small.v                       # Tiny-threshold specialization (k <= 3: O(1) k=1, mbleven k=2, stack WFA k=3)
  myers.v
  blocks.v                      # Multi-word Block Myers (m > 64) with Lipschitz-1 active-band pruning
  wavefront.v                   # Diamond-pruned exact unit-cost Wavefront Alignment (O(k) scratch + SWAR match extension)
  trace.v                       # Iterative linear-space Hirschberg optimal EditOp script reconstruction
  myers_simd.v                  # Runtime-dispatched multi-lane SIMD batch Myers (shared pattern + independent pairs)
  edit_simd.h                   # Confined x86-64 AVX2 (4x u64) and SSE2 (2x u64) batch Myers kernels (zero TU-wide ISA flags)
bits/                           # Layer 1: `kernels.bits` (bulk popcount, PEXT/PDEP fallbacks, CRC32C, sparse CTZ decode, bulk bitwise ops)
  bits.v
  bits_simd.h                   # Confined x86-64 SSE4.2 CRC32C, AVX2/POPCNT popcount, and AVX2/SSE2 bulk bitwise kernels
bytes/                          # Layer 1: `kernels.bytes` (lane equal_mask, SWAR/SIMD find, Two-Way search, SIMD RFC 3629 UTF-8, SHA-256, xor_into)
  bytes.v
  bytes_simd.h                  # Confined x86-64 AVX2/SSE4.2/SSE2 find, pair prefilter, count_byte, is_ascii, Keiser-Lemire UTF-8, equal_bytes, bitwise
  sha256.v                      # Pure-V zero-allocation FIPS 180-4 SHA-256 (single-shot + streaming Sha256Hasher)
  two_way.v                     # Crochemore-Perrin Two-Way substring search with bounded short-needle prefilter
numeric/                        # Layer 3: `kernels.numeric` (Neumaier Accumulator, pairwise/Dot2 reductions, Welford, Brent/bisection)
arith/                          # Layer 4: `kernels.arith` (V6 `kernels.math` surface: FMA/AXPY, FastDivider, reciprocal, prefix scan)
  arith.v
  arith_simd.h                  # Confined x86-64 AVX2+FMA (.strict) and unfused AVX2 (.approx) AXPY/FMA-slice kernels
stats/                          # Layer 4: `kernels.stats` (Chan/Welford Moments, Histogram, KLL QuantileSketch, bounded-bin DDSketch, QR OLS)
  stats.v
  ddsketch.v                    # Bounded-bin relative-error DDSketch with domain-qualified zero/collapse provenance
docs/
  architecture.md               # This document
  api-design.md                 # Design Standard 0.2 conventions and review checklist
  ownership-lifetime.md         # Default GC and -gc none ownership, error atomicity, semantic lint rules
  laws.md                       # Mathematical laws, precision bounds, and independent oracles per module
  contract.md                   # DRIFT 0.3 assurance boundary (11 contracts)
  testing.md                    # Verification gates and numeric claim boundaries
  governance.md                 # Owner-controlled DRIFT governance activation
  evidence.md                   # Evidence capture and reproducibility
  release.md                    # Release and packaging checklist
  modules/                      # Per-module public API & invariant specifications (11 files)
.drift/
  config.toml                   # Area configuration
  profiles/kernels-api@1.toml   # Typed domain profile (bool/int/num/string/array)
  contracts/kernels-*.toml      # 11 behavioural contracts (one per module)
vlint.toml                      # Fail-closed semantic lint policy (gc_none = true, pinned v_version)
examples/                       # Minimal compilable usage examples
tools/                          # Dev-only scripts, pinned tools/v-commit, and tools/drift/ (bridge, tests, runners)
```

## 2. Strictly Acyclic Level-3 DAG (External & Internal)

Production runtime imports flow strictly downward across 5 internal layers and
are enforced by an explicit allow-list and forbidden-prefix list (`collections`,
`data`, `flow`, `storage`, `ai`, `check`, `drift_v`) in
`python3 tools/check_imports.py`:

```text
radoxv/kernels:
  Layer 4:  kernels.arith   ──► kernels.cpu, kernels, kernels.numeric, memory, base.errors, (vlib: math, math.bits)
            kernels.stats   ──► kernels, kernels.numeric, kernels.random, base.errors, (vlib: math)
  Layer 3:  kernels.numeric ──► kernels, base.errors, (vlib: math)
  Layer 2:  kernels (root)  ──► kernels.cpu, kernels.bits, kernels.bytes, memory, base.errors, (vlib: math)
  Layer 1:  kernels.bits    ──► kernels.cpu, memory, base.errors, (vlib: math.bits)
            kernels.bytes   ──► kernels.cpu, memory, base.errors
            kernels.edit    ──► kernels.cpu, base.errors, (vlib: math.bits)
  Layer 0:  kernels.cpu     ──► base.errors, (vlib: runtime)
            kernels.random  ──► base.errors, (vlib: math, math.bits)
            kernels.units   ──► base.errors, (vlib: math, time)
            kernels.decimal ──► base.errors, (vlib: math.bits)

Allowed external runtime dependencies (pinned in .github/workflows/ci.yml):
  radoxv/memory             ──► radoxv/base
  radoxv/base               ──► (vlib only)
```

### Runtime vs Dev Import Separation

| Relation kind | Modules / artifacts | Enters runtime DAG? |
| --- | --- | --- |
| `runtime_import` | Edges shown above (`kernels.*`, `memory`, `base.errors`, audited `vlib`) | Yes |
| `test_import` | `*_test.v` and `*_laws_test.v` files across root and 10 submodules | No (test build only) |
| `tool` | `tools/*.py`, `vlint`, `drift`, `tools/drift/tests/` | No |
| `concept` | Registry logical edges (`units -> validate`, `decimal -> validate`) not requiring runtime `base.validate` | No |

## 3. Key Architectural Decisions

### A. Mapping the V6 `kernels.math` Surface to `kernels.arith` & `vlib/bytes` Note
On the pinned V compiler (`.v-version`), placing a subdirectory named `math/` directly under a module
root causes the compiler to resolve `import math` to `./math/` rather than
`vlib/math` across the entire repository — breaking `kernels.v`,
`kernels.numeric`, `kernels.stats`, `kernels.random`, `base.types`, and the
DRIFT bridge (`drift_v/drift_checks.v`). Naming this submodule `kernels.arith`
(`arith/arith.v`) eliminates `vlib/math` shadowing and reflects that the
surface owns both integer (`FastDivider32`/`FastDivider64`, integer
`prefix_sum`) and floating-point (`axpy_into`, `fma_slice_into`,
`reciprocal_into`, float `prefix_sum`) slice arithmetic kernels.

Similarly, `bytes/` shadows `vlib/bytes` **inside** this repository (mirroring
`base/context`, `base/config`, `memory/arena`, and `memory/pool`). Because no
production or bridge file inside `radoxv/kernels`, `radoxv/base`, or
`radoxv/memory` imports `vlib/bytes`, `kernels.bytes` keeps its canonical
registry name while `tools/check_imports.py` explicitly forbids bare
`import bytes` anywhere inside the repo. External `VMODULES` consumers can
co-import `import bytes as vbytes` and `import kernels.bytes as kbytes` cleanly
(verified by `make ext-probe` executing from an isolated external temp directory).

### B. Portable ISA Probing & Per-Function SIMD Dispatch Without SIGILL Hazards
- `radoxv/kernels` never passes translation-unit-wide ISA flags (`-mavx`, `-mavx2`,
  `-march=native`, `/arch:AVX`) via `#flag` (`ffi-isa-header-hazard`).
- `cpu/cpu_probe.h` (included via `#include "@DIR/cpu_probe.h"`, packaged by
  `tools/package.sh`) verifies **both** hardware capability bits (CPUID on
  native x86-64 excluding ARM64EC, `getauxval(AT_HWCAP)` on Linux arm64,
  `sysctlbyname` on macOS) **and** OS register-save enablement (`OSXSAVE` +
  `XGETBV(0)` XCR0 bits for XMM/YMM/ZMM) before reporting SIMD ISA support.
  On GCC/Clang builds it caches the verified ISA bitmask in a single lock-free
  relaxed-atomic `uint64_t` (assuming homogeneous ISA across cores), keeping
  kernel dispatch overhead to a single atomic load while remaining 100% TSan-clean.
- Hardware SIMD kernels are confined to five per-module headers
  (`bits/bits_simd.h`, `bytes/bytes_simd.h`, `edit/edit_simd.h`,
  `kernels_f64_simd.h`, `arith/arith_simd.h`), enabled strictly under GCC/Clang on native x86-64
  (`!__TINYC__ && !_MSC_VER && !_M_ARM64EC && __x86_64__`) with `noinline`
  per-function `__attribute__((target(...)))` (including explicit compiler
  contraction barriers on unfused AVX2 kernels so two-rounding semantics hold
  even under `-march=native` / `-ffp-contract=fast`, and `_mm256_zeroupper()`
  before return). Every header
  also provides portable stubs so TCC, MSVC, and non-x86-64 builds execute the
  identical scalar/SWAR reference paths with matching guards (`build-comptime-guard-mismatch`).
- `cpu.Topology` separates `logical_cores` from `physical_cores` with an
  explicit `physical_known` flag and `is_uniform` flag (never conflating SMT
  threads with physical cores or assuming uniform hybrid topologies).
- `cpu.CacheInfo` reports `line_size` together with `line_size_probed: bool`
  from OS/sysfs/Win32 queries rather than silently hard-coding 64 bytes.

### C. Strict Separation of Mechanism from Policy & FP Contract Discipline
- No module hides precision, rounding, overflow, NaN, aliasing, or fallback
  defaults. Every policy enum defines `.unset` as its zero value and fails
  closed (`FpMode`, `OverflowPolicy`, `NanPolicy`, `RoundingMode`,
  `Algorithm`, `RootMethod`, `OutOfRangePolicy`, `RankPolicy`, and reused
  `memory.AliasPolicy`).
- `Makefile` and `vlint.toml` enforce `ffi-float-cast-unchecked` (no unchecked
  float-to-int casts), `build-prod-fp-contract-hazard` (no `-prod` without
  `-ffp-contract=off`), `ffi-isa-header-hazard` (no unguarded ISA headers or
  translation-unit-wide ISA flags), and `build-fast-math-fp-conflict` (no
  `-ffast-math` or `-Ofast`).
- Every kernel guarantees an exact scalar reference path; `.approx` variants
  document explicit error bounds and special-value behaviour (`±0`, `±Inf`,
  `NaN`, subnormals).

### D. Native First & Measured `vlib` Gaps
- `kernels.bits` builds directly on `vlib/math.bits` (`ones_count_64`, etc.)
  and adds bulk slice popcount, portable PEXT/PDEP (`extract`/`deposit`),
  compile-time 256-entry table Castagnoli CRC32C, and overlap/length-checked
  bitwise slice ops.
- `kernels.units` reuses `time.Duration` directly with overflow-checked helpers
  rather than defining a competing duration type.
- `kernels.random` explicitly separates deterministic simulation PRNGs
  (`pcg32_v1`, `xoshiro256ss_v1`) from cryptographic randomness, providing
  versioned algorithms, stream splitting, and Lemire rejection sampling (zero
  modulo bias).
- `kernels.decimal` uses exact `i64` mantissa + `u8` scale (`0..18`) with
  128-bit intermediate arithmetic via `math.bits.mul_64`/`add_64`/`sub_64`/`div_64`,
  zero heap allocations, and zero `f64` conversion on monetary paths.
- `kernels.bytes` and `kernels` reuse `memory.AliasPolicy`, `memory.View[T]`,
  and `memory.MutView[T]` from `radoxv/memory` without duplicating view types.

### E. Stable Disjoint Error Code Ranges (`20000..20999`)
Every error across all 11 modules is constructed with
`base.errors.new_literal(local_code, category, 'static literal')` — guaranteeing
stable local codes disjoint from `radoxv/base` (`1000..8999`) and
`radoxv/memory` (`10000..10599`), canonical `errors.category_of(err)`
classification, and 0 heap string leaks under `-gc none`:

| Module | Local code range |
| --- | --- |
| `kernels` (root) | `20000..20099` |
| `kernels.cpu` | `20100..20199` |
| `kernels.bits` | `20200..20299` |
| `kernels.bytes` | `20300..20399` |
| `kernels.arith` | `20400..20499` |
| `kernels.random` | `20500..20599` |
| `kernels.units` | `20600..20699` |
| `kernels.decimal` | `20700..20799` |
| `kernels.numeric` | `20800..20899` |
| `kernels.stats` | `20900..20949` |
| `kernels.edit` | `20950..20999` |

## 4. Module Specifications
- [kernels](modules/kernels.md) · [cpu](modules/cpu.md) · [bits](modules/bits.md) · [bytes](modules/bytes.md) · [edit](modules/edit.md) · [arith](modules/arith.md)
- [random](modules/random.md) · [units](modules/units.md) · [decimal](modules/decimal.md) · [numeric](modules/numeric.md) · [stats](modules/stats.md)
- [Ownership & Lifetime](ownership-lifetime.md) · [Mathematical Laws](laws.md) · [API Design Guidelines](api-design.md)
