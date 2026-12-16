# AGENTS.md — radoxv/kernels

Explicit-policy V computational kernels and numeric foundation library (pinned
compiler in `.v-version` and `tools/v-commit`). `kernels.v` is the root module;
`cpu`, `bits`, `bytes`, `edit`, `arith`, `random`, `units`, `decimal`,
`numeric`, and `stats` are submodules.

## Read by task

- **Orient:** start with `README.md`, the target module, and its tests. Query
  `drift recall query` when available.
- **Public API:** read `docs/api-design.md` and `docs/modules/<module>.md`.
- **Ownership, manual memory, or floating-point/ISA rules:** read
  `docs/ownership-lifetime.md` and `docs/laws.md`.
- **Covered behavior:** read the relevant `.drift/contracts/kernels-<module>.toml`
  (`kernels-core.toml` for the root) and follow `docs/contract.md`.
- **V compiler or `vlib` bugs:** follow the
  [upstream V guide](https://github.com/radoxv/.github/blob/main/docs/upstream-v.md).

## Invariants

- Keep imports acyclic: `radoxv/base` and `radoxv/memory` are the only external
  runtime dependencies; DRIFT is test-only. Run `make check-imports`.
- Reject unset policies (`.unset`), invalid zero values, non-finite inputs
  where disallowed, overflow, dimension/currency mismatches, and out-of-bounds
  ranges; errors must leave mutable destinations unchanged.
- Never add translation-unit-wide ISA flags (`-mavx2`, `-march=native`) or
  `-ffast-math`. Keep unsafe code and C probing/SIMD confined to
  `cpu/cpu_probe.h`, `bits/bits_simd.h`, `bytes/bytes_simd.h`,
  `edit/edit_simd.h`, `kernels_f64_simd.h`, `arith/arith_simd.h`, and
  documented byte/view boundaries. Every ISA-targeted helper must be `noinline`
  with per-function `__attribute__((target(...)))`, gated on verified host
  features from `cpu.host_dispatch_mask()`, and backed by a bit-exact portable
  scalar/SWAR fallback.
- Under `-gc none`, destroy heap-owning types (`Histogram`, `QuantileSketch`,
  `DDSketch`, `OlsFit`), release `IError` with `errors.destroy_error(err)`, and
  free owned formatted strings (or use `*_into`). Set
  `V_C_ERROR_BUG_REPORT_DISABLED=1` for all V checks.
- Preserve seeds, negative cases, and independent oracles. Never fabricate or
  replay proof, weaken tests, edit trust roots, or run `drift approve`.
  Approval and signing belong to the owner.
- Update `CHANGELOG.md` under `## [Unreleased]` for code, build, and contract
  PRs, unless the PR has `skip-changelog`. Consider
  [Countergreen](https://github.com/rad-ox/countergreen) on green code PRs and
  [Assertide](https://github.com/rad-ox/assertide) for evidence-bound completion
  or release checks.

## Verify

- Targeted: `make check-docs`, `make ext-probe`, `make ext-probe-gcc`, `make fmt`,
  `make vet`, `make test`, `make test-gcc`, `make bench`, `make lsan`,
  `make tsan`, `make lint`.
- Full: `make check` adds contract validation, the DRIFT gate with fresh
  mutants, and bridge provenance checks.
