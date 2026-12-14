# API Design Guidelines — `radoxv/kernels`

Concise design rules and review checklist for public APIs in `radoxv/kernels`
(Design Standard 0.2). Approved behavioural guarantees live in
`.drift/contracts/kernels-*.toml`; this document defines conventions for
evolving the library consistently.

## 1. Core Principles

1. **Native first.** Prefer V and `vlib` primitives (`[]T`, `?T`, `!T`,
   `IError`, `time.Duration`, `math.bits`) and reuse `radoxv/base`
   (`base.errors`) and `radoxv/memory` (`memory.AliasPolicy`, `memory.View`,
   `memory.MutView`) before introducing custom types.
2. **Concrete types before interfaces.** Prefer concrete types and small
   non-boxed function-pointer seams (`numeric.RootFn = fn (f64, voidptr) f64`)
   over universal interfaces or boxed closures (which can leak under `-gc none`).
3. **Mechanism over policy.** Never hide numeric, precision, rounding, overflow,
   NaN, aliasing, or fallback defaults inside library code. Every policy enum
   defines `.unset` as its zero value and fails closed.
4. **Fail-closed zero values.** Struct zero values (`Struct{}`) and `.unset`
   enum values must be detectable and rejected rather than silently treated as
   valid defaults. The only deliberate exception is infallible streaming
   hashers (`bytes.Sha256Hasher{}`), whose zero value is explicitly documented
   as a valid empty FIPS 180-4 hasher (lazily initialized to the standard IV).
5. **Explicit precision and scalar reference.** Every kernel ships an exact
   scalar reference path. Strict IEEE/integer modes are distinct from explicit
   `.approx` modes with documented error bounds and special-value behaviour.
   Never use `_fast` suffixes to imply hidden accuracy loss.
6. **Visible costs and lifetimes.** Document allocations, copies, locking,
   aliasing, and `-gc none` cleanup. Every heap-owning type (`Histogram`,
   `QuantileSketch`, `OlsFit`) exposes an idempotent `destroy()`. Formatted
   string helpers pair heap-returning `format()` with zero-alloc `format_into()`.
7. **Error atomicity.** A failing mutating operation (`*_into`, `add`,
   `observe`, `merge`, `shuffle`) must leave observable state completely
   unchanged.
8. **Minimal acyclic dependencies.** Depend solely on `radoxv/base`,
   `radoxv/memory`, pinned V `vlib` (`.v-version`), and platform C ABI, enforced by
   `python3 tools/check_imports.py`.

## 2. Public Naming Conventions

Use English identifiers: `snake_case` for functions/fields and `PascalCase` for
types. Avoid filler suffixes (`Manager`, `Helper`, `Service`, `Base`, `Impl`).

| Verb / Name | Meaning | Avoid using for |
| --- | --- | --- |
| `new_*` / `seeded` / `from_*` | Construct a local value or container | Probing network or spawning threads |
| `features` / `topology` / `cache_info` | Probe host hardware/OS capabilities | Hard-coding constant hardware guesses |
| `choose_kernel` | Deterministic dispatch selection over candidates | Implicit global mutable state |
| `*_into` | Write output into caller-provided destination | Allocating an implicit output slice |
| `find` / `find_any` / `find_byte` | Search returning `?int` (ordinary absence = `none`) | Returning `-1` sentinel on absence |
| `validate_*` | Check invariants and return `!` without mutating | Silently repairing invalid input |
| `parse` / `format` / `format_into` | Text ↔ exact value conversion | Implicit binary serialization |
| `convert` | Explicit dimensional conversion returning `!` | Implicit cross-dimension coercion |
| `add` / `observe` / `merge` | Online streaming accumulation and monoidal merge | Destroying or resetting input state |
| `estimate` | Statistical/sketch estimate with declared error bound | Exact deterministic lookup |
| `fit_*` | Numerical regression returning model + rank diagnostics | Hiding singular/rank-deficient matrices |
| `destroy` | Release owned heap buffers idempotently under `-gc none` | Partial reset |

## 3. Absence, Errors, and Disjoint Codes

- Use `?T` for ordinary absence (`find`, `find_any`, `find_byte`,
  `find_first_set_u64_slice`) and `!T` for failure conditions.
- Define disjoint local integer error codes (`20000..21099`, one 100-code block
  per module) paired with canonical `base.errors.Code` categories via
  `base.errors.new_literal(...)`. Tests and DRIFT contracts assert on stable
  numeric codes and categories rather than fragile diagnostic prose.

## 4. API Review Checklist

Before adding or changing a public symbol:

- [ ] Native V/`vlib`, `radoxv/base`, and `radoxv/memory` options considered first.
- [ ] Zero values and `.unset` policies fail closed; overflow, NaN/Inf, division by zero, dimension/currency mismatch, and out-of-bounds inputs are rejected cleanly.
- [ ] Mutating operations preserve observable state on error (error atomicity).
- [ ] Numeric accuracy (exact vs ULP vs relative vs statistical rank bound) and special values (`±0`, `±Inf`, `NaN`, subnormals) are documented and tested against an independent oracle.
- [ ] Ownership, aliasing, and `-gc none` cleanup (`destroy()` / `format_into`) are explicit and checked with `make lsan` (0 leaks) and `make lint` (semantic rules in `vlint.toml`).
- [ ] External and internal import DAG stays acyclic (`make check-imports`) with `radoxv/base` and `radoxv/memory` as the sole external runtime dependencies.
- [ ] Unit tests, law tests, module docs (`docs/modules/*.md`), and DRIFT contracts are updated consistently.
