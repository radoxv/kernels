# Module `kernels.random` (P1 — Layer 0)

- **Import:** `import kernels.random`
- **File:** `random/random.v` (`module random`)
- **Runtime imports:** `base.errors`, `math`, `math.bits` (vlib)
- **Canonical owner of:** `Algorithm`, `Seed`, `Rng`, `seeded`, `split`, `next_u64`, `next_u32`, `next_u64_bounded`, `range_i64`, `next_f64_unit`, `next_bool`, `uniform_f64`, `normal`, `exponential`, `bernoulli`, `shuffle`, `sample_indices_into`.

Provides deterministic, versioned, reproducible pseudo-random number generators
and independent worker streams for simulation, testing, and sampling.
**Explicitly non-cryptographic:** must never be used for cryptographic keys,
nonces, session tokens, or security-sensitive randomness (use `crypto.rand`).
All operations perform **0 heap allocations** and use **0 global mutable
state**.

## Error Codes (`20500..20599`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_algorithm` | `20501` | `.invalid_input` | `.unset` `Algorithm` passed to `seeded` |
| `err_uninitialized` | `20502` | `.invalid_input` | Method called on zero-value `Rng{}` |
| `err_invalid_bound` | `20503` | `.invalid_input` | `bound == 0` in `next_u64_bounded`, or `low >= high` in `range_i64` / `uniform_f64` |
| `err_invalid_param` | `20504` | `.invalid_input` | Invalid distribution parameter (`sigma <= 0`, `rate <= 0`, `p < 0` or `p > 1`, or `NaN`/`Inf`) |
| `err_invalid_sample_size` | `20505` | `.invalid_input` | `population < 0` or `out.len > population` in `sample_indices_into` |

## Public Types

### `Algorithm`
```v
pub enum Algorithm {
	unset
	pcg32_v1
	xoshiro256ss_v1
}
```
- Zero value `.unset` fails closed with `err_invalid_algorithm`.
- Algorithm identifiers are explicitly versioned (`_v1`) so exact bit-for-bit
  output streams remain reproducible across releases.

### `Seed` (value struct, 0 heap allocs)
```v
pub struct Seed {
pub:
	lo u64
	hi u64
}
```
- `pub fn seed_from_u64(value u64) Seed` — convenience constructor setting `lo: value, hi: 0`.

### `Rng` (value struct, 0 heap allocs, fail-closed zero value)
- Private state holding `algo Algorithm`, internal engine state (`pcg_state`, `pcg_inc` for `pcg32_v1`; `s [4]u64` for `xoshiro256ss_v1`), `split_counter u64`, cached Box-Muller spare (`has_spare bool`, `spare f64`), and `initialized bool`.
- Zero value `Rng{}` has `is_valid() == false`; every generation/sampling method fails closed with `err_uninitialized`.
- **Single-thread confinement:** pass `&mut Rng` exclusively per worker; derive independent worker streams via `parent.split()!` (verified race-free under `make tsan`).

## Public Operations

### Construction & Stream Splitting (Bit-Exact Versioned Specification)
- `pub fn seeded(seed Seed, algo Algorithm) !Rng`
  - Rejects `algo == .unset` with `err_invalid_algorithm`.
  - **`pcg32_v1`** (canonical PCG32-XSH-RR): `inc = (seed.hi << 1) | 1` (63-bit stream selector; MSB of `seed.hi` is shifted out per standard PCG32), `state = 0`, advance once, `state += seed.lo`, advance once. Output per step: `rotr32(u32(((old >> 18) ^ old) >> 27), u32(old >> 59))`. Known vector for `Seed{ lo: 42, hi: 54 }`: first four `u32` draws are `0xa15c02b7`, `0x7b47f409`, `0xba1d3330`, `0x83d2f293`.
  - **`xoshiro256ss_v1`**: initializes 4-word state via SplitMix64 (`sm = seed.lo; s[0] = splitmix64(mut sm); sm ^= seed.hi; s[1] = splitmix64(mut sm); s[2] = splitmix64(mut sm); s[3] = splitmix64(mut sm); if (s[0]|s[1]|s[2]|s[3]) == 0 { s[0] = 1 }`). Known vector for `Seed{ lo: 42, hi: 7 }`: first two `u64` draws are `0x550fdc7b78596512`, `0x6bdb06f064437691`.
- `pub fn (r Rng) is_valid() bool`
- `pub fn (r Rng) algorithm() Algorithm`
- `pub fn (mut r Rng) split() !Rng`
  - Increments `r.split_counter++`, draws `a := r.next_u64()!`, `b := r.next_u64()!`, constructs child `Seed{ lo: splitmix64_once(a ^ r.split_counter), hi: splitmix64_once(b ^ (r.split_counter * 0x9e3779b97f4a7c15)) }` with the same `Algorithm` and clean `has_spare = false`.

### Core Generators (Zero Modulo Bias)
- `pub fn (mut r Rng) next_u32() !u32`
  - For `pcg32_v1`: one PCG32 step.
  - For `xoshiro256ss_v1`: top 32 bits `u32(next_u64()! >> 32)`.
- `pub fn (mut r Rng) next_u64() !u64`
  - For `pcg32_v1`: draws `hi := next_u32()!` first, then `lo := next_u32()!`, returning `(u64(hi) << 32) | u64(lo)`.
  - For `xoshiro256ss_v1`: canonical `rotl64(s[1] * 5, 7) * 9`.
- `pub fn (mut r Rng) next_u64_bounded(bound u64) !u64`
  - Rejects `bound == 0` with `err_invalid_bound` **before** advancing `r`.
  - For `bound == 1`, returns `0` immediately (0 draws consumed).
  - For `bound > 1`, uses Lemire's nearly divisionless rejection method (via `math.bits.mul_64`) for exact uniform sampling on `[0, bound)` with **0 modulo bias**.
- `pub fn (mut r Rng) range_i64(low i64, high i64) !i64`
  - Half-open `[low, high)`. Rejects `low >= high` with `err_invalid_bound` before advancing `r`. Computes `span := u64(high) - u64(low)` without signed overflow (including `[min_i64, max_i64)` where `span == max_u64`).
- `pub fn (mut r Rng) next_f64_unit() !f64`
  - Returns exact 53-bit dyadic uniform `f64` in `[0.0, 1.0)`: `f64(next_u64()! >> 11) * (1.0 / 9007199254740992.0)`.
- `pub fn (mut r Rng) next_bool() !bool` — tests top bit `(next_u64()! >> 63) == 1`.

### Distributions & Bounded Samplers (Error-Atomic Parameter Checks)
- `pub fn (mut r Rng) uniform_f64(low f64, high f64) !f64`
  - Rejects non-finite `low`/`high`, `low >= high`, or non-finite span with `err_invalid_bound` before advancing `r`. Result is guaranteed finite and in `[low, high)` (clamped below `high` if rounding hits `high`, or exact `low` when `low` and `high` are adjacent `f64`s).
- `pub fn (mut r Rng) normal(mu f64, sigma f64) !f64`
  - Rejects non-finite `mu`, non-finite `sigma`, or `sigma <= 0.0` with `err_invalid_param` before advancing `r` or consuming any cached spare.
  - Uses Marsaglia polar Box-Muller with cached spare (child created by `split()` always starts with `has_spare = false`).
- `pub fn (mut r Rng) exponential(rate f64) !f64`
  - Rejects non-finite `rate` or `rate <= 0.0` with `err_invalid_param` before advancing `r`. Computes `-math.log(1.0 - u) / rate` where `u in [0, 1)` so `1.0 - u in (0, 1]` (never `log(0)`).
- `pub fn (mut r Rng) bernoulli(p f64) !bool`
  - Rejects `NaN` or `p < 0.0 || p > 1.0` with `err_invalid_param` before advancing `r`.
- `pub fn (mut r Rng) shuffle[T](mut items []T) !`
  - Unbiased in-place Fisher-Yates shuffle using `next_u64_bounded`. Fails closed on uninitialized `Rng` without mutating `items`.
- `pub fn (mut r Rng) sample_indices_into(population int, mut out []int) !`
  - Writes `out.len` strictly distinct indices from `[0, population)` into `out` without replacement using Floyd's unbiased subset algorithm (O(`out.len`²) membership scan, **0 heap allocations**) followed by in-place Fisher-Yates `shuffle(mut out)` so the resulting **ordered** sequence is uniformly distributed over all `P(population, out.len)` ordered samples. Fails closed with `err_invalid_sample_size` when `population < 0 || out.len > population` without modifying `out` or advancing `r`.
