// Module random provides deterministic, versioned, reproducible simulation PRNGs
// (pcg32_v1, xoshiro256ss_v1), independent stream splitting, unbiased bounded sampling
// (Lemire rejection), continuous/discrete distributions, and Fisher-Yates shuffling.
// Explicitly non-cryptographic; never use for keys, nonces, or security tokens.
module random

import base.errors
import math
import math.bits as mbits

// Local stable error codes for module kernels.random (20500..20599).
pub const err_invalid_algorithm = 20501
pub const err_uninitialized = 20502
pub const err_invalid_bound = 20503
pub const err_invalid_param = 20504
pub const err_invalid_sample_size = 20505

// Algorithm selects a versioned deterministic PRNG engine. Zero value .unset fails closed.
pub enum Algorithm {
	unset
	pcg32_v1
	xoshiro256ss_v1
}

// Seed holds an explicit 128-bit deterministic seed pair (0 heap allocations).
pub struct Seed {
pub:
	lo u64
	hi u64
}

// seed_from_u64 constructs a Seed with lo = value and hi = 0.
pub fn seed_from_u64(value u64) Seed {
	return Seed{
		lo: value
		hi: 0
	}
}

// Rng is a deterministic, value-typed simulation PRNG (0 heap allocations).
// Zero value Rng{} is uninitialized (is_valid() == false) and fails closed.
// Not internally synchronized; call split() to derive independent per-worker streams.
pub struct Rng {
	algo Algorithm
mut:
	pcg_state     u64
	pcg_inc       u64
	s             [4]u64
	split_counter u64
	has_spare     bool
	spare         f64
	initialized   bool
}

fn splitmix64_mix(x u64) u64 {
	mut z := x
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn (mut r Rng) pcg32_step() u32 {
	old := r.pcg_state
	r.pcg_state = old * u64(6364136223846793005) + r.pcg_inc
	xorshifted := u32(((old >> 18) ^ old) >> 27)
	rot := u32(old >> 59)
	return (xorshifted >> rot) | (xorshifted << ((u32(32) - rot) & u32(31)))
}

fn (mut r Rng) xoshiro256ss_step() u64 {
	res := mbits.rotate_left_64(r.s[1] * u64(5), 7) * u64(9)
	t := r.s[1] << 17
	r.s[2] ^= r.s[0]
	r.s[3] ^= r.s[1]
	r.s[1] ^= r.s[2]
	r.s[0] ^= r.s[3]
	r.s[2] ^= t
	r.s[3] = mbits.rotate_left_64(r.s[3], 45)
	return res
}

// seeded constructs an initialized Rng from an explicit Seed and versioned Algorithm.
pub fn seeded(seed Seed, algo Algorithm) !Rng {
	if algo == .unset {
		return errors.new_literal(err_invalid_algorithm, .invalid_input, 'unset random algorithm')
	}
	if algo == .pcg32_v1 {
		inc := (seed.hi << 1) | u64(1)
		mut rng := Rng{
			algo:        .pcg32_v1
			pcg_state:   0
			pcg_inc:     inc
			initialized: true
		}
		_ = rng.pcg32_step()
		rng.pcg_state += seed.lo
		_ = rng.pcg32_step()
		return rng
	}
	mut sm := seed.lo
	sm += u64(0x9e3779b97f4a7c15)
	s0 := splitmix64_mix(sm)
	sm ^= seed.hi
	sm += u64(0x9e3779b97f4a7c15)
	s1 := splitmix64_mix(sm)
	sm += u64(0x9e3779b97f4a7c15)
	s2 := splitmix64_mix(sm)
	sm += u64(0x9e3779b97f4a7c15)
	s3 := splitmix64_mix(sm)
	mut s := [s0, s1, s2, s3]!
	if (s[0] | s[1] | s[2] | s[3]) == 0 {
		s[0] = 1
	}
	return Rng{
		algo:        .xoshiro256ss_v1
		s:           s
		initialized: true
	}
}

// is_valid reports whether r was constructed via seeded() or split().
pub fn (r Rng) is_valid() bool {
	return r.initialized && r.algo != .unset
}

// algorithm returns the Algorithm configured for r.
pub fn (r Rng) algorithm() Algorithm {
	return r.algo
}

// split derives a deterministic independent child Rng stream with the same Algorithm.
pub fn (mut r Rng) split() !Rng {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	r.split_counter++
	a := r.next_u64()!
	b := r.next_u64()!
	c_lo := splitmix64_mix((a ^ r.split_counter) + u64(0x9e3779b97f4a7c15))
	c_hi := splitmix64_mix((b ^ (r.split_counter * u64(0x9e3779b97f4a7c15))) + u64(0x9e3779b97f4a7c15))
	return seeded(Seed{ lo: c_lo, hi: c_hi }, r.algo)!
}

// next_u32 generates the next uniform 32-bit unsigned integer.
pub fn (mut r Rng) next_u32() !u32 {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if r.algo == .pcg32_v1 {
		return r.pcg32_step()
	}
	return u32(r.xoshiro256ss_step() >> 32)
}

// next_u64 generates the next uniform 64-bit unsigned integer.
pub fn (mut r Rng) next_u64() !u64 {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if r.algo == .pcg32_v1 {
		hi := r.pcg32_step()
		lo := r.pcg32_step()
		return (u64(hi) << 32) | u64(lo)
	}
	return r.xoshiro256ss_step()
}

// next_u64_bounded generates an unbiased uniform u64 in [0, bound) via Lemire rejection sampling.
// Rejects bound == 0 before advancing r.
pub fn (mut r Rng) next_u64_bounded(bound u64) !u64 {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if bound == 0 {
		return errors.new_literal(err_invalid_bound, .invalid_input, 'bound must be > 0')
	}
	if bound == 1 {
		return u64(0)
	}
	mut x := r.next_u64()!
	mut hi, mut lo := mbits.mul_64(x, bound)
	if lo < bound {
		threshold := (u64(0) - bound) % bound
		for lo < threshold {
			x = r.next_u64()!
			hi, lo = mbits.mul_64(x, bound)
		}
	}
	return hi
}

// range_i64 generates an unbiased uniform i64 in half-open [low, high).
// Rejects low >= high before advancing r.
pub fn (mut r Rng) range_i64(low i64, high i64) !i64 {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if low >= high {
		return errors.new_literal(err_invalid_bound, .invalid_input, 'low must be < high')
	}
	span := u64(high) - u64(low)
	offset := r.next_u64_bounded(span)!
	return i64(u64(low) + offset)
}

// next_f64_unit generates an exact 53-bit dyadic uniform f64 in [0.0, 1.0).
pub fn (mut r Rng) next_f64_unit() !f64 {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	return f64(r.next_u64()! >> 11) * (1.0 / 9007199254740992.0)
}

// next_bool generates an unbiased uniform boolean.
pub fn (mut r Rng) next_bool() !bool {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	return (r.next_u64()! >> 63) == 1
}

// uniform_f64 generates a uniform f64 in [low, high).
// Rejects non-finite bounds or low >= high before advancing r.
pub fn (mut r Rng) uniform_f64(low f64, high f64) !f64 {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if !math.is_finite(low) || !math.is_finite(high) || low >= high {
		return errors.new_literal(err_invalid_bound, .invalid_input, 'invalid uniform_f64 bounds')
	}
	u := r.next_f64_unit()!
	diff := high - low
	mut val := if math.is_finite(diff) { low + u * diff } else { (1.0 - u) * low + u * high }
	if val >= high {
		val = math.nextafter(high, low)
	}
	if val < low {
		val = low
	}
	return val
}

// normal generates a Gaussian variate N(mu, sigma^2) via Marsaglia polar Box-Muller.
// Rejects non-finite parameters or sigma <= 0 before advancing r.
pub fn (mut r Rng) normal(mu f64, sigma f64) !f64 {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if !math.is_finite(mu) || !math.is_finite(sigma) || sigma <= 0.0 {
		return errors.new_literal(err_invalid_param, .invalid_input, 'invalid normal parameters')
	}
	if r.has_spare {
		r.has_spare = false
		return mu + sigma * r.spare
	}
	for {
		u := 2.0 * r.next_f64_unit()! - 1.0
		v := 2.0 * r.next_f64_unit()! - 1.0
		s := u * u + v * v
		if s > 0.0 && s < 1.0 {
			factor := math.sqrt(-2.0 * math.log(s) / s)
			r.spare = v * factor
			r.has_spare = true
			return mu + sigma * (u * factor)
		}
	}
	return mu
}

// exponential generates an exponential variate Exp(rate).
// Rejects non-finite rate or rate <= 0 before advancing r.
pub fn (mut r Rng) exponential(rate f64) !f64 {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if !math.is_finite(rate) || rate <= 0.0 {
		return errors.new_literal(err_invalid_param, .invalid_input, 'invalid exponential rate')
	}
	u := r.next_f64_unit()!
	return -math.log(1.0 - u) / rate
}

// bernoulli returns true with probability p in [0.0, 1.0].
// Rejects NaN or p outside [0.0, 1.0] before advancing r.
pub fn (mut r Rng) bernoulli(p f64) !bool {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if !math.is_finite(p) || p < 0.0 || p > 1.0 {
		return errors.new_literal(err_invalid_param, .invalid_input, 'invalid bernoulli probability')
	}
	u := r.next_f64_unit()!
	return u < p
}

// shuffle performs an unbiased in-place Fisher-Yates permutation of items.
pub fn (mut r Rng) shuffle[T](mut items []T) ! {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if items.len <= 1 {
		return
	}
	for i := items.len - 1; i > 0; i-- {
		j := int(r.next_u64_bounded(u64(i + 1))!)
		tmp := items[i]
		items[i] = items[j]
		items[j] = tmp
	}
}

// sample_indices_into writes out.len strictly distinct indices from [0, population) into out.
// 0 heap allocations; rejects population < 0 or out.len > population without mutating out or advancing r.
pub fn (mut r Rng) sample_indices_into(population int, mut out []int) ! {
	if !r.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized rng')
	}
	if population < 0 || out.len > population {
		return errors.new_literal(err_invalid_sample_size, .invalid_input, 'invalid sample size')
	}
	if out.len == 0 {
		return
	}
	k := out.len
	mut filled := 0
	for j := population - k; j < population; j++ {
		t := int(r.next_u64_bounded(u64(j + 1))!)
		mut found := false
		for idx := 0; idx < filled; idx++ {
			if out[idx] == t {
				found = true
				break
			}
		}
		out[filled] = if found { j } else { t }
		filled++
	}
	r.shuffle(mut out)!
}
