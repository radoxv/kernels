module arith

import base.errors
import kernels
import kernels.numeric
import math

fn ulp_distance_f64(a f64, b f64) u64 {
	if a == b {
		return 0
	}
	ia := math.f64_bits(a)
	ib := math.f64_bits(b)
	sa := (ia >> 63) != 0
	sb := (ib >> 63) != 0
	if sa != sb {
		return (ia & u64(0x7fffffffffffffff)) + (ib & u64(0x7fffffffffffffff))
	}
	return if ia > ib { ia - ib } else { ib - ia }
}

fn test_law_fast_divider_u32_exhaustive_domain() ! {
	divisors := [
		u32(1),
		2,
		3,
		5,
		7,
		10,
		13,
		17,
		255,
		256,
		257,
		65535,
		65537,
		(u32(1) << 31) - 1,
		(u32(1) << 31) + 1,
		max_u32,
	]
	defer {
		unsafe {
			divisors.free()
		}
	}
	for d in divisors {
		fd := new_fast_divider_u32(d)!
		ns := [
			u32(0),
			1,
			if d > 1 { d - 1 } else { u32(0) },
			d,
			if d < max_u32 { d + 1 } else { max_u32 },
			if d <= max_u32 / 2 { 2 * d - 1 } else { max_u32 - 1 },
			if d <= max_u32 / 2 { 2 * d } else { max_u32 },
			max_u32 / 2,
			max_u32 - 1,
			max_u32,
		]
		for n in ns {
			q, r := fd.div_mod(n)!
			assert q == n / d
			assert r == n % d
			assert q * d + r == n
			assert r < d
		}
		unsafe {
			ns.free()
		}
	}
}

fn test_law_fast_divider_u64_exhaustive_domain() ! {
	divisors := [
		u64(1),
		2,
		3,
		7,
		13,
		1000000007,
		(u64(1) << 32) - 1,
		(u64(1) << 32) + 1,
		(u64(1) << 63) - 1,
		u64(1) << 63,
		(u64(1) << 63) + 1,
		max_u64 - 1,
		max_u64,
	]
	defer {
		unsafe {
			divisors.free()
		}
	}
	for d in divisors {
		fd := new_fast_divider_u64(d)!
		ns := [
			u64(0),
			1,
			if d > 1 { d - 1 } else { u64(0) },
			d,
			if d < max_u64 { d + 1 } else { max_u64 },
			if d <= max_u64 / 2 { 2 * d - 1 } else { max_u64 - 1 },
			if d <= max_u64 / 2 { 2 * d } else { max_u64 },
			max_u64 / 2,
			max_u64 - 1,
			max_u64,
		]
		for n in ns {
			q, r := fd.div_mod(n)!
			assert q == n / d
			assert r == n % d
			assert q * d + r == n
			assert r < d
		}
		unsafe {
			ns.free()
		}
	}
}

fn test_law_reciprocal_relative_error_and_ulp_bound() ! {
	xs := [
		3.0,
		7.0,
		-13.0,
		0.1,
		-0.3,
		1.2345678901234567,
		1e-30,
		-1e30,
		1e-307,
		1.7976931348623157e+308,
	]
	mut out_s := []f64{len: xs.len}
	mut out_a := []f64{len: xs.len}
	defer {
		unsafe {
			xs.free()
			out_s.free()
			out_a.free()
		}
	}
	reciprocal_into(mut out_s, xs, .strict, .forbid_overlap, .reject)!
	reciprocal_into(mut out_a, xs, .approx, .forbid_overlap, .reject)!
	eps := math.ldexp(1.0, -52)
	for i := 0; i < xs.len; i++ {
		rel := math.abs(out_a[i] - out_s[i]) / math.abs(out_s[i])
		assert rel <= 4.0 * eps
		assert ulp_distance_f64(out_a[i], out_s[i]) <= 2
	}
}

fn test_law_prefix_sum_identities_and_atomicity() ! {
	xs_i64 := [i64(5), -3, 12, -7, 0, 9]
	mut out_i64 := []i64{len: xs_i64.len}
	defer {
		unsafe {
			xs_i64.free()
			out_i64.free()
		}
	}
	prefix_sum_i64_into(mut out_i64, xs_i64, .checked, .forbid_overlap)!
	assert out_i64[0] == xs_i64[0]
	for i := 1; i < xs_i64.len; i++ {
		assert out_i64[i] - out_i64[i - 1] == xs_i64[i]
	}

	xs_f64 := [1.5, -0.25, 1e16, 1.0, -1e16, 3.25]
	mut out_f64 := []f64{len: xs_f64.len}
	mut out_comp := []f64{len: xs_f64.len}
	defer {
		unsafe {
			xs_f64.free()
			out_f64.free()
			out_comp.free()
		}
	}
	prefix_sum_f64_into(mut out_f64, xs_f64, .forbid_overlap, .reject)!
	prefix_sum_compensated_f64_into(mut out_comp, xs_f64, .forbid_overlap, .reject)!
	assert math.f64_bits(out_f64[xs_f64.len - 1]) == math.f64_bits(kernels.sum_f64(xs_f64,
		.strict, .reject)!)
	assert math.f64_bits(out_comp[xs_f64.len - 1]) == math.f64_bits(numeric.sum_compensated(xs_f64,
		.reject)!)

	// Staggered overlap full-buffer atomicity law
	mut backing := [11.0, 22.0, 33.0, 44.0, 55.0]
	defer {
		unsafe {
			backing.free()
		}
	}
	mut view_out := unsafe { backing[1..4] }
	view_in := unsafe { backing[0..3] }
	if _ := prefix_sum_f64_into(mut view_out, view_in, .allow_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert backing[0] == 11.0 && backing[1] == 22.0 && backing[2] == 33.0 && backing[3] == 44.0 && backing[4] == 55.0
}

fn xorshift64_next(state u64) u64 {
	mut x := state
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	return x
}

fn test_law_fast_divider_seeded_random_sweep() ! {
	mut rng := u64(0x9e3779b97f4a7c15)
	for i := 0; i < 200; i++ {
		rng = xorshift64_next(rng)
		d32_raw := u32(rng)
		d32 := if d32_raw == 0 { u32(1) } else { d32_raw }
		rng = xorshift64_next(rng)
		mut n32 := u32(rng)
		if i % 4 == 0 && d32 > 1 {
			// Exercise exact n = k * d - 1 boundary
			k32 := (u32(rng >> 32) % (max_u32 / d32)) + 1
			n32 = k32 * d32 - 1
		}
		fd32 := new_fast_divider_u32(d32)!
		q32, r32 := fd32.div_mod(n32)!
		assert q32 == n32 / d32
		assert r32 == n32 % d32
		assert q32 * d32 + r32 == n32
		assert r32 < d32

		rng = xorshift64_next(rng)
		d64 := if rng == 0 { u64(1) } else { rng }
		rng = xorshift64_next(rng)
		mut n64 := rng
		if i % 4 == 0 && d64 > 1 {
			max_k64 := max_u64 / d64
			k64 := if max_k64 > 1 { (rng % max_k64) + 1 } else { u64(1) }
			n64 = k64 * d64 - 1
		}
		fd64 := new_fast_divider_u64(d64)!
		q64, r64 := fd64.div_mod(n64)!
		assert q64 == n64 / d64
		assert r64 == n64 % d64
		assert q64 * d64 + r64 == n64
		assert r64 < d64
	}
}
