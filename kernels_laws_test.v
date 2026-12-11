module kernels

import base.errors
import math
import memory

fn oracle_sum_f64_strict(xs []f64) f64 {
	mut acc := 0.0
	for x in xs {
		acc += x
	}
	return acc
}

fn oracle_sum_f64_4way(xs []f64) f64 {
	mut a0 := 0.0
	mut a1 := 0.0
	mut a2 := 0.0
	mut a3 := 0.0
	mut i := 0
	for xs.len - i >= 4 {
		a0 += xs[i]
		a1 += xs[i + 1]
		a2 += xs[i + 2]
		a3 += xs[i + 3]
		i += 4
	}
	mut tail := 0.0
	for i < xs.len {
		tail += xs[i]
		i++
	}
	return ((a0 + a1) + (a2 + a3)) + tail
}

fn oracle_dot_f64_strict(a []f64, b []f64) f64 {
	mut acc := 0.0
	for i := 0; i < a.len; i++ {
		acc = math.fma(a[i], b[i], acc)
	}
	return acc
}

fn oracle_dot_f64_4way(a []f64, b []f64) f64 {
	mut a0 := 0.0
	mut a1 := 0.0
	mut a2 := 0.0
	mut a3 := 0.0
	mut i := 0
	for a.len - i >= 4 {
		a0 = math.fma(a[i], b[i], a0)
		a1 = math.fma(a[i + 1], b[i + 1], a1)
		a2 = math.fma(a[i + 2], b[i + 2], a2)
		a3 = math.fma(a[i + 3], b[i + 3], a3)
		i += 4
	}
	mut tail := 0.0
	for i < a.len {
		tail = math.fma(a[i], b[i], tail)
		i++
	}
	return ((a0 + a1) + (a2 + a3)) + tail
}

fn test_law_scalar_refinement_lengths_0_to_129() ! {
	mut seed := u64(0x9e3779b97f4a7c15)
	for n := 0; n <= 129; n++ {
		seed = check_scalar_refinement(n, seed)!
	}
}

fn check_scalar_refinement(n int, start_seed u64) !u64 {
	mut a := []f64{len: n}
	mut b := []f64{len: n}
	mut out := []f64{len: n}
	mut vout_buf := []f64{len: n}
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
			vout_buf.free()
		}
	}
	mut seed := start_seed
	for i := 0; i < n; i++ {
		seed = seed * u64(6364136223846793005) + u64(1442695040888963407)
		a[i] = f64(i64(seed >> 32)) * 1e-6
		seed = seed * u64(6364136223846793005) + u64(1442695040888963407)
		b[i] = f64(i64(seed >> 32)) * 1e-6
	}
	assert math.f64_bits(sum_f64(a, .strict, .reject)!) == math.f64_bits(oracle_sum_f64_strict(a))
	assert math.f64_bits(sum_f64(a, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_4way(a))
	assert math.f64_bits(dot_f64(a, b, .strict, .reject)!) == math.f64_bits(oracle_dot_f64_strict(a,
		b))
	assert math.f64_bits(dot_f64(a, b, .approx, .reject)!) == math.f64_bits(oracle_dot_f64_4way(a,
		b))

	va := unsafe { memory.unsafe_view_from_ptr[f64](a.data, n, 8)! }
	vb := unsafe { memory.unsafe_view_from_ptr[f64](b.data, n, 8)! }
	assert math.f64_bits(sum_view_f64(va, .strict, .reject)!) == math.f64_bits(oracle_sum_f64_strict(a))
	assert math.f64_bits(sum_view_f64(va, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_4way(a))
	assert math.f64_bits(dot_view_f64(va, vb, .strict, .reject)!) == math.f64_bits(oracle_dot_f64_strict(a,
		b))
	assert math.f64_bits(dot_view_f64(va, vb, .approx, .reject)!) == math.f64_bits(oracle_dot_f64_4way(a,
		b))

	add_into_f64(mut out, a, b, .forbid_overlap, .reject)!
	for i := 0; i < n; i++ {
		assert math.f64_bits(out[i]) == math.f64_bits(a[i] + b[i])
	}
	scale_into_f64(mut out, a, 2.5, .forbid_overlap, .reject)!
	for i := 0; i < n; i++ {
		assert math.f64_bits(out[i]) == math.f64_bits(a[i] * 2.5)
	}

	mut vout := unsafe { memory.unsafe_mut_view_from_ptr[f64](vout_buf.data, n, 8)! }
	add_view_into_f64(mut vout, va, vb, .reject)!
	for i := 0; i < n; i++ {
		assert math.f64_bits(vout_buf[i]) == math.f64_bits(a[i] + b[i])
	}
	add_assign_view_f64(mut vout, va, .reject)!
	for i := 0; i < n; i++ {
		assert math.f64_bits(vout_buf[i]) == math.f64_bits((a[i] + b[i]) + a[i])
	}
	scale_in_place_view_f64(mut vout, 0.25, .reject)!
	for i := 0; i < n; i++ {
		assert math.f64_bits(vout_buf[i]) == math.f64_bits(((a[i] + b[i]) + a[i]) * 0.25)
	}

	return seed
}

fn test_law_sum_i64_stepwise_and_wrapping() ! {
	cases := [
		[max_i64, i64(1), i64(-1)],
		[min_i64, i64(-1), i64(1)],
		[i64(10), i64(-20), i64(30), i64(-5)],
	]
	defer {
		for c in cases {
			unsafe {
				c.free()
			}
		}
		unsafe {
			cases.free()
		}
	}
	for c in cases {
		mut sat := i64(0)
		mut wrap := u64(0)
		for v in c {
			if v > 0 && sat > max_i64 - v {
				sat = max_i64
			} else if v < 0 && sat < min_i64 - v {
				sat = min_i64
			} else {
				sat += v
			}
			wrap += u64(v)
		}
		assert sum_i64(c, .saturating)! == sat
		assert sum_i64(c, .wrapping)! == i64(wrap)
	}
}

fn test_law_error_atomicity_preserves_buffer() ! {
	mut out := [1.5, 2.5, 3.5, 4.5, 5.5]
	snap := [1.5, 2.5, 3.5, 4.5, 5.5]
	a := [1.0, 2.0, 3.0, 1e308, 5.0]
	b := [1.0, 2.0, 3.0, 1e308, 5.0]
	defer {
		unsafe {
			out.free()
			snap.free()
			a.free()
			b.free()
		}
	}
	// Overflow on element 3 under .reject must leave elements 0..2 untouched
	if _ := add_into_f64(mut out, a, b, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i := 0; i < out.len; i++ {
		assert math.f64_bits(out[i]) == math.f64_bits(snap[i])
	}
}
