module kernels

import base.errors
import kernels.cpu
import math
import memory

fn simd_test_tiers() []u64 {
	host := cpu.host_dispatch_mask()
	mut tiers := []u64{cap: 4}
	tiers << u64(0)
	t1 := host & (cpu.feature_bit(.avx) | cpu.feature_bit(.avx2))
	if t1 !in tiers {
		tiers << t1
	}
	t2 := host & (cpu.feature_bit(.avx) | cpu.feature_bit(.fma))
	if t2 !in tiers {
		tiers << t2
	}
	t3 := host & (cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.fma))
	if t3 !in tiers {
		tiers << t3
	}
	return tiers
}

fn test_simd_equivalence_lengths_0_to_257_and_offsets() ! {
	if cpu.simd_compiled() {
		assert cpu.features().arch() == .amd64
	}
	tiers := simd_test_tiers()
	defer {
		unsafe {
			tiers.free()
		}
	}
	mut seed := u64(0x123456789abcdef0)
	for n := 0; n <= 257; n++ {
		seed = check_simd_length(n, tiers, seed)!
	}
	check_simd_offsets(tiers)!
}

fn check_simd_length(n int, tiers []u64, start_seed u64) !u64 {
	mut a := []f64{len: n}
	mut b := []f64{len: n}
	mut ref_out := []f64{len: n}
	mut out := []f64{len: n}
	mut vref_buf := []f64{len: n}
	mut vout_buf := []f64{len: n}
	defer {
		unsafe {
			a.free()
			b.free()
			ref_out.free()
			out.free()
			vref_buf.free()
			vout_buf.free()
		}
	}
	mut seed := start_seed
	for i := 0; i < n; i++ {
		seed = seed * u64(6364136223846793005) + u64(1442695040888963407)
		a[i] = f64(i64(seed >> 32)) * 1e-7
		seed = seed * u64(6364136223846793005) + u64(1442695040888963407)
		b[i] = f64(i64(seed >> 32)) * 1e-7
	}
	ref_sum_s := sum_f64_with_mask(a, .strict, .reject, 0)!
	ref_sum_a := sum_f64_with_mask(a, .approx, .reject, 0)!
	ref_dot_s := dot_f64_with_mask(a, b, .strict, .reject, 0)!
	ref_dot_a := dot_f64_with_mask(a, b, .approx, .reject, 0)!
	add_into_f64_with_mask(mut ref_out, a, b, .forbid_overlap, .reject, 0)!

	va := unsafe { memory.unsafe_view_from_ptr[f64](a.data, n, 8)! }
	vb := unsafe { memory.unsafe_view_from_ptr[f64](b.data, n, 8)! }

	for mask in tiers {
		assert math.f64_bits(sum_f64_with_mask(a, .strict, .reject, mask)!) == math.f64_bits(ref_sum_s)
		assert math.f64_bits(sum_f64_with_mask(a, .approx, .reject, mask)!) == math.f64_bits(ref_sum_a)
		assert math.f64_bits(dot_f64_with_mask(a, b, .strict, .reject, mask)!) == math.f64_bits(ref_dot_s)
		assert math.f64_bits(dot_f64_with_mask(a, b, .approx, .reject, mask)!) == math.f64_bits(ref_dot_a)

		assert math.f64_bits(sum_view_f64_with_mask(va, .strict, .reject, mask)!) == math.f64_bits(ref_sum_s)
		assert math.f64_bits(sum_view_f64_with_mask(va, .approx, .reject, mask)!) == math.f64_bits(ref_sum_a)
		assert math.f64_bits(dot_view_f64_with_mask(va, vb, .strict, .reject, mask)!) == math.f64_bits(ref_dot_s)
		assert math.f64_bits(dot_view_f64_with_mask(va, vb, .approx, .reject, mask)!) == math.f64_bits(ref_dot_a)

		add_into_f64_with_mask(mut out, a, b, .forbid_overlap, .reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(ref_out[i])
		}
		scale_into_f64_with_mask(mut out, a, 1.5, .forbid_overlap, .reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(a[i] * 1.5)
		}

		mut vout := unsafe { memory.unsafe_mut_view_from_ptr[f64](vout_buf.data, n, 8)! }
		add_view_into_f64_with_mask(mut vout, va, vb, .reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(vout_buf[i]) == math.f64_bits(ref_out[i])
		}
		add_assign_view_f64_with_mask(mut vout, va, .reject, mask)!
		for i := 0; i < n; i++ {
			vref_buf[i] = ref_out[i] + a[i]
			assert math.f64_bits(vout_buf[i]) == math.f64_bits(vref_buf[i])
		}
		scale_in_place_view_f64_with_mask(mut vout, -0.5, .reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(vout_buf[i]) == math.f64_bits(vref_buf[i] * -0.5)
		}
	}

	return seed
}

fn check_simd_offsets(tiers []u64) ! {
	// Unaligned sub-slice offsets 0..7
	mut big_a := []f64{len: 48}
	mut big_b := []f64{len: 48}
	mut big_out := []f64{len: 48}
	defer {
		unsafe {
			big_a.free()
			big_b.free()
			big_out.free()
		}
	}
	for i := 0; i < 48; i++ {
		big_a[i] = f64(i) * 0.25 - 3.5
		big_b[i] = f64(48 - i) * 0.125 + 1.25
	}
	for off := 0; off < 8; off++ {
		sa := unsafe { big_a[off..off + 23] }
		sb := unsafe { big_b[off..off + 23] }
		mut sout := unsafe { big_out[off..off + 23] }
		ref_s := sum_f64_with_mask(sa, .approx, .reject, 0)!
		ref_d := dot_f64_with_mask(sa, sb, .approx, .reject, 0)!
		for mask in tiers {
			assert math.f64_bits(sum_f64_with_mask(sa, .approx, .reject, mask)!) == math.f64_bits(ref_s)
			assert math.f64_bits(dot_f64_with_mask(sa, sb, .approx, .reject, mask)!) == math.f64_bits(ref_d)
			add_into_f64_with_mask(mut sout, sa, sb, .forbid_overlap, .reject, mask)!
			for i := 0; i < 23; i++ {
				assert math.f64_bits(sout[i]) == math.f64_bits(sa[i] + sb[i])
			}
		}
	}
}

fn test_simd_negative_zero_and_subnormals() ! {
	tiers := simd_test_tiers()
	defer {
		unsafe {
			tiers.free()
		}
	}
	neg_zeros := [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0]
	ones := [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
	subnorm := [5e-324, 5e-324, 5e-324, 5e-324, 5e-324, 5e-324, 5e-324, 5e-324, 5e-324]
	defer {
		unsafe {
			neg_zeros.free()
			ones.free()
			subnorm.free()
		}
	}
	for mask in tiers {
		// +0.0 accumulator + -0.0 == +0.0 (0x0000000000000000)
		s_a := sum_f64_with_mask(neg_zeros, .approx, .reject, mask)!
		assert math.f64_bits(s_a) == u64(0)
		s_s := sum_f64_with_mask(neg_zeros, .strict, .reject, mask)!
		assert math.f64_bits(s_s) == u64(0)

		d_a := dot_f64_with_mask(neg_zeros, ones, .approx, .reject, mask)!
		assert math.f64_bits(d_a) == u64(0)
		d_s := dot_f64_with_mask(neg_zeros, ones, .strict, .reject, mask)!
		assert math.f64_bits(d_s) == u64(0)

		sub_sum := sum_f64_with_mask(subnorm, .approx, .reject, mask)!
		assert math.f64_bits(sub_sum) == math.f64_bits(sum_f64_with_mask(subnorm, .approx,
			.reject, 0)!)
	}
}

fn test_simd_nan_inf_and_last_lane_atomicity() ! {
	tiers := simd_test_tiers()
	defer {
		unsafe {
			tiers.free()
		}
	}
	lengths := [8, 11, 16, 35]
	defer {
		unsafe {
			lengths.free()
		}
	}
	for n in lengths {
		check_simd_last_lane(n, tiers)!
	}
	check_simd_nonfinite_inputs(tiers)!
}

fn check_simd_last_lane(n int, tiers []u64) ! {
	mut a := []f64{len: n, init: 1.0}
	mut b := []f64{len: n, init: 2.0}
	mut out := []f64{len: n, init: 42.0}
	mut snap := []f64{len: n, init: 42.0}
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
			snap.free()
		}
	}
	a[n - 1] = 1e308
	b[n - 1] = 1e308
	for mask in tiers {
		if _ := add_into_f64_with_mask(mut out, a, b, .forbid_overlap, .reject, mask) {
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(snap[i])
		}
		if _ := scale_into_f64_with_mask(mut out, a, 2.0, .forbid_overlap, .reject,
			mask)
		{
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(snap[i])
		}
		// .propagate must produce +Inf in last lane
		add_into_f64_with_mask(mut out, a, b, .forbid_overlap, .propagate, mask)!
		assert math.is_inf(out[n - 1], 1)
		for i := 0; i < n; i++ {
			out[i] = 42.0
		}
	}
	// NaN in last lane
	a[n - 1] = math.nan()
	b[n - 1] = 1.0
	for mask in tiers {
		if _ := sum_f64_with_mask(a, .approx, .reject, mask) {
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		if _ := dot_f64_with_mask(a, b, .strict, .reject, mask) {
			assert false
		} else {
			assert errors.code_of(err) == err_nan_or_inf
			errors.destroy_error(err)
		}
		assert math.is_nan(sum_f64_with_mask(a, .approx, .propagate, mask)!)
	}
}

fn check_simd_nonfinite_inputs(tiers []u64) ! {
	// Non-finite inputs (NaN, +Inf, -Inf) at every lane 0..3 of first, middle, last vectors and scalar tail.
	bad_vals := [math.nan(), math.inf(1), math.inf(-1)]
	defer {
		unsafe {
			bad_vals.free()
		}
	}
	n_lanes := 15
	mut a15 := []f64{len: n_lanes, init: 1.0}
	mut b15 := []f64{len: n_lanes, init: 2.0}
	mut out15 := []f64{len: n_lanes, init: 77.25}
	mut snap15 := []f64{len: n_lanes, init: 77.25}
	defer {
		unsafe {
			a15.free()
			b15.free()
			out15.free()
			snap15.free()
		}
	}
	for bad_val in bad_vals {
		for idx := 0; idx < n_lanes; idx++ {
			for i := 0; i < n_lanes; i++ {
				a15[i] = 1.0
				b15[i] = 2.0
				out15[i] = 77.25
			}
			a15[idx] = bad_val
			for mask in tiers {
				if _ := add_into_f64_with_mask(mut out15, a15, b15, .forbid_overlap,
					.reject, mask)
				{
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
				for i := 0; i < n_lanes; i++ {
					assert math.f64_bits(out15[i]) == math.f64_bits(snap15[i])
				}
				if _ := scale_into_f64_with_mask(mut out15, a15, 2.0, .forbid_overlap,
					.reject, mask)
				{
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
				for i := 0; i < n_lanes; i++ {
					assert math.f64_bits(out15[i]) == math.f64_bits(snap15[i])
				}
				if _ := sum_f64_with_mask(a15, .approx, .reject, mask) {
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
				if _ := dot_f64_with_mask(a15, b15, .strict, .reject, mask) {
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
				if _ := dot_f64_with_mask(a15, b15, .approx, .reject, mask) {
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
			}
		}
	}
}

fn test_simd_inplace_exact_start_aliasing() ! {
	tiers := simd_test_tiers()
	defer {
		unsafe {
			tiers.free()
		}
	}
	for n := 8; n <= 67; n++ {
		check_simd_inplace_aliasing(n, tiers)!
	}
}

fn check_simd_inplace_aliasing(n int, tiers []u64) ! {
	mut out := []f64{len: n}
	mut other := []f64{len: n}
	mut ref_out := []f64{len: n}
	defer {
		unsafe {
			out.free()
			other.free()
			ref_out.free()
		}
	}
	for mask in tiers {
		for i := 0; i < n; i++ {
			out[i] = f64(i) + 1.0
			other[i] = f64(i) * 0.5 + 2.0
			ref_out[i] = out[i] + other[i]
		}
		// out == a
		add_into_f64_with_mask(mut out, out, other, .allow_overlap, .reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(ref_out[i])
		}
		// out == b
		for i := 0; i < n; i++ {
			out[i] = f64(i) + 1.0
			ref_out[i] = other[i] + out[i]
		}
		add_into_f64_with_mask(mut out, other, out, .allow_overlap, .reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(ref_out[i])
		}
		// out == a == b
		for i := 0; i < n; i++ {
			out[i] = f64(i) + 1.0
			ref_out[i] = out[i] + out[i]
		}
		add_into_f64_with_mask(mut out, out, out, .allow_overlap, .reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(ref_out[i])
		}
		// scale out == a
		for i := 0; i < n; i++ {
			out[i] = f64(i) + 1.0
			ref_out[i] = out[i] * 3.0
		}
		scale_into_f64_with_mask(mut out, out, 3.0, .allow_overlap, .reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(ref_out[i])
		}
	}
}

fn check_f64_bits_or_nan(got f64, want f64) {
	if math.is_nan(want) {
		assert math.is_nan(got)
	} else {
		assert math.f64_bits(got) == math.f64_bits(want)
	}
}

fn check_simd_propagate_len(n int, tiers []u64, specials [14]f64) ! {
	mut a := []f64{len: n}
	mut b := []f64{len: n}
	mut ref_add := []f64{len: n}
	mut ref_scale := []f64{len: n}
	mut got_out := []f64{len: n}
	mut vout_buf := []f64{len: n}
	defer {
		unsafe {
			a.free()
			b.free()
			ref_add.free()
			ref_scale.free()
			got_out.free()
			vout_buf.free()
		}
	}
	for i := 0; i < n; i++ {
		a[i] = specials[i % specials.len]
		b[i] = specials[(i + 5) % specials.len]
	}
	ref_sum_s := sum_f64_with_mask(a, .strict, .propagate, 0)!
	ref_sum_a := sum_f64_with_mask(a, .approx, .propagate, 0)!
	ref_dot_s := dot_f64_with_mask(a, b, .strict, .propagate, 0)!
	ref_dot_a := dot_f64_with_mask(a, b, .approx, .propagate, 0)!
	add_into_f64_with_mask(mut ref_add, a, b, .forbid_overlap, .propagate, 0)!
	scale_into_f64_with_mask(mut ref_scale, a, -0.0, .forbid_overlap, .propagate, 0)!

	va := unsafe { memory.unsafe_view_from_ptr[f64](a.data, n, 8)! }
	vb := unsafe { memory.unsafe_view_from_ptr[f64](b.data, n, 8)! }
	mut vout := unsafe { memory.unsafe_mut_view_from_ptr[f64](vout_buf.data, n, 8)! }

	for mask in tiers {
		check_f64_bits_or_nan(sum_f64_with_mask(a, .strict, .propagate, mask)!, ref_sum_s)
		check_f64_bits_or_nan(sum_f64_with_mask(a, .approx, .propagate, mask)!, ref_sum_a)
		check_f64_bits_or_nan(dot_f64_with_mask(a, b, .strict, .propagate, mask)!, ref_dot_s)
		check_f64_bits_or_nan(dot_f64_with_mask(a, b, .approx, .propagate, mask)!, ref_dot_a)
		check_f64_bits_or_nan(sum_view_f64_with_mask(va, .approx, .propagate, mask)!,
			ref_sum_a)
		check_f64_bits_or_nan(dot_view_f64_with_mask(va, vb, .strict, .propagate, mask)!,
			ref_dot_s)
		check_f64_bits_or_nan(dot_view_f64_with_mask(va, vb, .approx, .propagate, mask)!,
			ref_dot_a)

		add_into_f64_with_mask(mut got_out, a, b, .forbid_overlap, .propagate, mask)!
		add_view_into_f64_with_mask(mut vout, va, vb, .propagate, mask)!
		for i := 0; i < n; i++ {
			check_f64_bits_or_nan(got_out[i], ref_add[i])
			check_f64_bits_or_nan(vout_buf[i], ref_add[i])
		}
		scale_into_f64_with_mask(mut got_out, a, -0.0, .forbid_overlap, .propagate, mask)!
		for i := 0; i < n; i++ {
			check_f64_bits_or_nan(got_out[i], ref_scale[i])
		}
	}
}

fn test_simd_propagate_specials_tail_and_subnormals() ! {
	tiers := simd_test_tiers()
	defer {
		unsafe {
			tiers.free()
		}
	}
	specials := [0.0, -0.0, 5e-324, -5e-324, 2.225073858507201e-308, -2.225073858507201e-308,
		2.2250738585072014e-308, 1.0, -1.0, 1e308, -1e308, math.inf(1), math.inf(-1), math.nan()]!
	lens := [1, 2, 3, 5, 7, 9, 11, 13, 15]!
	for n in lens {
		check_simd_propagate_len(n, tiers, specials)!
	}

	// Explicit -0.0 preservation in elementwise add (-0.0 + -0.0 == -0.0) and scale (+0.0 * -1.0 == -0.0).
	neg_z := [-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0]
	pos_z := [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	mut out_z := []f64{len: 9}
	defer {
		unsafe {
			neg_z.free()
			pos_z.free()
			out_z.free()
		}
	}
	neg_zero_bits := u64(0x8000000000000000)
	for mask in tiers {
		add_into_f64_with_mask(mut out_z, neg_z, neg_z, .forbid_overlap, .reject, mask)!
		for i := 0; i < 9; i++ {
			assert math.f64_bits(out_z[i]) == neg_zero_bits
		}
		scale_into_f64_with_mask(mut out_z, pos_z, -1.0, .forbid_overlap, .reject, mask)!
		for i := 0; i < 9; i++ {
			assert math.f64_bits(out_z[i]) == neg_zero_bits
		}
	}
}
