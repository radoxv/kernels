module arith

import base.errors
import kernels
import kernels.numeric
import math

fn ldexp_pow2(exp int) f64 {
	return math.ldexp(1.0, exp)
}

fn test_axpy_and_fma_strict_vs_approx_and_policies() ! {
	p27 := ldexp_pow2(-27)
	a := 1.0 + p27
	x := [1.0 - p27]
	mut y_strict := [-1.0]
	mut y_approx := [-1.0]
	defer {
		unsafe {
			x.free()
			y_strict.free()
			y_approx.free()
		}
	}

	axpy_into(mut y_strict, a, x, .strict, .forbid_overlap, .reject)!
	axpy_into(mut y_approx, a, x, .approx, .forbid_overlap, .reject)!
	assert math.f64_bits(y_strict[0]) == u64(0xbc90000000000000)
	assert math.f64_bits(y_approx[0]) == u64(0x0000000000000000)

	a_sl := [a]
	c_sl := [-1.0]
	mut out_strict := [0.0]
	mut out_approx := [0.0]
	defer {
		unsafe {
			a_sl.free()
			c_sl.free()
			out_strict.free()
			out_approx.free()
		}
	}
	fma_slice_into(mut out_strict, a_sl, x, c_sl, .strict, .forbid_overlap, .reject)!
	fma_slice_into(mut out_approx, a_sl, x, c_sl, .approx, .forbid_overlap, .reject)!
	assert math.f64_bits(out_strict[0]) == u64(0xbc90000000000000)
	assert math.f64_bits(out_approx[0]) == u64(0x0000000000000000)

	// Unset policies fail closed
	if _ := axpy_into(mut y_strict, a, x, .unset, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := axpy_into(mut y_strict, a, x, .strict, .unset, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := axpy_into(mut y_strict, a, x, .strict, .forbid_overlap, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	// Length mismatch is atomic
	mut y_mis := [7.0, 8.0]
	defer {
		unsafe {
			y_mis.free()
		}
	}
	if _ := axpy_into(mut y_mis, 2.0, x, .strict, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	assert y_mis[0] == 7.0 && y_mis[1] == 8.0

	// Reject non-finite scalar a, inputs, and overflow result before writing
	mut y_ovf := [1.0, 1e308]
	x_ovf := [2.0, 1e308]
	defer {
		unsafe {
			y_ovf.free()
			x_ovf.free()
		}
	}
	if _ := axpy_into(mut y_ovf, math.nan(), x_ovf, .strict, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert y_ovf[0] == 1.0 && y_ovf[1] == 1e308

	if _ := axpy_into(mut y_ovf, 2.0, x_ovf, .strict, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert y_ovf[0] == 1.0 && y_ovf[1] == 1e308

	// Propagate allows non-finite
	axpy_into(mut y_ovf, 2.0, x_ovf, .strict, .forbid_overlap, .propagate)!
	assert y_ovf[0] == 5.0
	assert math.is_inf(y_ovf[1], 1)

	// Empty slices
	empty := []f64{}
	mut empty_out := []f64{}
	defer {
		unsafe {
			empty.free()
			empty_out.free()
		}
	}
	axpy_into(mut empty_out, 2.0, empty, .strict, .forbid_overlap, .reject)!
	fma_slice_into(mut empty_out, empty, empty, empty, .strict, .forbid_overlap, .reject)!
}

fn test_uniform_aliasing_across_arith() ! {
	mut buf := [1.0, 2.0, 3.0, 4.0, 5.0]
	defer {
		unsafe {
			buf.free()
		}
	}
	mut s_out := unsafe { buf[1..4] }
	s_in := unsafe { buf[0..3] }

	// Staggered overlap rejected under both .forbid_overlap and .allow_overlap
	if _ := axpy_into(mut s_out, 2.0, s_in, .strict, .allow_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert buf[0] == 1.0 && buf[1] == 2.0 && buf[2] == 3.0 && buf[3] == 4.0 && buf[4] == 5.0

	if _ := reciprocal_into(mut s_out, s_in, .strict, .allow_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert buf[0] == 1.0 && buf[1] == 2.0 && buf[2] == 3.0 && buf[3] == 4.0 && buf[4] == 5.0

	// Identical start rejected under .forbid_overlap, allowed under .allow_overlap
	if _ := reciprocal_into(mut buf, buf, .strict, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	reciprocal_into(mut buf, buf, .strict, .allow_overlap, .reject)!
	assert buf[0] == 1.0 && buf[1] == 0.5
}

fn test_fast_divider_32_and_64() ! {
	if _ := new_fast_divider_u32(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_zero_divisor
		errors.destroy_error(err)
	}
	if _ := new_fast_divider_u64(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_zero_divisor
		errors.destroy_error(err)
	}

	uninit32 := FastDivider32{}
	assert !uninit32.is_valid()
	assert uninit32.divisor() == 0
	if _ := uninit32.divide(10) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	uninit64 := FastDivider64{}
	assert !uninit64.is_valid()
	assert uninit64.divisor() == 0
	if _ := uninit64.divide(10) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	d1 := new_fast_divider_u64(1)!
	q1, r1 := d1.div_mod(max_u64)!
	assert q1 == max_u64 && r1 == 0

	d13 := new_fast_divider_u64(13)!
	q13, r13 := d13.div_mod(1000000007)!
	assert q13 == 76923077 && r13 == 6

	dhi := new_fast_divider_u64((u64(1) << 63) + 1)!
	qhi, rhi := dhi.div_mod(max_u64)!
	assert qhi == 1 && rhi == 9223372036854775806

	// Slice division + aliasing
	in32 := [u32(0), 13, 25, 1000]
	mut out32 := [u32(0), 0, 0, 0]
	defer {
		unsafe {
			in32.free()
			out32.free()
		}
	}
	d32 := new_fast_divider_u32(13)!
	d32.divide_slice_into(mut out32, in32, .forbid_overlap)!
	assert out32[0] == 0 && out32[1] == 1 && out32[2] == 1 && out32[3] == 76
	d32.divide_slice_into(mut out32, out32, .allow_overlap)!
	assert out32[3] == 5

	// FastDivider64.divide_slice_into: disjoint, in-place, forbid_overlap atomic, length mismatch, unset
	in64 := [u64(0), 13, 25, 1000, max_u64]
	mut out64 := [u64(99), 99, 99, 99, 99]
	defer {
		unsafe {
			in64.free()
			out64.free()
		}
	}
	d64 := new_fast_divider_u64(13)!
	d64.divide_slice_into(mut out64, in64, .forbid_overlap)!
	assert out64[0] == 0 && out64[1] == 1 && out64[2] == 1 && out64[3] == 76
	assert out64[4] == max_u64 / u64(13)

	// In-place .allow_overlap
	d64.divide_slice_into(mut out64, out64, .allow_overlap)!
	assert out64[3] == 5

	// .forbid_overlap rejects in-place atomically
	mut inplace64 := [u64(26), 39, 52]
	defer {
		unsafe {
			inplace64.free()
		}
	}
	if _ := d64.divide_slice_into(mut inplace64, inplace64, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert inplace64[0] == 26 && inplace64[1] == 39 && inplace64[2] == 52

	// Length mismatch is atomic
	if _ := d64.divide_slice_into(mut inplace64, in64, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	assert inplace64[0] == 26 && inplace64[1] == 39 && inplace64[2] == 52

	// .unset policy fails closed atomically
	if _ := d64.divide_slice_into(mut out64, in64, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	// Uninitialized FastDivider64 fails closed atomically
	if _ := uninit64.divide_slice_into(mut inplace64, inplace64, .allow_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	assert inplace64[0] == 26 && inplace64[1] == 39 && inplace64[2] == 52
}

fn test_reciprocal_into_specials_and_accuracy() ! {
	// Rejects zero and subnormal overflow before mutating out
	x_zero := [2.0, -0.0]
	mut out_zero := [9.0, 9.0]
	defer {
		unsafe {
			x_zero.free()
			out_zero.free()
		}
	}
	if _ := reciprocal_into(mut out_zero, x_zero, .strict, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert out_zero[0] == 9.0 && out_zero[1] == 9.0

	x_tiny := [2.0, 5e-324]
	defer {
		unsafe {
			x_tiny.free()
		}
	}
	if _ := reciprocal_into(mut out_zero, x_tiny, .approx, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert out_zero[0] == 9.0 && out_zero[1] == 9.0

	// Propagate preserves signed zero and signed inf bit patterns
	neg_zero := math.f64_from_bits(u64(0x8000000000000000))
	spec_x := [0.0, neg_zero, math.inf(1), math.inf(-1), math.nan()]
	mut spec_strict := [0.0, 0.0, 0.0, 0.0, 0.0]
	mut spec_approx := [0.0, 0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			spec_x.free()
			spec_strict.free()
			spec_approx.free()
		}
	}
	reciprocal_into(mut spec_strict, spec_x, .strict, .forbid_overlap, .propagate)!
	reciprocal_into(mut spec_approx, spec_x, .approx, .forbid_overlap, .propagate)!
	assert math.f64_bits(spec_strict[0]) == u64(0x7ff0000000000000)
	assert math.f64_bits(spec_strict[1]) == u64(0xfff0000000000000)
	assert math.f64_bits(spec_strict[2]) == u64(0x0000000000000000)
	assert math.f64_bits(spec_strict[3]) == u64(0x8000000000000000)
	assert math.is_nan(spec_strict[4])
	assert math.f64_bits(spec_approx[1]) == u64(0xfff0000000000000)
	assert math.f64_bits(spec_approx[3]) == u64(0x8000000000000000)
	assert math.is_nan(spec_approx[4])

	// Non-power-of-two accuracy and extreme exponents (max_f64 -> subnormal output, 1e-307 -> near max_f64)
	samples := [3.0, 7.0, -13.0, 1e-307, 1.7976931348623157e+308]
	mut out_s := [0.0, 0.0, 0.0, 0.0, 0.0]
	mut out_a := [0.0, 0.0, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			samples.free()
			out_s.free()
			out_a.free()
		}
	}
	reciprocal_into(mut out_s, samples, .strict, .forbid_overlap, .reject)!
	reciprocal_into(mut out_a, samples, .approx, .forbid_overlap, .reject)!
	eps := ldexp_pow2(-52)
	for i := 0; i < samples.len; i++ {
		rel := math.abs(out_a[i] - out_s[i]) / math.abs(out_s[i])
		assert rel <= 4.0 * eps
	}
}

fn test_prefix_sums_and_atomicity() ! {
	// i64 checked overflow atomicity (even in-place)
	mut i_buf := [max_i64, 1]
	defer {
		unsafe {
			i_buf.free()
		}
	}
	if _ := prefix_sum_i64_into(mut i_buf, i_buf, .checked, .allow_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	assert i_buf[0] == max_i64 && i_buf[1] == 1

	// i64 saturating stepwise
	sat_in := [max_i64, 1, -1]
	mut sat_out := [i64(0), 0, 0]
	defer {
		unsafe {
			sat_in.free()
			sat_out.free()
		}
	}
	prefix_sum_i64_into(mut sat_out, sat_in, .saturating, .forbid_overlap)!
	assert sat_out[0] == max_i64 && sat_out[1] == max_i64 && sat_out[2] == max_i64 - 1

	// u64 checked / saturating / wrapping
	u_in := [max_u64, u64(5)]
	mut u_out := [u64(99), 99]
	defer {
		unsafe {
			u_in.free()
			u_out.free()
		}
	}
	if _ := prefix_sum_u64_into(mut u_out, u_in, .checked, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	assert u_out[0] == 99 && u_out[1] == 99

	prefix_sum_u64_into(mut u_out, u_in, .saturating, .forbid_overlap)!
	assert u_out[0] == max_u64 && u_out[1] == max_u64
	prefix_sum_u64_into(mut u_out, u_in, .wrapping, .forbid_overlap)!
	assert u_out[0] == max_u64 && u_out[1] == 4

	// f64 strict vs compensated
	f_in := [1e16, 1.0, -1e16]
	mut f_strict := [0.0, 0.0, 0.0]
	mut f_comp := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			f_in.free()
			f_strict.free()
			f_comp.free()
		}
	}
	prefix_sum_f64_into(mut f_strict, f_in, .forbid_overlap, .reject)!
	prefix_sum_compensated_f64_into(mut f_comp, f_in, .forbid_overlap, .reject)!
	assert math.f64_bits(f_strict[2]) == math.f64_bits(kernels.sum_f64(f_in, .strict, .reject)!)
	assert f_comp[2] == 1.0
	assert f_comp[2] == numeric.sum_compensated(f_in, .reject)!

	// Lone +Inf under .propagate in compensated prefix sum
	inf_in := [1.0, math.inf(1), 2.0]
	mut inf_out := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			inf_in.free()
			inf_out.free()
		}
	}
	prefix_sum_compensated_f64_into(mut inf_out, inf_in, .forbid_overlap, .propagate)!
	assert inf_out[0] == 1.0
	assert math.is_inf(inf_out[1], 1)
	assert math.is_inf(inf_out[2], 1)
}
