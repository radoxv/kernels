module kernels

import base.errors
import kernels.cpu
import math
import memory

fn test_active_backend_and_delegates() {
	f := cpu.features()
	assert simd_compiled() == cpu.simd_compiled()
	assert active_backend(f) == backend_for(f, simd_compiled())

	portable_expected := if f.pointer_bits() == 64 && f.is_little_endian() {
		KernelBackend.swar
	} else {
		KernelBackend.scalar
	}
	f_no_osxsave := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.fma),
		false, false)
	assert backend_for(f_no_osxsave, true) == .sse2
	assert backend_for(f_no_osxsave, false) == portable_expected

	f_sse42 := cpu.synthetic_features(.amd64, cpu.feature_bit(.sse42), false, false)
	assert backend_for(f_sse42, true) == .sse42
	assert backend_for(f_sse42, false) == portable_expected

	f_avx2 := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx) | cpu.feature_bit(.avx2),
		true, false)
	assert backend_for(f_avx2, true) == .avx2
	assert backend_for(f_avx2, false) == portable_expected

	f_avx2_fma := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.fma),
		true, false)
	assert backend_for(f_avx2_fma, true) == .avx2_fma
	assert backend_for(f_avx2_fma, false) == portable_expected

	f_arm64 := cpu.synthetic_features(.arm64, cpu.feature_bit(.neon), false, false)
	assert backend_for(f_arm64, true) == portable_expected
	assert backend_for(f_arm64, false) == portable_expected

	msg := 'hello-kernels'.bytes()
	defer {
		unsafe {
			msg.free()
		}
	}
	if idx := find_byte(msg, `k`) {
		assert idx == 6
	} else {
		assert false
	}
	assert find_byte(msg, `z`) == none

	words := [u64(0), u64(7), u64(255)]
	defer {
		unsafe {
			words.free()
		}
	}
	assert popcount_words(words) == 11

	b_arr := [u8(0), u8(0x0f), u8(0xf0)]
	defer {
		unsafe {
			b_arr.free()
		}
	}
	assert popcount_bytes(b_arr) == 8
}

fn test_sum_f64_policies_and_modes() ! {
	empty := []f64{}
	defer {
		unsafe {
			empty.free()
		}
	}
	assert sum_f64(empty, .strict, .reject)! == 0.0
	assert sum_f64(empty, .approx, .propagate)! == 0.0

	if _ := sum_f64(empty, .unset, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := sum_f64(empty, .strict, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	nan_slice := [1.0, math.nan(), 2.0]
	defer {
		unsafe {
			nan_slice.free()
		}
	}
	if _ := sum_f64(nan_slice, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert math.is_nan(sum_f64(nan_slice, .strict, .propagate)!)

	ovf_slice := [1e308, 1e308]
	defer {
		unsafe {
			ovf_slice.free()
		}
	}
	if _ := sum_f64(ovf_slice, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert math.is_inf(sum_f64(ovf_slice, .strict, .propagate)!, 1)
}

fn test_sum_i64_policies() ! {
	empty := []i64{}
	defer {
		unsafe {
			empty.free()
		}
	}
	assert sum_i64(empty, .checked)! == 0
	if _ := sum_i64(empty, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	stepwise := [max_i64, i64(1), i64(-1)]
	defer {
		unsafe {
			stepwise.free()
		}
	}
	if _ := sum_i64(stepwise, .checked) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	assert sum_i64(stepwise, .saturating)! == max_i64 - 1
	assert sum_i64(stepwise, .wrapping)! == max_i64

	under := [min_i64, i64(-1), i64(1)]
	defer {
		unsafe {
			under.free()
		}
	}
	if _ := sum_i64(under, .checked) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	assert sum_i64(under, .saturating)! == min_i64 + 1
	assert sum_i64(under, .wrapping)! == min_i64
}

fn test_dot_f64_fma_and_errors() ! {
	a := [1.0, 1.0 + math.exp2(-27)]
	b := [-1.0, 1.0 - math.exp2(-27)]
	defer {
		unsafe {
			a.free()
			b.free()
		}
	}
	res := dot_f64(a, b, .strict, .reject)!
	assert math.f64_bits(res) == u64(0xbc90000000000000)

	short := [1.0]
	defer {
		unsafe {
			short.free()
		}
	}
	if _ := dot_f64(a, short, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}

	nan_a := [1.0, math.nan()]
	defer {
		unsafe {
			nan_a.free()
		}
	}
	if _ := dot_f64(nan_a, b, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
}

fn assert_f64_eq(a []f64, b [4]f64) {
	assert a.len == 4
	for i := 0; i < 4; i++ {
		assert a[i] == b[i]
	}
}

fn assert_f64_3_eq(a []f64, b [3]f64) {
	assert a.len == 3
	for i := 0; i < 3; i++ {
		assert a[i] == b[i]
	}
}

fn test_add_and_scale_into_aliasing_and_atomicity() ! {
	mut buf := [10.0, 20.0, 30.0, 40.0]
	other := [1.0, 2.0, 3.0, 4.0]
	defer {
		unsafe {
			buf.free()
			other.free()
		}
	}

	// forbid_overlap rejects in-place atomically
	if _ := add_into_f64(mut buf, buf, other, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert_f64_eq(buf, [10.0, 20.0, 30.0, 40.0]!)

	// allow_overlap rejects partial staggered overlap atomically
	mut out_stag := unsafe { buf[1..4] }
	in_a := unsafe { buf[0..3] }
	in_b := unsafe { other[0..3] }
	if _ := add_into_f64(mut out_stag, in_a, in_b, .allow_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert_f64_eq(buf, [10.0, 20.0, 30.0, 40.0]!)

	// allow_overlap permits identical-start in-place
	add_into_f64(mut buf, buf, other, .allow_overlap, .reject)!
	assert_f64_eq(buf, [11.0, 22.0, 33.0, 44.0]!)

	// error atomicity on NaN under .reject in-place
	bad := [1.0, 2.0, math.nan(), 4.0]
	defer {
		unsafe {
			bad.free()
		}
	}
	if _ := add_into_f64(mut buf, buf, bad, .allow_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert_f64_eq(buf, [11.0, 22.0, 33.0, 44.0]!)

	// scale_into_f64 error atomicity on non-finite factor and overflow
	if _ := scale_into_f64(mut buf, buf, math.inf(1), .allow_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert_f64_eq(buf, [11.0, 22.0, 33.0, 44.0]!)

	scale_into_f64(mut buf, buf, 2.0, .allow_overlap, .reject)!
	assert_f64_eq(buf, [22.0, 44.0, 66.0, 88.0]!)
}

fn test_view_entrypoints_and_empty_nil_views() ! {
	empty_f64 := unsafe { memory.unsafe_view_from_ptr[f64](unsafe { nil }, 0, 8)! }
	mut empty_mut := unsafe { memory.unsafe_mut_view_from_ptr[f64](unsafe { nil }, 0, 8)! }
	assert sum_view_f64(empty_f64, .strict, .reject)! == 0.0
	assert dot_view_f64(empty_f64, empty_f64, .strict, .reject)! == 0.0
	add_view_into_f64(mut empty_mut, empty_f64, empty_f64, .reject)!
	add_assign_view_f64(mut empty_mut, empty_f64, .reject)!
	scale_in_place_view_f64(mut empty_mut, 3.0, .reject)!

	empty_u8 := unsafe { memory.unsafe_view_from_ptr[u8](unsafe { nil }, 0, 1)! }
	idx0, found0 := find_byte_view(empty_u8, `a`)!
	assert idx0 == 0 && !found0

	// Invalid zero-value views fail closed
	invalid_v := memory.View[f64]{}
	if _ := sum_view_f64(invalid_v, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_view
		errors.destroy_error(err)
	}

	a_arr := [1.0, 2.0, 3.0]
	b_arr := [10.0, 20.0, 30.0]
	mut out_arr := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			a_arr.free()
			b_arr.free()
			out_arr.free()
		}
	}
	va := unsafe { memory.unsafe_view_from_ptr[f64](a_arr.data, a_arr.len, 8)! }
	vb := unsafe { memory.unsafe_view_from_ptr[f64](b_arr.data, b_arr.len, 8)! }
	mut vout := unsafe { memory.unsafe_mut_view_from_ptr[f64](out_arr.data, out_arr.len, 8)! }

	add_view_into_f64(mut vout, va, vb, .reject)!
	assert_f64_3_eq(out_arr, [11.0, 22.0, 33.0]!)
	assert sum_view_f64(va, .strict, .reject)! == 6.0
	assert dot_view_f64(va, vb, .strict, .reject)! == 140.0

	add_assign_view_f64(mut vout, va, .reject)!
	assert_f64_3_eq(out_arr, [12.0, 24.0, 36.0]!)

	scale_in_place_view_f64(mut vout, 0.5, .reject)!
	assert_f64_3_eq(out_arr, [6.0, 12.0, 18.0]!)

	// Overlapping MutView and View fails closed with err_overlap_denied
	mut v_overlap := unsafe { memory.unsafe_mut_view_from_ptr[f64](a_arr.data, a_arr.len, 8)! }
	if _ := add_view_into_f64(mut v_overlap, va, vb, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	if _ := add_assign_view_f64(mut v_overlap, va, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}

	hay := 'abc-xyz'.bytes()
	defer {
		unsafe {
			hay.free()
		}
	}
	vhay := unsafe { memory.unsafe_view_from_ptr[u8](hay.data, hay.len, 1)! }
	idx1, found1 := find_byte_view(vhay, `x`)!
	assert found1 && idx1 == 4
	idx2, found2 := find_byte_view(vhay, `q`)!
	assert !found2 && idx2 == 0
}

fn test_approx_dot_and_view_paths_plus_view_errors() ! {
	// Non-empty dot_f64 .approx, sum_view_f64 .approx, dot_view_f64 .approx (length >= 5 for 4-way + tail)
	a := [1.0, 2.0, 3.0, 4.0, 5.0]
	b := [2.0, 3.0, 4.0, 5.0, 6.0]
	mut out := [100.0, 200.0, 300.0, 400.0, 500.0]
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
		}
	}
	assert dot_f64(a, b, .approx, .reject)! == 70.0

	va := unsafe { memory.unsafe_view_from_ptr[f64](a.data, a.len, 8)! }
	vb := unsafe { memory.unsafe_view_from_ptr[f64](b.data, b.len, 8)! }
	mut vout := unsafe { memory.unsafe_mut_view_from_ptr[f64](out.data, out.len, 8)! }

	assert sum_view_f64(va, .approx, .reject)! == 15.0
	assert dot_view_f64(va, vb, .approx, .reject)! == 70.0

	// .unset policy on view entrypoints
	if _ := sum_view_f64(va, .unset, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := dot_view_f64(va, vb, .strict, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := add_view_into_f64(mut vout, va, vb, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := add_assign_view_f64(mut vout, va, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := scale_in_place_view_f64(mut vout, 2.0, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	// Length mismatch on view entrypoints (error-atomic)
	short_arr := [1.0, 2.0]
	defer {
		unsafe {
			short_arr.free()
		}
	}
	vshort := unsafe { memory.unsafe_view_from_ptr[f64](short_arr.data, short_arr.len, 8)! }
	if _ := dot_view_f64(va, vshort, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	if _ := add_view_into_f64(mut vout, va, vshort, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	if _ := add_assign_view_f64(mut vout, vshort, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	assert out[0] == 100.0 && out[1] == 200.0 && out[2] == 300.0 && out[3] == 400.0 && out[4] == 500.0

	// .reject NaN on view entrypoints (error-atomic)
	nan_arr := [1.0, 2.0, math.nan(), 4.0, 5.0]
	defer {
		unsafe {
			nan_arr.free()
		}
	}
	vnan := unsafe { memory.unsafe_view_from_ptr[f64](nan_arr.data, nan_arr.len, 8)! }
	if _ := sum_view_f64(vnan, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := dot_view_f64(va, vnan, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := add_view_into_f64(mut vout, va, vnan, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := add_assign_view_f64(mut vout, vnan, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := scale_in_place_view_f64(mut vout, math.nan(), .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert out[0] == 100.0 && out[1] == 200.0 && out[2] == 300.0 && out[3] == 400.0 && out[4] == 500.0

	// Staggered overlap on add_view_into_f64 and add_assign_view_f64 (error-atomic)
	mut vout_stag := unsafe { memory.unsafe_mut_view_from_ptr[f64](&out[1], 3, 8)! }
	vin_stag := unsafe { memory.unsafe_view_from_ptr[f64](&out[0], 3, 8)! }
	if _ := add_view_into_f64(mut vout_stag, vin_stag, vshort, .reject) {
		assert false
	} else {
		// Note: length mismatch is checked before overlap, so use equal-length staggered view
		errors.destroy_error(err)
	}
	vin_stag3 := unsafe { memory.unsafe_view_from_ptr[f64](&a[0], 3, 8)! }
	if _ := add_view_into_f64(mut vout_stag, vin_stag, vin_stag3, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	if _ := add_assign_view_f64(mut vout_stag, vin_stag, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert out[0] == 100.0 && out[1] == 200.0 && out[2] == 300.0 && out[3] == 400.0 && out[4] == 500.0
}
