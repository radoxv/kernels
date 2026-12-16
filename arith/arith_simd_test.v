module arith

import base.errors
import kernels.cpu
import math

fn arith_simd_test_tiers() []u64 {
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

fn test_arith_simd_equivalence_lengths_0_to_257_and_offsets() ! {
	if cpu.simd_compiled() {
		assert cpu.features().arch() == .amd64
	}
	tiers := arith_simd_test_tiers()
	defer {
		unsafe {
			tiers.free()
		}
	}
	mut seed := u64(0xfeedfacecafebeef)
	for n := 0; n <= 257; n++ {
		seed = check_arith_simd_length(n, tiers, seed)!
	}
	check_arith_simd_offsets(tiers)!
}

fn check_arith_simd_length(n int, tiers []u64, start_seed u64) !u64 {
	mut x := []f64{len: n}
	mut y_init := []f64{len: n}
	mut y_ref_s := []f64{len: n}
	mut y_ref_a := []f64{len: n}
	mut y_got := []f64{len: n}
	mut a := []f64{len: n}
	mut b := []f64{len: n}
	mut c := []f64{len: n}
	mut f_ref_s := []f64{len: n}
	mut f_ref_a := []f64{len: n}
	mut f_got := []f64{len: n}
	defer {
		unsafe {
			x.free()
			y_init.free()
			y_ref_s.free()
			y_ref_a.free()
			y_got.free()
			a.free()
			b.free()
			c.free()
			f_ref_s.free()
			f_ref_a.free()
			f_got.free()
		}
	}
	mut seed := start_seed
	a_scalar := 1.375
	for i := 0; i < n; i++ {
		seed = seed * u64(6364136223846793005) + u64(1442695040888963407)
		x[i] = f64(i64(seed >> 32)) * 1e-7
		seed = seed * u64(6364136223846793005) + u64(1442695040888963407)
		y_init[i] = f64(i64(seed >> 32)) * 1e-7
		y_ref_s[i] = y_init[i]
		y_ref_a[i] = y_init[i]
		a[i] = x[i]
		b[i] = y_init[i]
		c[i] = f64(i) * 0.125 - 2.0
	}
	axpy_into_with_mask(mut y_ref_s, a_scalar, x, .strict, .forbid_overlap, .reject,
		0)!
	axpy_into_with_mask(mut y_ref_a, a_scalar, x, .approx, .forbid_overlap, .reject,
		0)!
	fma_slice_into_with_mask(mut f_ref_s, a, b, c, .strict, .forbid_overlap, .reject,
		0)!
	fma_slice_into_with_mask(mut f_ref_a, a, b, c, .approx, .forbid_overlap, .reject,
		0)!

	for mask in tiers {
		for i := 0; i < n; i++ {
			y_got[i] = y_init[i]
		}
		axpy_into_with_mask(mut y_got, a_scalar, x, .strict, .forbid_overlap, .reject,
			mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(y_got[i]) == math.f64_bits(y_ref_s[i])
		}
		for i := 0; i < n; i++ {
			y_got[i] = y_init[i]
		}
		axpy_into_with_mask(mut y_got, a_scalar, x, .approx, .forbid_overlap, .reject,
			mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(y_got[i]) == math.f64_bits(y_ref_a[i])
		}

		fma_slice_into_with_mask(mut f_got, a, b, c, .strict, .forbid_overlap, .reject,
			mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(f_got[i]) == math.f64_bits(f_ref_s[i])
		}
		fma_slice_into_with_mask(mut f_got, a, b, c, .approx, .forbid_overlap, .reject,
			mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(f_got[i]) == math.f64_bits(f_ref_a[i])
		}
	}

	return seed
}

fn check_arith_simd_offsets(tiers []u64) ! {
	// Unaligned sub-slice offsets 0..7
	mut big_x := []f64{len: 40}
	mut big_y := []f64{len: 40}
	mut big_ref := []f64{len: 40}
	defer {
		unsafe {
			big_x.free()
			big_y.free()
			big_ref.free()
		}
	}
	for off := 0; off < 8; off++ {
		for i := 0; i < 40; i++ {
			big_x[i] = f64(i) * 0.5 + 1.0
			big_y[i] = f64(i) * 0.25 - 0.5
			big_ref[i] = big_y[i]
		}
		sx := unsafe { big_x[off..off + 19] }
		mut sy := unsafe { big_y[off..off + 19] }
		mut sref := unsafe { big_ref[off..off + 19] }
		axpy_into_with_mask(mut sref, 2.5, sx, .strict, .forbid_overlap, .reject, 0)!
		for mask in tiers {
			for i := 0; i < 19; i++ {
				sy[i] = f64(off + i) * 0.25 - 0.5
			}
			axpy_into_with_mask(mut sy, 2.5, sx, .strict, .forbid_overlap, .reject, mask)!
			for i := 0; i < 19; i++ {
				assert math.f64_bits(sy[i]) == math.f64_bits(sref[i])
			}
		}
	}
}

fn test_arith_simd_fma_cancellation_witness_all_lanes() ! {
	tiers := arith_simd_test_tiers()
	defer {
		unsafe {
			tiers.free()
		}
	}
	// Test witness in vector lane 0..3 (idx 1), vector lane 4..7 (idx 5), and tail lane 8..10 (idx 9)
	witness_indices := [1, 5, 9]
	defer {
		unsafe {
			witness_indices.free()
		}
	}
	for idx in witness_indices {
		check_arith_fma_witness(idx, tiers)!
	}
}

fn check_arith_fma_witness(idx int, tiers []u64) ! {
	w_a := 1.0 + math.exp2(-27)
	w_x := 1.0 - math.exp2(-27)
	w_y := -1.0
	strict_bits := u64(0xbc90000000000000)
	approx_bits := u64(0x0000000000000000)
	mut x := []f64{len: 11, init: 2.0}
	mut y := []f64{len: 11, init: 3.0}
	mut a := []f64{len: 11, init: 2.0}
	mut b := []f64{len: 11, init: 2.0}
	mut c := []f64{len: 11, init: 3.0}
	mut out := []f64{len: 11}
	defer {
		unsafe {
			x.free()
			y.free()
			a.free()
			b.free()
			c.free()
			out.free()
		}
	}
	x[idx] = w_x
	a[idx] = w_a
	b[idx] = w_x
	c[idx] = w_y

	for mask in tiers {
		for i := 0; i < 11; i++ {
			y[i] = 3.0
		}
		y[idx] = w_y
		axpy_into_with_mask(mut y, w_a, x, .strict, .forbid_overlap, .reject, mask)!
		assert math.f64_bits(y[idx]) == strict_bits

		for i := 0; i < 11; i++ {
			y[i] = 3.0
		}
		y[idx] = w_y
		axpy_into_with_mask(mut y, w_a, x, .approx, .forbid_overlap, .reject, mask)!
		assert math.f64_bits(y[idx]) == approx_bits

		fma_slice_into_with_mask(mut out, a, b, c, .strict, .forbid_overlap, .reject,
			mask)!
		assert math.f64_bits(out[idx]) == strict_bits

		fma_slice_into_with_mask(mut out, a, b, c, .approx, .forbid_overlap, .reject,
			mask)!
		assert math.f64_bits(out[idx]) == approx_bits
	}
}

fn test_arith_simd_last_lane_atomicity_and_aliasing() ! {
	tiers := arith_simd_test_tiers()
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
		mut x := []f64{len: n, init: 1.0}
		mut y := []f64{len: n, init: 5.0}
		mut snap := []f64{len: n, init: 5.0}
		mut out := []f64{len: n, init: 9.0}
		mut out_snap := []f64{len: n, init: 9.0}
		x[n - 1] = 1e308
		y[n - 1] = 1e308
		snap[n - 1] = 1e308
		for mask in tiers {
			if _ := axpy_into_with_mask(mut y, 2.0, x, .strict, .forbid_overlap, .reject,
				mask)
			{
				assert false
			} else {
				assert errors.code_of(err) == err_nan_or_inf
				errors.destroy_error(err)
			}
			for i := 0; i < n; i++ {
				assert math.f64_bits(y[i]) == math.f64_bits(snap[i])
			}
			if _ := axpy_into_with_mask(mut y, 2.0, x, .approx, .forbid_overlap, .reject,
				mask)
			{
				assert false
			} else {
				assert errors.code_of(err) == err_nan_or_inf
				errors.destroy_error(err)
			}
			for i := 0; i < n; i++ {
				assert math.f64_bits(y[i]) == math.f64_bits(snap[i])
			}
			if _ := fma_slice_into_with_mask(mut out, x, x, y, .strict, .forbid_overlap,
				.reject, mask)
			{
				assert false
			} else {
				assert errors.code_of(err) == err_nan_or_inf
				errors.destroy_error(err)
			}
			for i := 0; i < n; i++ {
				assert math.f64_bits(out[i]) == math.f64_bits(out_snap[i])
			}
		}
		unsafe {
			x.free()
			y.free()
			snap.free()
			out.free()
			out_snap.free()
		}
	}

	// Exact-start in-place aliasing across lengths 8..67
	for n := 8; n <= 67; n++ {
		check_arith_simd_aliasing(n, tiers)!
	}
}

fn check_arith_simd_aliasing(n int, tiers []u64) ! {
	mut out := []f64{len: n}
	mut b := []f64{len: n}
	mut c := []f64{len: n}
	mut ref_out := []f64{len: n}
	defer {
		unsafe {
			out.free()
			b.free()
			c.free()
			ref_out.free()
		}
	}
	for mask in tiers {
		for i := 0; i < n; i++ {
			out[i] = f64(i) * 0.5 + 1.0
			b[i] = f64(i) * 0.25 + 2.0
			c[i] = -0.5
			ref_out[i] = out[i]
		}
		axpy_into_with_mask(mut ref_out, 1.5, ref_out, .strict, .allow_overlap,
			.reject, 0)!
		axpy_into_with_mask(mut out, 1.5, out, .strict, .allow_overlap, .reject,
			mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(ref_out[i])
		}

		// out == a == b == c
		for i := 0; i < n; i++ {
			out[i] = f64(i) * 0.5 + 1.0
			ref_out[i] = out[i]
		}
		fma_slice_into_with_mask(mut ref_out, ref_out, ref_out, ref_out, .strict,
			.allow_overlap, .reject, 0)!
		fma_slice_into_with_mask(mut out, out, out, out, .strict, .allow_overlap,
			.reject, mask)!
		for i := 0; i < n; i++ {
			assert math.f64_bits(out[i]) == math.f64_bits(ref_out[i])
		}
	}
}

fn test_arith_simd_nonfinite_all_lanes() ! {
	tiers := arith_simd_test_tiers()
	bad_vals := [math.nan(), math.inf(1), math.inf(-1)]
	defer {
		unsafe {
			tiers.free()
			bad_vals.free()
		}
	}
	n := 15
	mut x := []f64{len: n, init: 1.0}
	mut y := []f64{len: n, init: 5.5}
	mut y_snap := []f64{len: n, init: 5.5}
	mut a := []f64{len: n, init: 1.0}
	mut b := []f64{len: n, init: 2.0}
	mut c := []f64{len: n, init: 3.0}
	mut out := []f64{len: n, init: 9.25}
	mut out_snap := []f64{len: n, init: 9.25}
	defer {
		unsafe {
			x.free()
			y.free()
			y_snap.free()
			a.free()
			b.free()
			c.free()
			out.free()
			out_snap.free()
		}
	}
	for bad_val in bad_vals {
		for idx := 0; idx < n; idx++ {
			for i := 0; i < n; i++ {
				x[i] = 1.0
				y[i] = 5.5
				a[i] = 1.0
				b[i] = 2.0
				c[i] = 3.0
				out[i] = 9.25
			}
			x[idx] = bad_val
			a[idx] = bad_val
			for mask in tiers {
				if _ := axpy_into_with_mask(mut y, 2.0, x, .strict, .forbid_overlap,
					.reject, mask)
				{
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
				for i := 0; i < n; i++ {
					assert math.f64_bits(y[i]) == math.f64_bits(y_snap[i])
				}
				if _ := axpy_into_with_mask(mut y, 2.0, x, .approx, .forbid_overlap,
					.reject, mask)
				{
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
				for i := 0; i < n; i++ {
					assert math.f64_bits(y[i]) == math.f64_bits(y_snap[i])
				}
				if _ := fma_slice_into_with_mask(mut out, a, b, c, .strict, .forbid_overlap,
					.reject, mask)
				{
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
				for i := 0; i < n; i++ {
					assert math.f64_bits(out[i]) == math.f64_bits(out_snap[i])
				}
				if _ := fma_slice_into_with_mask(mut out, a, b, c, .approx, .forbid_overlap,
					.reject, mask)
				{
					assert false
				} else {
					assert errors.code_of(err) == err_nan_or_inf
					errors.destroy_error(err)
				}
				for i := 0; i < n; i++ {
					assert math.f64_bits(out[i]) == math.f64_bits(out_snap[i])
				}
			}
		}
	}
}

fn test_arith_simd_product_overflow_cancellation_witness() ! {
	tiers := arith_simd_test_tiers()
	// Lane 0, lane 3, last vector lane (11), and scalar tail (13)
	witness_indices := [0, 3, 11, 13]
	defer {
		unsafe {
			tiers.free()
			witness_indices.free()
		}
	}
	n := 15
	mut x := []f64{len: n, init: 1.0}
	mut y := []f64{len: n, init: 4.0}
	mut y_snap := []f64{len: n, init: 4.0}
	mut a := []f64{len: n, init: 2.0}
	mut b := []f64{len: n, init: 1.0}
	mut c := []f64{len: n, init: 4.0}
	mut out := []f64{len: n, init: 12.5}
	mut out_snap := []f64{len: n, init: 12.5}
	defer {
		unsafe {
			x.free()
			y.free()
			y_snap.free()
			a.free()
			b.free()
			c.free()
			out.free()
			out_snap.free()
		}
	}
	for idx in witness_indices {
		for i := 0; i < n; i++ {
			x[i] = 1.0
			y[i] = 4.0
			y_snap[i] = 4.0
			a[i] = 2.0
			b[i] = 1.0
			c[i] = 4.0
		}
		x[idx] = math.max_f64
		y[idx] = -math.max_f64
		y_snap[idx] = -math.max_f64
		b[idx] = math.max_f64
		c[idx] = -math.max_f64

		for mask in tiers {
			// .approx + .reject MUST FAIL because 2.0 * max_f64 overflows to +Inf before subtracting max_f64
			for i := 0; i < n; i++ {
				y[i] = y_snap[i]
				out[i] = out_snap[i]
			}
			if _ := axpy_into_with_mask(mut y, 2.0, x, .approx, .forbid_overlap, .reject,
				mask)
			{
				assert false
			} else {
				assert errors.code_of(err) == err_nan_or_inf
				errors.destroy_error(err)
			}
			for i := 0; i < n; i++ {
				assert math.f64_bits(y[i]) == math.f64_bits(y_snap[i])
			}

			if _ := fma_slice_into_with_mask(mut out, a, b, c, .approx, .forbid_overlap,
				.reject, mask)
			{
				assert false
			} else {
				assert errors.code_of(err) == err_nan_or_inf
				errors.destroy_error(err)
			}
			for i := 0; i < n; i++ {
				assert math.f64_bits(out[i]) == math.f64_bits(out_snap[i])
			}

			// .strict + .reject MUST SUCCEED with exact single-rounding FMA result math.max_f64
			axpy_into_with_mask(mut y, 2.0, x, .strict, .forbid_overlap, .reject, mask)!
			assert math.f64_bits(y[idx]) == math.f64_bits(math.max_f64)

			fma_slice_into_with_mask(mut out, a, b, c, .strict, .forbid_overlap, .reject,
				mask)!
			assert math.f64_bits(out[idx]) == math.f64_bits(math.max_f64)
		}
	}
}

fn check_arith_bits_or_nan(got f64, want f64) {
	if math.is_nan(want) {
		assert math.is_nan(got)
	} else {
		assert math.f64_bits(got) == math.f64_bits(want)
	}
}

fn check_arith_propagate_len(n int, tiers []u64, specials [14]f64) ! {
	mut a := []f64{len: n}
	mut b := []f64{len: n}
	mut c := []f64{len: n}
	mut y_ref_s := []f64{len: n}
	mut y_ref_a := []f64{len: n}
	mut y_got := []f64{len: n}
	mut f_ref_s := []f64{len: n}
	mut f_ref_a := []f64{len: n}
	mut f_got := []f64{len: n}
	defer {
		unsafe {
			a.free()
			b.free()
			c.free()
			y_ref_s.free()
			y_ref_a.free()
			y_got.free()
			f_ref_s.free()
			f_ref_a.free()
			f_got.free()
		}
	}
	for i := 0; i < n; i++ {
		a[i] = specials[i % specials.len]
		b[i] = specials[(i + 3) % specials.len]
		c[i] = specials[(i + 7) % specials.len]
		y_ref_s[i] = c[i]
		y_ref_a[i] = c[i]
	}
	axpy_into_with_mask(mut y_ref_s, -0.0, b, .strict, .forbid_overlap, .propagate, 0)!
	axpy_into_with_mask(mut y_ref_a, -0.0, b, .approx, .forbid_overlap, .propagate, 0)!
	fma_slice_into_with_mask(mut f_ref_s, a, b, c, .strict, .forbid_overlap, .propagate,
		0)!
	fma_slice_into_with_mask(mut f_ref_a, a, b, c, .approx, .forbid_overlap, .propagate,
		0)!

	for mask in tiers {
		for i := 0; i < n; i++ {
			y_got[i] = c[i]
		}
		axpy_into_with_mask(mut y_got, -0.0, b, .strict, .forbid_overlap, .propagate, mask)!
		for i := 0; i < n; i++ {
			check_arith_bits_or_nan(y_got[i], y_ref_s[i])
		}
		for i := 0; i < n; i++ {
			y_got[i] = c[i]
		}
		axpy_into_with_mask(mut y_got, -0.0, b, .approx, .forbid_overlap, .propagate, mask)!
		for i := 0; i < n; i++ {
			check_arith_bits_or_nan(y_got[i], y_ref_a[i])
		}
		fma_slice_into_with_mask(mut f_got, a, b, c, .strict, .forbid_overlap, .propagate,
			mask)!
		for i := 0; i < n; i++ {
			check_arith_bits_or_nan(f_got[i], f_ref_s[i])
		}
		fma_slice_into_with_mask(mut f_got, a, b, c, .approx, .forbid_overlap, .propagate,
			mask)!
		for i := 0; i < n; i++ {
			check_arith_bits_or_nan(f_got[i], f_ref_a[i])
		}
	}
}

fn test_arith_simd_propagate_specials_subnormals_and_signed_zero() ! {
	tiers := arith_simd_test_tiers()
	defer {
		unsafe {
			tiers.free()
		}
	}
	specials := [0.0, -0.0, 5e-324, -5e-324, 2.225073858507201e-308, -2.225073858507201e-308, 0.5,
		-0.5, 1.0, -1.0, 1e308, math.inf(1), math.inf(-1), math.nan()]!
	lens := [1, 2, 3, 9, 11, 15]!
	for n in lens {
		check_arith_propagate_len(n, tiers, specials)!
	}

	// Subnormal FMA-vs-unfused witness in both vector lanes (0..7) and tail (8..10):
	// min_subnormal * 0.5 + min_subnormal:
	// - .strict (single-rounded FMA): 1.5 * 5e-324 rounds ties-to-even to 2 * 5e-324 (bits = 2)
	// - .approx (unfused): (5e-324 * 0.5) underflows ties-to-even to 0.0, 0.0 + 5e-324 = 5e-324 (bits = 1)
	mut sub_a := []f64{len: 11, init: 5e-324}
	mut sub_b := []f64{len: 11, init: 0.5}
	mut sub_c := []f64{len: 11, init: 5e-324}
	mut sub_y := []f64{len: 11, init: 5e-324}
	mut sub_out := []f64{len: 11}
	defer {
		unsafe {
			sub_a.free()
			sub_b.free()
			sub_c.free()
			sub_y.free()
			sub_out.free()
		}
	}
	for mask in tiers {
		for i := 0; i < 11; i++ {
			sub_y[i] = 5e-324
		}
		axpy_into_with_mask(mut sub_y, 0.5, sub_a, .strict, .forbid_overlap, .reject, mask)!
		for i := 0; i < 11; i++ {
			assert math.f64_bits(sub_y[i]) == u64(2)
		}
		for i := 0; i < 11; i++ {
			sub_y[i] = 5e-324
		}
		axpy_into_with_mask(mut sub_y, 0.5, sub_a, .approx, .forbid_overlap, .reject, mask)!
		for i := 0; i < 11; i++ {
			assert math.f64_bits(sub_y[i]) == u64(1)
		}
		fma_slice_into_with_mask(mut sub_out, sub_a, sub_b, sub_c, .strict, .forbid_overlap,
			.reject, mask)!
		for i := 0; i < 11; i++ {
			assert math.f64_bits(sub_out[i]) == u64(2)
		}
		fma_slice_into_with_mask(mut sub_out, sub_a, sub_b, sub_c, .approx, .forbid_overlap,
			.reject, mask)!
		for i := 0; i < 11; i++ {
			assert math.f64_bits(sub_out[i]) == u64(1)
		}
	}
}
