// Module arith implements the V6 kernels.math numeric slice kernel surface:
// FMA/AXPY, Granlund-Montgomery FastDivider32/FastDivider64, reciprocal + Newton-Raphson,
// and checked/strict inclusive prefix scans. Named arith to avoid V 0.5.3 vlib/math shadowing.
// All operations perform 0 heap allocations.
module arith

import base.errors
import kernels
import kernels.cpu
import kernels.numeric
import math
import math.bits as mbits
import memory

#include "@VMODROOT/arith/arith_simd.h"

fn C.kernels_arith_simd_axpy_strict_preflight_avx2_fma(y &f64, a f64, x &f64, n u64) u32
fn C.kernels_arith_simd_axpy_strict_avx2_fma(y &f64, a f64, x &f64, n u64)
fn C.kernels_arith_simd_axpy_approx_preflight_avx2(y &f64, a f64, x &f64, n u64) u32
fn C.kernels_arith_simd_axpy_approx_avx2(y &f64, a f64, x &f64, n u64)
fn C.kernels_arith_simd_fma_slice_strict_preflight_avx2_fma(a &f64, b &f64, c &f64, n u64) u32
fn C.kernels_arith_simd_fma_slice_strict_avx2_fma(out &f64, a &f64, b &f64, c &f64, n u64)
fn C.kernels_arith_simd_fma_slice_approx_preflight_avx2(a &f64, b &f64, c &f64, n u64) u32
fn C.kernels_arith_simd_fma_slice_approx_avx2(out &f64, a &f64, b &f64, c &f64, n u64)

const simd_mask_avx_avx2 = cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
const simd_mask_avx_avx2_fma = cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.fma)

// Local stable error codes for module kernels.arith (20400..20499).
pub const err_invalid_policy = 20401
pub const err_length_mismatch = 20402
pub const err_overlap_denied = 20403
pub const err_nan_or_inf = 20404
pub const err_zero_divisor = 20405
pub const err_overflow = 20406
pub const err_uninitialized = 20407

fn check_span_overlap(out_data voidptr, out_len int, src_data voidptr, src_len int, elem_size u64, policy memory.AliasPolicy) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out_len <= 0 || src_len <= 0 {
		return
	}
	out_start := u64(out_data)
	src_start := u64(src_data)
	out_end := out_start + u64(out_len) * elem_size
	src_end := src_start + u64(src_len) * elem_size
	overlaps := out_start < src_end && src_start < out_end
	if !overlaps {
		return
	}
	if policy == .forbid_overlap || out_start != src_start {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping slices denied by policy')
	}
}

@[noinline]
fn mul_f64_unfused(a f64, b f64) f64 {
	return a * b
}

// axpy_into computes y[i] = a * x[i] + y[i] with explicit FpMode, AliasPolicy, NanPolicy, and error atomicity.
pub fn axpy_into(mut y []f64, a f64, x []f64, mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	axpy_into_with_mask(mut y, a, x, mode, alias_policy, nan_policy, cpu.host_dispatch_mask())!
}

fn axpy_into_with_mask(mut y []f64, a f64, x []f64, mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy, mask u64) ! {
	if mode == .unset || alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
	}
	if y.len != x.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_span_overlap(y.data, y.len, x.data, x.len, u64(sizeof(f64)), alias_policy)!
	if nan_policy == .reject && !math.is_finite(a) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite scalar a under reject policy')
	}
	if y.len == 0 {
		return
	}
	use_strict_simd := mode == .strict && y.len >= 8
		&& (mask & simd_mask_avx_avx2_fma) == simd_mask_avx_avx2_fma
	use_approx_simd := mode == .approx && y.len >= 8
		&& (mask & simd_mask_avx_avx2) == simd_mask_avx_avx2
	if nan_policy == .reject {
		if use_strict_simd {
			if unsafe { C.kernels_arith_simd_axpy_strict_preflight_avx2_fma(&y[0], a, &x[0], u64(y.len)) } == 0 {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		} else if use_approx_simd {
			if unsafe { C.kernels_arith_simd_axpy_approx_preflight_avx2(&y[0], a, &x[0], u64(y.len)) } == 0 {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		} else {
			for i := 0; i < y.len; i++ {
				xi := x[i]
				yi := y[i]
				if !math.is_finite(xi) || !math.is_finite(yi) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
				val := if mode == .strict {
					math.fma(a, xi, yi)
				} else {
					mul_f64_unfused(a, xi) + yi
				}
				if !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite result under reject policy')
				}
			}
		}
	}
	if use_strict_simd {
		unsafe {
			C.kernels_arith_simd_axpy_strict_avx2_fma(&y[0], a, &x[0], u64(y.len))
		}
	} else if use_approx_simd {
		unsafe {
			C.kernels_arith_simd_axpy_approx_avx2(&y[0], a, &x[0], u64(y.len))
		}
	} else if mode == .strict {
		for i := 0; i < y.len; i++ {
			y[i] = math.fma(a, x[i], y[i])
		}
	} else {
		for i := 0; i < y.len; i++ {
			y[i] = mul_f64_unfused(a, x[i]) + y[i]
		}
	}
}

// fma_slice_into computes out[i] = a[i] * b[i] + c[i] with explicit FpMode, AliasPolicy, NanPolicy, and error atomicity.
pub fn fma_slice_into(mut out []f64, a []f64, b []f64, c []f64, mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	fma_slice_into_with_mask(mut out, a, b, c, mode, alias_policy, nan_policy, cpu.host_dispatch_mask())!
}

fn fma_slice_into_with_mask(mut out []f64, a []f64, b []f64, c []f64, mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy, mask u64) ! {
	if mode == .unset || alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
	}
	if out.len != a.len || a.len != b.len || b.len != c.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	elem := u64(sizeof(f64))
	check_span_overlap(out.data, out.len, a.data, a.len, elem, alias_policy)!
	check_span_overlap(out.data, out.len, b.data, b.len, elem, alias_policy)!
	check_span_overlap(out.data, out.len, c.data, c.len, elem, alias_policy)!
	if out.len == 0 {
		return
	}
	use_strict_simd := mode == .strict && out.len >= 8
		&& (mask & simd_mask_avx_avx2_fma) == simd_mask_avx_avx2_fma
	use_approx_simd := mode == .approx && out.len >= 8
		&& (mask & simd_mask_avx_avx2) == simd_mask_avx_avx2
	if nan_policy == .reject {
		if use_strict_simd {
			if C.kernels_arith_simd_fma_slice_strict_preflight_avx2_fma(&a[0], &b[0], &c[0], u64(out.len)) == 0 {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		} else if use_approx_simd {
			if C.kernels_arith_simd_fma_slice_approx_preflight_avx2(&a[0], &b[0], &c[0], u64(out.len)) == 0 {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		} else {
			for i := 0; i < out.len; i++ {
				ai := a[i]
				bi := b[i]
				ci := c[i]
				if !math.is_finite(ai) || !math.is_finite(bi) || !math.is_finite(ci) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
				val := if mode == .strict {
					math.fma(ai, bi, ci)
				} else {
					mul_f64_unfused(ai, bi) + ci
				}
				if !math.is_finite(val) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite result under reject policy')
				}
			}
		}
	}
	if use_strict_simd {
		unsafe {
			C.kernels_arith_simd_fma_slice_strict_avx2_fma(&out[0], &a[0], &b[0], &c[0], u64(out.len))
		}
	} else if use_approx_simd {
		unsafe {
			C.kernels_arith_simd_fma_slice_approx_avx2(&out[0], &a[0], &b[0], &c[0], u64(out.len))
		}
	} else if mode == .strict {
		for i := 0; i < out.len; i++ {
			out[i] = math.fma(a[i], b[i], c[i])
		}
	} else {
		for i := 0; i < out.len; i++ {
			out[i] = mul_f64_unfused(a[i], b[i]) + c[i]
		}
	}
}

// FastDivider32 performs exact Granlund-Montgomery unsigned 32-bit division by a non-zero divisor.
// Zero value FastDivider32{} is invalid (is_valid() == false) and fails closed.
pub struct FastDivider32 {
	div      u32
	mul      u64
	shift    u8
	add_flag bool
	is_pow2  bool
	valid    bool
}

// new_fast_divider_u32 precomputes exact division constants for divisor > 0.
pub fn new_fast_divider_u32(divisor u32) !FastDivider32 {
	if divisor == 0 {
		return errors.new_literal(err_zero_divisor, .invalid_input, 'divisor must be > 0')
	}
	if divisor == 1 {
		return FastDivider32{
			div:     1
			is_pow2: true
			valid:   true
		}
	}
	if (divisor & (divisor - 1)) == 0 {
		return FastDivider32{
			div:     divisor
			shift:   u8(mbits.trailing_zeros_32(divisor))
			is_pow2: true
			valid:   true
		}
	}
	l := 32 - mbits.leading_zeros_32(divisor - 1)
	hi := (u64(1) << u64(l)) - u64(divisor)
	m := ((hi << 32) / u64(divisor)) + 1
	return FastDivider32{
		div:      divisor
		mul:      m
		shift:    u8(l - 1)
		add_flag: true
		is_pow2:  false
		valid:    true
	}
}

// is_valid reports whether d was constructed via new_fast_divider_u32.
pub fn (d FastDivider32) is_valid() bool {
	return d.valid && d.div > 0
}

// divisor returns the configured non-zero divisor (0 on zero value).
pub fn (d FastDivider32) divisor() u32 {
	return d.div
}

fn (d FastDivider32) divide_unchecked(n u32) u32 {
	if d.is_pow2 {
		return n >> d.shift
	}
	t1 := (d.mul * u64(n)) >> 32
	return u32((t1 + ((u64(n) - t1) >> 1)) >> d.shift)
}

// divide computes exact n / d.divisor().
pub fn (d FastDivider32) divide(n u32) !u32 {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized divider')
	}
	return d.divide_unchecked(n)
}

// mod computes exact n % d.divisor().
pub fn (d FastDivider32) mod(n u32) !u32 {
	q := d.divide(n)!
	return n - q * d.div
}

// div_mod computes exact (n / d.divisor(), n % d.divisor()).
pub fn (d FastDivider32) div_mod(n u32) !(u32, u32) {
	q := d.divide(n)!
	return q, n - q * d.div
}

// divide_slice_into writes input[i] / d.divisor() into out with explicit AliasPolicy and error atomicity.
pub fn (d FastDivider32) divide_slice_into(mut out []u32, input []u32, alias_policy memory.AliasPolicy) ! {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized divider')
	}
	if alias_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != input.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_span_overlap(out.data, out.len, input.data, input.len, u64(sizeof(u32)), alias_policy)!
	for i := 0; i < input.len; i++ {
		out[i] = d.divide_unchecked(input[i])
	}
}

// FastDivider64 performs exact Granlund-Montgomery unsigned 64-bit division by a non-zero divisor.
// Zero value FastDivider64{} is invalid (is_valid() == false) and fails closed.
pub struct FastDivider64 {
	div      u64
	mul      u64
	shift    u8
	add_flag bool
	is_pow2  bool
	valid    bool
}

// new_fast_divider_u64 precomputes exact 64-bit division constants for divisor > 0.
pub fn new_fast_divider_u64(divisor u64) !FastDivider64 {
	if divisor == 0 {
		return errors.new_literal(err_zero_divisor, .invalid_input, 'divisor must be > 0')
	}
	if divisor == 1 {
		return FastDivider64{
			div:     1
			is_pow2: true
			valid:   true
		}
	}
	if (divisor & (divisor - 1)) == 0 {
		return FastDivider64{
			div:     divisor
			shift:   u8(mbits.trailing_zeros_64(divisor))
			is_pow2: true
			valid:   true
		}
	}
	l := 64 - mbits.leading_zeros_64(divisor - 1)
	hi := if l == 64 { u64(0) - divisor } else { (u64(1) << u64(l)) - divisor }
	if hi >= divisor {
		return errors.new_literal(err_overflow, .internal, 'fast divider quotient overflow')
	}
	q, _ := mbits.div_64(hi, 0, divisor)
	return FastDivider64{
		div:      divisor
		mul:      q + 1
		shift:    u8(l - 1)
		add_flag: true
		is_pow2:  false
		valid:    true
	}
}

// is_valid reports whether d was constructed via new_fast_divider_u64.
pub fn (d FastDivider64) is_valid() bool {
	return d.valid && d.div > 0
}

// divisor returns the configured non-zero divisor (0 on zero value).
pub fn (d FastDivider64) divisor() u64 {
	return d.div
}

fn (d FastDivider64) divide_unchecked(n u64) u64 {
	if d.is_pow2 {
		return n >> d.shift
	}
	t1, _ := mbits.mul_64(d.mul, n)
	return (t1 + ((n - t1) >> 1)) >> d.shift
}

// divide computes exact n / d.divisor().
pub fn (d FastDivider64) divide(n u64) !u64 {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized divider')
	}
	return d.divide_unchecked(n)
}

// mod computes exact n % d.divisor().
pub fn (d FastDivider64) mod(n u64) !u64 {
	q := d.divide(n)!
	return n - q * d.div
}

// div_mod computes exact (n / d.divisor(), n % d.divisor()).
pub fn (d FastDivider64) div_mod(n u64) !(u64, u64) {
	q := d.divide(n)!
	return q, n - q * d.div
}

// divide_slice_into writes input[i] / d.divisor() into out with explicit AliasPolicy and error atomicity.
pub fn (d FastDivider64) divide_slice_into(mut out []u64, input []u64, alias_policy memory.AliasPolicy) ! {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized divider')
	}
	if alias_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != input.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_span_overlap(out.data, out.len, input.data, input.len, u64(sizeof(u64)), alias_policy)!
	for i := 0; i < input.len; i++ {
		out[i] = d.divide_unchecked(input[i])
	}
}

// reciprocal_into computes out[i] = 1.0 / x[i] (.strict IEEE or .approx Newton-Raphson with <= 2 ULP bound).
// Error-atomic on invalid policy, length mismatch, disallowed overlap, or .reject non-finite/zero.
pub fn reciprocal_into(mut out []f64, x []f64, mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	if mode == .unset || alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
	}
	if out.len != x.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_span_overlap(out.data, out.len, x.data, x.len, u64(sizeof(f64)), alias_policy)!
	if nan_policy == .reject {
		for v in x {
			if !math.is_finite(v) || v == 0.0 || !math.is_finite(1.0 / v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite or zero reciprocal under reject policy')
			}
		}
	}
	if x.len == 0 {
		return
	}
	if mode == .strict {
		for i := 0; i < x.len; i++ {
			out[i] = 1.0 / x[i]
		}
		return
	}
	for i := 0; i < x.len; i++ {
		v := x[i]
		if !math.is_finite(v) || v == 0.0 {
			out[i] = 1.0 / v
			continue
		}
		ax := math.abs(v)
		if ax >= 1e-35 && ax <= 1e35 {
			mut r := f64(f32(1.0) / f32(v))
			r = r * math.fma(-v, r, 2.0)
			r = r * math.fma(-v, r, 2.0)
			out[i] = r
		} else {
			out[i] = 1.0 / v
		}
	}
}

// prefix_sum_i64_into computes inclusive prefix sum out[i] = sum(x[0..i+1]) with explicit OverflowPolicy and error atomicity.
pub fn prefix_sum_i64_into(mut out []i64, x []i64, overflow kernels.OverflowPolicy, alias_policy memory.AliasPolicy) ! {
	if overflow == .unset || alias_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
	}
	if out.len != x.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_span_overlap(out.data, out.len, x.data, x.len, u64(sizeof(i64)), alias_policy)!
	if x.len == 0 {
		return
	}
	match overflow {
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
		}
		.checked {
			mut acc := i64(0)
			for v in x {
				if v > 0 && acc > max_i64 - v {
					return errors.new_literal(err_overflow, .invalid_input, 'signed i64 prefix sum overflow')
				}
				if v < 0 && acc < min_i64 - v {
					return errors.new_literal(err_overflow, .invalid_input, 'signed i64 prefix sum underflow')
				}
				acc += v
			}
			mut run := i64(0)
			for i := 0; i < x.len; i++ {
				run += x[i]
				out[i] = run
			}
		}
		.saturating {
			mut acc := i64(0)
			for i := 0; i < x.len; i++ {
				v := x[i]
				if v > 0 && acc > max_i64 - v {
					acc = max_i64
				} else if v < 0 && acc < min_i64 - v {
					acc = min_i64
				} else {
					acc += v
				}
				out[i] = acc
			}
		}
		.wrapping {
			mut uacc := u64(0)
			for i := 0; i < x.len; i++ {
				uacc += u64(x[i])
				out[i] = i64(uacc)
			}
		}
	}
}

// prefix_sum_u64_into computes inclusive unsigned prefix sum out[i] = sum(x[0..i+1]) with explicit OverflowPolicy and error atomicity.
pub fn prefix_sum_u64_into(mut out []u64, x []u64, overflow kernels.OverflowPolicy, alias_policy memory.AliasPolicy) ! {
	if overflow == .unset || alias_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
	}
	if out.len != x.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_span_overlap(out.data, out.len, x.data, x.len, u64(sizeof(u64)), alias_policy)!
	if x.len == 0 {
		return
	}
	match overflow {
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
		}
		.checked {
			mut acc := u64(0)
			for v in x {
				if acc > max_u64 - v {
					return errors.new_literal(err_overflow, .invalid_input, 'unsigned u64 prefix sum overflow')
				}
				acc += v
			}
			mut run := u64(0)
			for i := 0; i < x.len; i++ {
				run += x[i]
				out[i] = run
			}
		}
		.saturating {
			mut acc := u64(0)
			for i := 0; i < x.len; i++ {
				v := x[i]
				if acc > max_u64 - v {
					acc = max_u64
				} else {
					acc += v
				}
				out[i] = acc
			}
		}
		.wrapping {
			mut acc := u64(0)
			for i := 0; i < x.len; i++ {
				acc += x[i]
				out[i] = acc
			}
		}
	}
}

// prefix_sum_f64_into computes deterministic left-to-right IEEE-754 inclusive prefix sum.
// The final element is bit-identical to kernels.sum_f64(x, .strict, nan_policy).
pub fn prefix_sum_f64_into(mut out []f64, x []f64, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	if alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
	}
	if out.len != x.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_span_overlap(out.data, out.len, x.data, x.len, u64(sizeof(f64)), alias_policy)!
	if x.len == 0 {
		return
	}
	if nan_policy == .reject {
		mut pre_acc := 0.0
		for v in x {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
			pre_acc += v
			if !math.is_finite(pre_acc) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite prefix sum under reject policy')
			}
		}
	}
	mut acc := 0.0
	for i := 0; i < x.len; i++ {
		acc += x[i]
		out[i] = acc
	}
}

// prefix_sum_compensated_f64_into computes Neumaier-compensated inclusive prefix sum with error atomicity.
pub fn prefix_sum_compensated_f64_into(mut out []f64, x []f64, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	if alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
	}
	if out.len != x.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_span_overlap(out.data, out.len, x.data, x.len, u64(sizeof(f64)), alias_policy)!
	if x.len == 0 {
		return
	}
	if nan_policy == .reject {
		mut sum_val := 0.0
		mut comp := 0.0
		for v in x {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
			t := sum_val + v
			if !math.is_finite(t) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite prefix sum under reject policy')
			}
			if math.abs(sum_val) >= math.abs(v) {
				comp += (sum_val - t) + v
			} else {
				comp += (v - t) + sum_val
			}
			if !math.is_finite(t + comp) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite prefix sum under reject policy')
			}
			sum_val = t
		}
	}
	mut acc := numeric.new_accumulator(nan_policy)!
	for i := 0; i < x.len; i++ {
		acc.add(x[i])!
		out[i] = acc.sum()!
	}
}
