// Module kernels is the root Level-3 computational kernels module of the radoxv V6 ecosystem.
// External runtime dependencies: exclusively radoxv/base (base.errors) and radoxv/memory (memory).
// Provides shared fail-closed numeric/overflow/NaN policies, slice and memory.View kernels,
// and delegated byte/bit entrypoints backed by exact scalar reference paths.
module kernels

import base.errors
import kernels.bits
import kernels.bytes
import kernels.cpu
import math
import memory

// version is the current library release version matching v.mod.
pub const version = '0.1.0'

// Local stable error codes for root module kernels (20000..20099).
pub const err_invalid_policy = 20001
pub const err_length_mismatch = 20002
pub const err_nan_or_inf = 20003
pub const err_overflow = 20004
pub const err_overlap_denied = 20005
pub const err_invalid_view = 20006

// FpMode selects floating-point evaluation policy. Zero value .unset fails closed.
pub enum FpMode {
	unset
	strict
	approx
}

// OverflowPolicy selects integer overflow policy. Zero value .unset fails closed.
pub enum OverflowPolicy {
	unset
	checked
	saturating
	wrapping
}

// NanPolicy selects non-finite (NaN / +-Inf) handling policy. Zero value .unset fails closed.
pub enum NanPolicy {
	unset
	propagate
	reject
}

// KernelBackend identifies the active portable execution backend selected from cpu.Features.
pub enum KernelBackend {
	scalar
	swar
}

// active_backend deterministically selects the portable backend for features (0 heap allocs).
pub fn active_backend(features cpu.Features) KernelBackend {
	if features.pointer_bits() == 64 && features.is_little_endian() {
		return .swar
	}
	return .scalar
}

fn check_f64_slice_overlap(out []f64, src []f64, policy memory.AliasPolicy) ! {
	if out.len == 0 || src.len == 0 {
		return
	}
	out_start := u64(out.data)
	src_start := u64(src.data)
	out_end := out_start + u64(out.len) * u64(sizeof(f64))
	src_end := src_start + u64(src.len) * u64(sizeof(f64))
	overlaps := out_start < src_end && src_start < out_end
	if !overlaps {
		return
	}
	if policy == .forbid_overlap || out_start != src_start {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping slices denied by policy')
	}
}

fn check_f64_view_disjoint(out memory.MutView[f64], src memory.View[f64]) ! {
	if out.len() == 0 || src.len() == 0 {
		return
	}
	out_start := out.address()!
	src_start := src.address()!
	out_end := out_start + u64(out.len()) * u64(sizeof(f64))
	src_end := src_start + u64(src.len()) * u64(sizeof(f64))
	if out_start < src_end && src_start < out_end {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping memory views denied')
	}
}

// sum_f64 reduces values under explicit FpMode and NanPolicy (0 heap allocations).
pub fn sum_f64(values []f64, mode FpMode, nan_policy NanPolicy) !f64 {
	if mode == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode or nan_policy')
	}
	if nan_policy == .reject {
		for v in values {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	if values.len == 0 {
		return 0.0
	}
	mut acc := 0.0
	if mode == .strict {
		for v in values {
			acc += v
		}
	} else {
		mut a0 := 0.0
		mut a1 := 0.0
		mut a2 := 0.0
		mut a3 := 0.0
		mut i := 0
		for i + 4 <= values.len {
			a0 += values[i]
			a1 += values[i + 1]
			a2 += values[i + 2]
			a3 += values[i + 3]
			i += 4
		}
		mut tail := 0.0
		for i < values.len {
			tail += values[i]
			i++
		}
		acc = ((a0 + a1) + (a2 + a3)) + tail
	}
	if nan_policy == .reject && !math.is_finite(acc) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sum under reject policy')
	}
	return acc
}

// sum_i64 reduces signed 64-bit integers under explicit OverflowPolicy (0 heap allocations).
pub fn sum_i64(values []i64, overflow OverflowPolicy) !i64 {
	if overflow == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
	}
	match overflow {
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
		}
		.checked {
			mut acc := i64(0)
			for v in values {
				if v > 0 && acc > max_i64 - v {
					return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum overflow')
				}
				if v < 0 && acc < min_i64 - v {
					return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum underflow')
				}
				acc += v
			}
			return acc
		}
		.saturating {
			mut acc := i64(0)
			for v in values {
				if v > 0 && acc > max_i64 - v {
					acc = max_i64
				} else if v < 0 && acc < min_i64 - v {
					acc = min_i64
				} else {
					acc += v
				}
			}
			return acc
		}
		.wrapping {
			mut uacc := u64(0)
			for v in values {
				uacc += u64(v)
			}
			return i64(uacc)
		}
	}
}

// dot_f64 computes the inner product of equal-length slices under explicit FpMode and NanPolicy.
pub fn dot_f64(a []f64, b []f64, mode FpMode, nan_policy NanPolicy) !f64 {
	if mode == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode or nan_policy')
	}
	if a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	if nan_policy == .reject {
		for i := 0; i < a.len; i++ {
			if !math.is_finite(a[i]) || !math.is_finite(b[i]) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	if a.len == 0 {
		return 0.0
	}
	mut acc := 0.0
	if mode == .strict {
		for i := 0; i < a.len; i++ {
			acc = math.fma(a[i], b[i], acc)
		}
	} else {
		mut a0 := 0.0
		mut a1 := 0.0
		mut a2 := 0.0
		mut a3 := 0.0
		mut i := 0
		for i + 4 <= a.len {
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
		acc = ((a0 + a1) + (a2 + a3)) + tail
	}
	if nan_policy == .reject && !math.is_finite(acc) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dot product under reject policy')
	}
	return acc
}

// add_into_f64 computes out[i] = a[i] + b[i] with explicit aliasing, NaN policy, and error atomicity.
// Under .allow_overlap, only disjoint or identical-start in-place spans are permitted; partial staggered overlap fails closed.
pub fn add_into_f64(mut out []f64, a []f64, b []f64, alias_policy memory.AliasPolicy, nan_policy NanPolicy) ! {
	if alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias_policy or nan_policy')
	}
	if a.len != b.len || out.len != a.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_f64_slice_overlap(out, a, alias_policy)!
	check_f64_slice_overlap(out, b, alias_policy)!
	if nan_policy == .reject {
		for i := 0; i < a.len; i++ {
			if !math.is_finite(a[i]) || !math.is_finite(b[i]) || !math.is_finite(a[i] + b[i]) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		}
	}
	for i := 0; i < a.len; i++ {
		out[i] = a[i] + b[i]
	}
}

// scale_into_f64 computes out[i] = a[i] * factor with explicit aliasing, NaN policy, and error atomicity.
pub fn scale_into_f64(mut out []f64, a []f64, factor f64, alias_policy memory.AliasPolicy, nan_policy NanPolicy) ! {
	if alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias_policy or nan_policy')
	}
	if out.len != a.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_f64_slice_overlap(out, a, alias_policy)!
	if nan_policy == .reject {
		if !math.is_finite(factor) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite factor under reject policy')
		}
		for i := 0; i < a.len; i++ {
			if !math.is_finite(a[i]) || !math.is_finite(a[i] * factor) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		}
	}
	for i := 0; i < a.len; i++ {
		out[i] = a[i] * factor
	}
}

// find_byte searches buf for needle using kernels.bytes.find (zero overread).
pub fn find_byte(buf []u8, needle u8) ?int {
	return bytes.find(buf, needle)
}

// popcount_words counts all set bits across words using kernels.bits.popcount_u64_slice.
pub fn popcount_words(words []u64) u64 {
	return bits.popcount_u64_slice(words)
}

// popcount_bytes counts all set bits across buf using kernels.bits.popcount_bytes.
pub fn popcount_bytes(buf []u8) u64 {
	return bits.popcount_bytes(buf)
}

// sum_view_f64 reduces a validated memory.View[f64] with zero copies.
pub fn sum_view_f64(view memory.View[f64], mode FpMode, nan_policy NanPolicy) !f64 {
	if mode == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode or nan_policy')
	}
	if !view.is_valid() {
		return errors.new_literal(err_invalid_view, .invalid_input, 'invalid memory view')
	}
	n := view.len()
	if n == 0 {
		return 0.0
	}
	ptr := unsafe { &f64(view.raw_ptr()) }
	if nan_policy == .reject {
		for i := 0; i < n; i++ {
			if !math.is_finite(unsafe { ptr[i] }) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	mut acc := 0.0
	if mode == .strict {
		for i := 0; i < n; i++ {
			acc += unsafe { ptr[i] }
		}
	} else {
		mut a0 := 0.0
		mut a1 := 0.0
		mut a2 := 0.0
		mut a3 := 0.0
		mut i := 0
		for i + 4 <= n {
			a0 += unsafe { ptr[i] }
			a1 += unsafe { ptr[i + 1] }
			a2 += unsafe { ptr[i + 2] }
			a3 += unsafe { ptr[i + 3] }
			i += 4
		}
		mut tail := 0.0
		for i < n {
			tail += unsafe { ptr[i] }
			i++
		}
		acc = ((a0 + a1) + (a2 + a3)) + tail
	}
	if nan_policy == .reject && !math.is_finite(acc) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sum under reject policy')
	}
	return acc
}

// dot_view_f64 computes the inner product of two validated memory.View[f64] slices with zero copies.
pub fn dot_view_f64(a memory.View[f64], b memory.View[f64], mode FpMode, nan_policy NanPolicy) !f64 {
	if mode == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode or nan_policy')
	}
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_invalid_view, .invalid_input, 'invalid memory view')
	}
	n := a.len()
	if n != b.len() {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'view length mismatch')
	}
	if n == 0 {
		return 0.0
	}
	pa := unsafe { &f64(a.raw_ptr()) }
	pb := unsafe { &f64(b.raw_ptr()) }
	if nan_policy == .reject {
		for i := 0; i < n; i++ {
			if !math.is_finite(unsafe { pa[i] }) || !math.is_finite(unsafe { pb[i] }) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	mut acc := 0.0
	if mode == .strict {
		for i := 0; i < n; i++ {
			acc = math.fma(unsafe { pa[i] }, unsafe { pb[i] }, acc)
		}
	} else {
		mut a0 := 0.0
		mut a1 := 0.0
		mut a2 := 0.0
		mut a3 := 0.0
		mut i := 0
		for i + 4 <= n {
			a0 = math.fma(unsafe { pa[i] }, unsafe { pb[i] }, a0)
			a1 = math.fma(unsafe { pa[i + 1] }, unsafe { pb[i + 1] }, a1)
			a2 = math.fma(unsafe { pa[i + 2] }, unsafe { pb[i + 2] }, a2)
			a3 = math.fma(unsafe { pa[i + 3] }, unsafe { pb[i + 3] }, a3)
			i += 4
		}
		mut tail := 0.0
		for i < n {
			tail = math.fma(unsafe { pa[i] }, unsafe { pb[i] }, tail)
			i++
		}
		acc = ((a0 + a1) + (a2 + a3)) + tail
	}
	if nan_policy == .reject && !math.is_finite(acc) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dot product under reject policy')
	}
	return acc
}

// add_view_into_f64 computes out[i] = a[i] + b[i] over strictly disjoint memory views.
// Enforces memory v0.1.0 exclusivity: any overlap between out and a or b fails closed with err_overlap_denied.
pub fn add_view_into_f64(mut out memory.MutView[f64], a memory.View[f64], b memory.View[f64], nan_policy NanPolicy) ! {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if !a.is_valid() || !b.is_valid() || !out.is_valid() {
		return errors.new_literal(err_invalid_view, .invalid_input, 'invalid memory view')
	}
	n := a.len()
	if n != b.len() || out.len() != n {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'view length mismatch')
	}
	check_f64_view_disjoint(out, a)!
	check_f64_view_disjoint(out, b)!
	if n == 0 {
		return
	}
	pa := unsafe { &f64(a.raw_ptr()) }
	pb := unsafe { &f64(b.raw_ptr()) }
	pout := unsafe { &f64(out.address()!) }
	if nan_policy == .reject {
		for i := 0; i < n; i++ {
			va := unsafe { pa[i] }
			vb := unsafe { pb[i] }
			if !math.is_finite(va) || !math.is_finite(vb) || !math.is_finite(va + vb) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		}
	}
	for i := 0; i < n; i++ {
		unsafe {
			pout[i] = pa[i] + pb[i]
		}
	}
}

// add_assign_view_f64 computes dst[i] += rhs[i] over strictly disjoint MutView and View handles.
pub fn add_assign_view_f64(mut dst memory.MutView[f64], rhs memory.View[f64], nan_policy NanPolicy) ! {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if !dst.is_valid() || !rhs.is_valid() {
		return errors.new_literal(err_invalid_view, .invalid_input, 'invalid memory view')
	}
	n := dst.len()
	if n != rhs.len() {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'view length mismatch')
	}
	check_f64_view_disjoint(dst, rhs)!
	if n == 0 {
		return
	}
	pdst := unsafe { &f64(dst.address()!) }
	prhs := unsafe { &f64(rhs.raw_ptr()) }
	if nan_policy == .reject {
		for i := 0; i < n; i++ {
			vd := unsafe { pdst[i] }
			vr := unsafe { prhs[i] }
			if !math.is_finite(vd) || !math.is_finite(vr) || !math.is_finite(vd + vr) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		}
	}
	for i := 0; i < n; i++ {
		unsafe {
			pdst[i] += prhs[i]
		}
	}
}

// scale_in_place_view_f64 computes dst[i] *= factor in-place on a single exclusive MutView[f64].
pub fn scale_in_place_view_f64(mut dst memory.MutView[f64], factor f64, nan_policy NanPolicy) ! {
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if !dst.is_valid() {
		return errors.new_literal(err_invalid_view, .invalid_input, 'invalid memory view')
	}
	if nan_policy == .reject && !math.is_finite(factor) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite factor under reject policy')
	}
	n := dst.len()
	if n == 0 {
		return
	}
	pdst := unsafe { &f64(dst.address()!) }
	if nan_policy == .reject {
		for i := 0; i < n; i++ {
			vd := unsafe { pdst[i] }
			if !math.is_finite(vd) || !math.is_finite(vd * factor) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
		}
	}
	for i := 0; i < n; i++ {
		unsafe {
			pdst[i] *= factor
		}
	}
}

// find_byte_view searches a validated memory.View[u8] for needle, returning (index, found).
// Fails with err_invalid_view when !view.is_valid().
pub fn find_byte_view(view memory.View[u8], needle u8) !(int, bool) {
	if !view.is_valid() {
		return errors.new_literal(err_invalid_view, .invalid_input, 'invalid memory view')
	}
	n := view.len()
	if n == 0 {
		return 0, false
	}
	ptr := unsafe { &u8(view.raw_ptr()) }
	for i := 0; i < n; i++ {
		if unsafe { ptr[i] } == needle {
			return i, true
		}
	}
	return 0, false
}
