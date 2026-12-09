module main

import drift_v
import base.errors
import kernels
import kernels.arith
import math
import x.json2

fn decode_f64_samples(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	return out
}

fn decode_i64_samples(any_val json2.Any) ![]i64 {
	arr := any_val as []json2.Any
	mut out := []i64{cap: arr.len}
	for item in arr {
		match item {
			i64 { out << item }
			int { out << i64(item) }
			f64 { out << i64(item) }
			else { return error('sample item is not an integer') }
		}
	}
	return out
}

fn fmt_f64_slice(vals []f64) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe {
			parts.free()
		}
	}
	for v in vals {
		if v == math.trunc(v) && math.abs(v) < 9e15 {
			parts << '${i64(v)}'
		} else {
			parts << '${v}'
		}
	}
	return parts.join(',')
}

fn fmt_i64_slice(vals []i64) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe {
			parts.free()
		}
	}
	for v in vals {
		parts << '${v}'
	}
	return parts.join(',')
}

fn run_kernels_arith_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	mut observed_writes := []string{}
	mut check_frame_needed := true
	mut y_before := 'empty'
	mut y_after := 'empty'
	mut out_before := 'empty'
	mut out_after := 'empty'
	defer {
		unsafe {
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if y_before != 'empty' {
				y_before.free()
			}
			if y_after != 'empty' {
				y_after.free()
			}
			if out_before != 'empty' {
				out_before.free()
			}
			if out_after != 'empty' {
				out_after.free()
			}
		}
	}

	match op {
		'axpy_fma_vs_approx' {
			check_frame_needed = false
			a := 1.0 + math.pow(2.0, -27.0)
			x := [1.0 - math.pow(2.0, -27.0)]
			mut y_strict := [-1.0]
			mut y_approx := [-1.0]
			defer {
				unsafe {
					x.free()
					y_strict.free()
					y_approx.free()
				}
			}
			arith.axpy_into(mut y_strict, a, x, .strict, .forbid_overlap, .reject)!
			arith.axpy_into(mut y_approx, a, x, .approx, .forbid_overlap, .reject)!
			text_out = 'strict=0x${math.f64_bits(y_strict[0]):016x}|approx=0x${math.f64_bits(y_approx[0]):016x}'
			observed_writes << 'y'
		}
		'axpy_mismatch' {
			samples_any := ctx.when_any(case_id, 'samples')!
			mut y := decode_f64_samples(samples_any)!
			x := [1.0, 2.0, 3.0]
			defer {
				unsafe {
					y.free()
					x.free()
				}
			}
			y_before = fmt_f64_slice(y)
			if _ := arith.axpy_into(mut y, 2.0, x, .strict, .forbid_overlap, .reject) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			y_after = fmt_f64_slice(y)
			text_out = y_after.clone()
		}
		'fast_divider_u64_edges' {
			d1 := arith.new_fast_divider_u64(1)!
			d13 := arith.new_fast_divider_u64(13)!
			dhi := arith.new_fast_divider_u64((u64(1) << 63) + 1)!
			q1, r1 := d1.div_mod(max_u64)!
			q13, r13 := d13.div_mod(1000000007)!
			qhi, rhi := dhi.div_mod(max_u64)!
			text_out = 'd1=${q1},${r1}|d13=${q13},${r13}|dhi=${qhi},${rhi}'
		}
		'fast_divider_invalid' {
			mut c1 := ''
			if _ := arith.new_fast_divider_u64(0) {
			} else {
				c1 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c2 := ''
			uninit := arith.FastDivider64{}
			if _ := uninit.divide(1) {
			} else {
				c2 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'zero=${c1}|uninit=${c2}'
			unsafe {
				c1.free()
				c2.free()
			}
		}
		'reciprocal_approx_nonpow2' {
			check_frame_needed = false
			samples_any := ctx.when_any(case_id, 'samples')!
			x := decode_f64_samples(samples_any)!
			mut out_approx := []f64{len: x.len}
			mut out_strict := []f64{len: x.len}
			defer {
				unsafe {
					x.free()
					out_approx.free()
					out_strict.free()
				}
			}
			arith.reciprocal_into(mut out_approx, x, .approx, .forbid_overlap, .reject)!
			arith.reciprocal_into(mut out_strict, x, .strict, .forbid_overlap, .reject)!
			eps := math.pow(2.0, -52.0)
			mut all_within_rel := true
			mut matches_strict := true
			for i in 0 .. x.len {
				exact := 1.0 / x[i]
				if math.abs(out_approx[i] - exact) > 4.0 * eps * math.abs(exact) {
					all_within_rel = false
				}
				if math.abs(out_approx[i] - out_strict[i]) > 4.0 * eps * math.abs(out_strict[i]) {
					matches_strict = false
				}
			}
			bool_out = all_within_rel
			bool_sec = matches_strict
			observed_writes << 'out'
		}
		'reciprocal_signed_zero' {
			check_frame_needed = false
			x := [-0.0, math.inf(-1)]
			mut out := []f64{len: 2}
			defer {
				unsafe {
					x.free()
					out.free()
				}
			}
			arith.reciprocal_into(mut out, x, .approx, .forbid_overlap, .propagate)!
			text_out = 'neg_zero_inv=0x${math.f64_bits(out[0]):016x}|neg_inf_inv=0x${math.f64_bits(out[1]):016x}'
			observed_writes << 'out'
		}
		'reciprocal_zero_reject' {
			samples_any := ctx.when_any(case_id, 'samples')!
			mut out := decode_f64_samples(samples_any)!
			x := [2.0, 0.0]
			defer {
				unsafe {
					out.free()
					x.free()
				}
			}
			out_before = fmt_f64_slice(out)
			if _ := arith.reciprocal_into(mut out, x, .approx, .forbid_overlap, .reject) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			out_after = fmt_f64_slice(out)
			text_out = out_after.clone()
		}
		'prefix_sum_i64_overflow' {
			samples_any := ctx.when_any(case_id, 'samples')!
			mut out := decode_i64_samples(samples_any)!
			x := [i64(9223372036854775807), i64(1)]
			defer {
				unsafe {
					out.free()
					x.free()
				}
			}
			out_before = fmt_i64_slice(out)
			if _ := arith.prefix_sum_i64_into(mut out, x, .checked, .forbid_overlap) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			out_after = fmt_i64_slice(out)
			text_out = out_after.clone()
		}
		'prefix_sum_f64_compare' {
			check_frame_needed = false
			x := [1e16, 1.0, -1e16]
			mut out1 := []f64{len: 3}
			mut out2 := []f64{len: 3}
			defer {
				unsafe {
					x.free()
					out1.free()
					out2.free()
				}
			}
			arith.prefix_sum_f64_into(mut out1, x, .forbid_overlap, .reject)!
			arith.prefix_sum_compensated_f64_into(mut out2, x, .forbid_overlap, .reject)!
			sum_ref := kernels.sum_f64(x, .strict, .reject)!
			m := math.f64_bits(out1[2]) == math.f64_bits(sum_ref)
			text_out = 'strict_matches_sum=${m}|comp_end=${int(out2[2])}'
			observed_writes << 'out'
		}
		'arith_policy_and_overlap' {
			mut y := [1.0, 2.0, 3.0]
			x1 := [1.0, 2.0, 3.0]
			mut buf := [1.0, 2.0, 3.0, 4.0]
			defer {
				unsafe {
					y.free()
					x1.free()
					buf.free()
				}
			}
			y_before = fmt_f64_slice(y)
			out_before = fmt_f64_slice(buf)
			mut c1 := ''
			if _ := arith.axpy_into(mut y, 1.0, x1, .unset, .forbid_overlap, .reject) {
			} else {
				c1 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c2 := ''
			mut stag := unsafe { buf[1..4] }
			if _ := arith.reciprocal_into(mut stag, buf[0..3], .strict, .allow_overlap, .reject) {
			} else {
				c2 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			y_after = fmt_f64_slice(y)
			out_after = fmt_f64_slice(buf)
			text_out = 'unset=${c1}|overlap=${c2}'
			unsafe {
				c1.free()
				c2.free()
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut y_frame := map[string]json2.Any{}
	y_frame['before'] = json2.Any(y_before)
	y_frame['after'] = json2.Any(y_after)
	mut out_frame := map[string]json2.Any{}
	out_frame['before'] = json2.Any(out_before)
	out_frame['after'] = json2.Any(out_after)
	mut frame_map := map[string]json2.Any{}
	if 'y' !in observed_writes {
		frame_map['y'] = json2.Any(y_frame)
	}
	if 'out' !in observed_writes {
		frame_map['out'] = json2.Any(out_frame)
	}
	if frame_map.len > 0 {
		frame_json := json2.Any(frame_map).json_str()
		defer {
			unsafe { frame_json.free() }
		}
		ctx.check_frame(case_id, frame_json)!
	}
	_ = check_frame_needed

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_kernels_arith_contract() ! {
	cases := [
		'axpy-strict-fma-vs-approx-discriminating',
		'axpy-length-mismatch-atomic',
		'fast-divider-u64-full-domain-exact',
		'fast-divider-zero-and-uninitialized-rejected',
		'reciprocal-approx-non-power-of-two-bound',
		'reciprocal-propagate-preserves-signed-zero-bits',
		'reciprocal-zero-rejected-under-nan-reject',
		'prefix-sum-i64-checked-overflow-atomic',
		'prefix-sum-f64-strict-and-compensated',
		'arith-unset-and-staggered-overlap-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-arith'
		test:     'tools.drift.tests.kernels_arith_drift_test#test_kernels_arith_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_kernels_arith_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
