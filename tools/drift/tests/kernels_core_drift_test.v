module main

import drift_v
import base.errors
import memory
import kernels
import kernels.cpu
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

fn decode_u64_samples(any_val json2.Any) ![]u64 {
	arr := any_val as []json2.Any
	mut out := []u64{cap: arr.len}
	for item in arr {
		match item {
			i64 { out << u64(item) }
			int { out << u64(item) }
			f64 { out << u64(item) }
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

fn run_kernels_core_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut text_out := ''
	mut observed_writes := []string{}
	mut check_frame_needed := true
	mut frame_before := 'empty'
	mut frame_after := 'empty'
	defer {
		unsafe {
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if frame_before != 'empty' {
				frame_before.free()
			}
			if frame_after != 'empty' {
				frame_after.free()
			}
		}
	}

	match op {
		'dot_f64_fma_bits' {
			a := [1.0, 1.0 + math.pow(2.0, -27.0)]
			b := [-1.0, 1.0 - math.pow(2.0, -27.0)]
			defer {
				unsafe {
					a.free()
					b.free()
				}
			}
			res := kernels.dot_f64(a, b, .strict, .reject)!
			text_out = '0x${math.f64_bits(res):016x}'
		}
		'dot_f64_nan' {
			a := [1.0, math.nan()]
			b := [1.0, 2.0]
			defer {
				unsafe {
					a.free()
					b.free()
				}
			}
			if _ := kernels.dot_f64(a, b, .strict, .reject) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'sum_f64_unset' {
			samples_any := ctx.when_any(case_id, 'samples')!
			samples := decode_f64_samples(samples_any)!
			defer {
				unsafe { samples.free() }
			}
			if _ := kernels.sum_f64(samples, .unset, .reject) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'sum_i64_policy' {
			pol_str := ctx.when_str(case_id, 'text_arg')!
			vals := [i64(9223372036854775807), i64(1), i64(-1)]
			defer {
				unsafe { vals.free() }
			}
			pol := match pol_str {
				'checked' { kernels.OverflowPolicy.checked }
				'saturating' { kernels.OverflowPolicy.saturating }
				'wrapping' { kernels.OverflowPolicy.wrapping }
				else { return error('unknown policy: ${pol_str}') }
			}
			if res := kernels.sum_i64(vals, pol) {
				text_out = '${res}'
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'add_into_overlap' {
			mode_str := ctx.when_str(case_id, 'text_arg')!
			samples_any := ctx.when_any(case_id, 'samples')!
			mut buf := decode_f64_samples(samples_any)!
			defer {
				unsafe { buf.free() }
			}
			frame_before = fmt_f64_slice(buf)
			if mode_str == 'forbid' {
				mut out := unsafe { buf[0..4] }
				if _ := kernels.add_into_f64(mut out, buf[0..4], buf[0..4], .forbid_overlap,
					.reject)
				{
				} else {
					ok = false
					err_code = '${errors.code_of(err)}'
					category = errors.code_name(errors.category_of(err))
					errors.destroy_error(err)
				}
			} else {
				mut out := unsafe { buf[1..4] }
				if _ := kernels.add_into_f64(mut out, buf[0..3], buf[0..3], .allow_overlap,
					.reject)
				{
				} else {
					ok = false
					err_code = '${errors.code_of(err)}'
					category = errors.code_name(errors.category_of(err))
					errors.destroy_error(err)
				}
			}
			frame_after = fmt_f64_slice(buf)
			text_out = frame_after.clone()
		}
		'add_view_disjoint_and_overlap' {
			check_frame_needed = false
			mut a_buf := memory.buffer[f64](3)!
			mut b_buf := memory.buffer[f64](3)!
			mut out_buf := memory.buffer[f64](3)!
			defer {
				a_buf.destroy()
				b_buf.destroy()
				out_buf.destroy()
			}
			a_buf.set(0, 1.0)!
			a_buf.set(1, 2.0)!
			a_buf.set(2, 3.0)!
			b_buf.set(0, 10.0)!
			b_buf.set(1, 20.0)!
			b_buf.set(2, 30.0)!
			a_v := a_buf.view(0, 3)!
			b_v := b_buf.view(0, 3)!
			mut out_v := out_buf.mut_view(0, 3)!
			kernels.add_view_into_f64(mut out_v, a_v, b_v, .reject)!
			out_vals := [out_buf.at(0)!, out_buf.at(1)!, out_buf.at(2)!]
			defer {
				unsafe { out_vals.free() }
			}
			out_str := fmt_f64_slice(out_vals)
			defer {
				unsafe { out_str.free() }
			}
			mut c1 := ''
			mut a_mv := a_buf.mut_view(0, 3)!
			if _ := kernels.add_view_into_f64(mut a_mv, a_v, b_v, .reject) {
			} else {
				c1 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c2 := ''
			if _ := kernels.add_view_into_f64(mut out_v, memory.View[f64]{}, b_v, .reject) {
			} else {
				c2 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = '${out_str}|${c1}|${c2}'
			unsafe {
				c1.free()
				c2.free()
			}
			observed_writes << 'out'
		}
		'delegated_find_and_popcount' {
			txt := ctx.when_str(case_id, 'text_arg')!
			needle := int(ctx.when_int(case_id, 'int_arg')!)
			samples_any := ctx.when_any(case_id, 'samples')!
			samples_u64 := decode_u64_samples(samples_any)!
			txt_bytes := txt.bytes()
			defer {
				unsafe {
					samples_u64.free()
					txt_bytes.free()
				}
			}
			idx := kernels.find_byte(txt_bytes, u8(needle)) or { -1 }
			int_out = i64(idx)
			int_sec = i64(kernels.popcount_words(samples_u64))
		}
		'backend_for_selection' {
			f_avx2_fma := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.fma),
				true, false)
			f_no_osx := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.fma),
				false, false)
			f_sse42 := cpu.synthetic_features(.amd64, cpu.feature_bit(.sse42), false,
				false)
			f_avx2 := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx) | cpu.feature_bit(.avx2),
				true, false)
			b_nocmp := kernels.backend_for(f_avx2_fma, false)
			expected_portable := if f_avx2_fma.pointer_bits() == 64 && f_avx2_fma.is_little_endian() {
				kernels.KernelBackend.swar
			} else {
				kernels.KernelBackend.scalar
			}
			nocmp_str := if b_nocmp == expected_portable { 'portable_ok' } else { 'mismatch' }
			b_noosx := kernels.backend_for(f_no_osx, true)
			b_sse42 := kernels.backend_for(f_sse42, true)
			b_avx2 := kernels.backend_for(f_avx2, true)
			b_fma := kernels.backend_for(f_avx2_fma, true)
			text_out = 'nocmp=${nocmp_str}|noosx=${b_noosx}|sse42=${b_sse42}|avx2=${b_avx2}|fma=${b_fma}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	if check_frame_needed {
		mut out_frame := map[string]json2.Any{}
		out_frame['before'] = json2.Any(frame_before)
		out_frame['after'] = json2.Any(frame_after)
		mut frame_map := map[string]json2.Any{}
		frame_map['out'] = json2.Any(out_frame)
		frame_json := json2.Any(frame_map).json_str()
		defer {
			unsafe { frame_json.free() }
		}
		ctx.check_frame(case_id, frame_json)!
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['int_secondary'] = json2.Any(int_sec)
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

fn test_kernels_core_contract() ! {
	cases := [
		'dot-f64-strict-discriminates-fma',
		'dot-f64-nan-rejected',
		'sum-f64-unset-policy-rejected',
		'sum-i64-checked-overflow-rejected',
		'sum-i64-saturating-stepwise-exact',
		'sum-i64-wrapping-twos-complement-exact',
		'add-into-forbid-overlap-atomic',
		'add-into-staggered-overlap-denied-even-under-allow',
		'add-view-into-disjoint-and-overlap-denied',
		'delegated-find-byte-and-popcount',
		'backend-for-deterministic-selection',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-core'
		test:     'tools.drift.tests.kernels_core_drift_test#test_kernels_core_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_kernels_core_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
