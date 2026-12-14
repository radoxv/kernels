module main

import drift_v
import base.errors
import kernels.edit
import x.json2

fn decode_int_samples_edit(any_val json2.Any) ![]int {
	arr := any_val as []json2.Any
	mut out := []int{cap: arr.len}
	for item in arr {
		match item {
			i64 { out << int(item) }
			int { out << item }
			f64 { out << int(item) }
			else { return error('sample item is not an integer') }
		}
	}
	return out
}

fn decode_u32_samples_edit(any_val json2.Any) ![]u32 {
	arr := any_val as []json2.Any
	mut out := []u32{cap: arr.len}
	for item in arr {
		match item {
			i64 { out << u32(item) }
			int { out << u32(item) }
			f64 { out << u32(item) }
			else { return error('sample item is not an integer') }
		}
	}
	return out
}

fn fmt_int_slice_edit(vals []int) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		parts << '${v}'
	}
	return parts.join(',')
}

fn run_kernels_edit_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut bool_sec := false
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
		'distance_u8' {
			a_str := ctx.when_str(case_id, 'text_arg')!
			b_str := ctx.when_str(case_id, 'text_secondary')!
			a := a_str.bytes()
			b := b_str.bytes()
			mut scratch := []int{len: 16}
			defer {
				unsafe {
					a.free()
					b.free()
					scratch.free()
				}
			}
			frame_before = fmt_int_slice_edit(scratch)
			d := edit.distance_u8_into(mut scratch, a, b)!
			int_out = i64(d)
			frame_after = fmt_int_slice_edit(scratch)
		}
		'within_u8' {
			check_frame_needed = false
			a_str := ctx.when_str(case_id, 'text_arg')!
			b_str := ctx.when_str(case_id, 'text_secondary')!
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			a := a_str.bytes()
			b := b_str.bytes()
			mut scratch := []int{len: 16}
			defer {
				unsafe {
					a.free()
					b.free()
					scratch.free()
				}
			}
			res := edit.within_u8_into(mut scratch, a, b, lim)!
			bool_out = res.within
			int_out = i64(res.distance)
			observed_writes << 'scratch'
		}
		'within_u8_k_and_kplus1' {
			check_frame_needed = false
			a_str := ctx.when_str(case_id, 'text_arg')!
			b_str := ctx.when_str(case_id, 'text_secondary')!
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			a := a_str.bytes()
			b := b_str.bytes()
			mut scratch := []int{len: 16}
			defer {
				unsafe {
					a.free()
					b.free()
					scratch.free()
				}
			}
			r1 := edit.within_u8_into(mut scratch, a, b, lim)!
			r2 := edit.within_u8_into(mut scratch, a, b, lim + 1)!
			bool_out = r1.within
			int_out = i64(r1.distance)
			bool_sec = r2.within
			int_sec = i64(r2.distance)
			observed_writes << 'scratch'
		}
		'distance_u32' {
			check_frame_needed = false
			a_any := ctx.when_any(case_id, 'samples')!
			b_any := ctx.when_any(case_id, 'samples_b')!
			a := decode_u32_samples_edit(a_any)!
			b := decode_u32_samples_edit(b_any)!
			mut scratch := []int{len: 16}
			defer {
				unsafe {
					a.free()
					b.free()
					scratch.free()
				}
			}
			int_out = i64(edit.distance_u32_into(mut scratch, a, b)!)
			observed_writes << 'scratch'
		}
		'within_negative_limit' {
			s_any := ctx.when_any(case_id, 'samples')!
			mut scratch := decode_int_samples_edit(s_any)!
			lim := int(ctx.when_int(case_id, 'int_limit')!)
			a := [u8(`a`), `b`]
			b := [u8(`c`), `d`]
			defer {
				unsafe {
					scratch.free()
					a.free()
					b.free()
				}
			}
			frame_before = fmt_int_slice_edit(scratch)
			if _ := edit.within_u8_into(mut scratch, a, b, lim) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = fmt_int_slice_edit(scratch)
			text_out = frame_after.clone()
		}
		'distance_scratch_too_small' {
			a_str := ctx.when_str(case_id, 'text_arg')!
			b_str := ctx.when_str(case_id, 'text_secondary')!
			s_any := ctx.when_any(case_id, 'samples')!
			mut scratch := decode_int_samples_edit(s_any)!
			a := a_str.bytes()
			b := b_str.bytes()
			defer {
				unsafe {
					scratch.free()
					a.free()
					b.free()
				}
			}
			frame_before = fmt_int_slice_edit(scratch)
			if _ := edit.distance_u8_into(mut scratch, a, b) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = fmt_int_slice_edit(scratch)
			text_out = frame_after.clone()
		}
		'myers_u8_bit63' {
			mut pat_b := []u8{len: 64}
			mut txt_b := []u8{len: 64}
			defer {
				unsafe {
					pat_b.free()
					txt_b.free()
				}
			}
			for i := 0; i < 64; i++ {
				pat_b[i] = u8(`a` + (i % 26))
				txt_b[i] = pat_b[i]
			}
			txt_b[63] = u8(`Z`)
			pat := edit.compile_myers_u8(pat_b)!
			d := pat.distance(txt_b)!
			w := pat.within(txt_b, 1)!
			int_out = i64(d)
			bool_out = w.within && w.distance == d
		}
		'myers_u8_too_long' {
			n := int(ctx.when_int(case_id, 'int_input')!)
			pat_b := []u8{len: n, init: u8(`a`)}
			defer {
				unsafe { pat_b.free() }
			}
			if _ := edit.compile_myers_u8(pat_b) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'myers_u8_compiled_reuse' {
			p_str := ctx.when_str(case_id, 'text_arg')!
			p_bytes := p_str.bytes()
			t1 := 'abXdef'.bytes()
			t2 := 'abc'.bytes()
			defer {
				unsafe {
					p_bytes.free()
					t1.free()
					t2.free()
				}
			}
			pat := edit.compile_myers_u8(p_bytes)!
			d0 := pat.distance(p_bytes)!
			d1 := pat.distance(t1)!
			d2 := pat.distance(t2)!
			text_out = '${d0}|${d1}|${d2}'
		}
		'myers_u8_uninit' {
			uninit := edit.MyersPatternU8{}
			t := [u8(`a`)]
			defer {
				unsafe { t.free() }
			}
			if _ := uninit.distance(t) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'myers_u32' {
			a_any := ctx.when_any(case_id, 'samples')!
			b_any := ctx.when_any(case_id, 'samples_b')!
			a := decode_u32_samples_edit(a_any)!
			b := decode_u32_samples_edit(b_any)!
			defer {
				unsafe {
					a.free()
					b.free()
				}
			}
			pat := edit.compile_myers_u32(a)!
			d := pat.distance(b)!
			w := edit.myers_within_u32(a, b, d)!
			int_out = i64(d)
			bool_out = w.within && w.distance == d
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
		frame_map['scratch'] = json2.Any(out_frame)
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

fn test_kernels_edit_contract() ! {
	cases := [
		'distance-u8-overlapping-affixes-exact',
		'within-u8-exceeding-threshold-is-outcome',
		'within-u8-at-and-above-threshold-exact',
		'distance-u32-symbols-exact',
		'within-negative-limit-rejected-atomic',
		'distance-scratch-too-small-rejected-atomic',
		'myers-u8-full-64-bit63-exact',
		'myers-u8-pattern-over-64-rejected',
		'myers-u8-compiled-reuse-without-trim-corruption',
		'myers-u8-uninitialized-rejected',
		'myers-u32-symbols-exact',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-edit'
		test:     'tools.drift.tests.kernels_edit_drift_test#test_kernels_edit_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_kernels_edit_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
