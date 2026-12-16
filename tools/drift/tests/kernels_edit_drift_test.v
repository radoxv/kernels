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
		'within_small_k' {
			mut scratch := []int{len: 16}
			a1 := 'abc'.bytes()
			b1 := 'axc'.bytes()
			a2 := 'ab'.bytes()
			b2 := 'ba'.bytes()
			a3 := 'kitten'.bytes()
			b3 := 'sitting'.bytes()
			u32_a := [u32(10), 20, 30, 40]
			u32_b := [u32(10), 99, 30, 88]
			defer {
				unsafe {
					scratch.free()
					a1.free()
					b1.free()
					a2.free()
					b2.free()
					a3.free()
					b3.free()
					u32_a.free()
					u32_b.free()
				}
			}
			frame_before = fmt_int_slice_edit(scratch)
			k1y := edit.within_u8_into(mut scratch, a1, b1, 1)!
			k1n := edit.within_u8_into(mut scratch, a2, b2, 1)!
			k2y := edit.within_u8_into(mut scratch, a2, b2, 2)!
			k2n := edit.within_u8_into(mut scratch, a3, b3, 2)!
			k3y := edit.within_u8_into(mut scratch, a3, b3, 3)!
			k3n := edit.within_u8_into(mut scratch, a1, b3, 3)!
			u32_r := edit.within_u32_into(mut scratch, u32_a, u32_b, 2)!
			frame_after = fmt_int_slice_edit(scratch)
			k1y_d := if k1y.within { k1y.distance } else { -1 }
			k1n_d := if k1n.within { k1n.distance } else { 0 }
			k2y_d := if k2y.within { k2y.distance } else { -1 }
			k2n_d := if k2n.within { k2n.distance } else { 0 }
			k3y_d := if k3y.within { k3y.distance } else { -1 }
			k3n_d := if k3n.within { k3n.distance } else { 0 }
			u32_d := if u32_r.within { u32_r.distance } else { -1 }
			text_out = 'k1y=${k1y_d}|k1n=${k1n_d}|k2y=${k2y_d}|k2n=${k2n_d}|k3y=${k3y_d}|k3n=${k3n_d}|u32=${u32_d}'
		}
		'block_myers_boundaries' {
			check_frame_needed = false
			lens := [64, 65, 128, 129, 256]!
			mut bm_s := []u64{len: edit.block_myers_scratch_len(256, 256)!}
			mut dp_s := []int{len: 260}
			mut parts := []string{cap: 5}
			defer {
				unsafe {
					bm_s.free()
					dp_s.free()
					parts.free()
				}
			}
			mut all_ok := true
			for m in lens {
				mut a := []u8{len: m}
				mut b := []u8{len: m}
				for i := 0; i < m; i++ {
					a[i] = u8(`a` + (i % 26))
					b[i] = a[i]
				}
				b[0] = u8(`Z`)
				mid := if m > 64 { 63 } else { 31 }
				b[mid] = u8(`Y`)
				b[m - 1] = u8(`X`)
				exp := edit.distance_u8_into(mut dp_s, a, b)!
				got := edit.block_myers_distance_u8_into(mut bm_s, a, b)!
				w_lo := edit.block_myers_within_u8_into(mut bm_s, a, b, exp - 1)!
				w_eq := edit.block_myers_within_u8_into(mut bm_s, a, b, exp)!
				if got != exp || w_lo.within || !w_eq.within || w_eq.distance != exp {
					all_ok = false
				}
				parts << '${m}:${got}'
				unsafe {
					a.free()
					b.free()
				}
			}
			bool_out = all_ok
			text_out = parts.join('|')
			observed_writes << 'scratch'
		}
		'block_myers_scratch_small' {
			s_any := ctx.when_any(case_id, 'samples')!
			s_ints := decode_int_samples_edit(s_any)!
			mut scratch64 := []u64{len: s_ints.len}
			for i, v in s_ints {
				scratch64[i] = u64(v)
			}
			a := 'abcd'.bytes()
			b := 'wxyz'.bytes()
			defer {
				unsafe {
					s_ints.free()
					scratch64.free()
					a.free()
					b.free()
				}
			}
			frame_before = '${scratch64[0]},${scratch64[1]}'
			if _ := edit.block_myers_distance_u8_into(mut scratch64, a, b) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = '${scratch64[0]},${scratch64[1]}'
			text_out = frame_after.clone()
		}
		'wfa_low_div' {
			check_frame_needed = false
			m := int(ctx.when_int(case_id, 'int_input')!)
			edits := int(ctx.when_int(case_id, 'int_arg')!)
			mut a := []u8{len: m}
			mut b := []u8{len: m}
			mut wfa_s := []int{len: edit.wfa_distance_scratch_len(m, m)!}
			mut guard_s := [777, 888]
			defer {
				unsafe {
					a.free()
					b.free()
					wfa_s.free()
					guard_s.free()
				}
			}
			for i := 0; i < m; i++ {
				a[i] = u8(`a` + (i % 26))
				b[i] = a[i]
			}
			for e := 0; e < edits; e++ {
				pos := (e * 97 + 11) % m
				b[pos] = u8(`Z`)
			}
			d := edit.wfa_distance_u8_into(mut wfa_s, a, b)!
			w_no := edit.wfa_within_u8_into(mut wfa_s, a, b, d - 1)!
			w_yes := edit.wfa_within_u8_into(mut wfa_s, a, b, d)!
			mut err_atomic := false
			if _ := edit.wfa_distance_u8_into(mut guard_s, a, b) {
			} else {
				err_atomic = errors.code_of(err) == edit.err_scratch_too_small && guard_s[0] == 777
					&& guard_s[1] == 888
				errors.destroy_error(err)
			}
			int_out = i64(d)
			bool_out = !w_no.within && w_yes.within && w_yes.distance == d
			bool_sec = err_atomic
			observed_writes << 'scratch'
		}
		'hirschberg_replay' {
			check_frame_needed = false
			a_str := ctx.when_str(case_id, 'text_arg')!
			b_str := ctx.when_str(case_id, 'text_secondary')!
			a := a_str.bytes()
			b := b_str.bytes()
			mut hs := []int{len: edit.hirschberg_scratch_len(a.len, b.len)!}
			mut ho := []edit.EditOp{len: edit.hirschberg_output_len(a.len, b.len)!}
			mut ho2 := []edit.EditOp{len: edit.hirschberg_output_len(a.len, b.len)!}
			mut dp_s := []int{len: edit.distance_scratch_len(a.len, b.len)!}
			mut rebuilt := []u8{cap: b.len + 1}
			defer {
				unsafe {
					a.free()
					b.free()
					hs.free()
					ho.free()
					ho2.free()
					dp_s.free()
					rebuilt.free()
				}
			}
			exp := edit.distance_u8_into(mut dp_s, a, b)!
			r1 := edit.hirschberg_script_u8_into(mut ho, mut hs, a, b)!
			r2 := edit.hirschberg_script_u8_into(mut ho2, mut hs, a, b)!
			mut non_eq := 0
			for oi := 0; oi < r1.op_count; oi++ {
				eop := ho[oi]
				match eop.kind {
					.equal {
						rebuilt << a[eop.a_idx]
					}
					.substitute {
						rebuilt << b[eop.b_idx]
						non_eq++
					}
					.insert {
						rebuilt << b[eop.b_idx]
						non_eq++
					}
					.delete {
						non_eq++
					}
				}
			}
			mut same_bytes := rebuilt.len == b.len
			for i := 0; same_bytes && i < b.len; i++ {
				if rebuilt[i] != b[i] {
					same_bytes = false
				}
			}
			mut det := r1.op_count == r2.op_count && r1.distance == r2.distance
			for i := 0; det && i < r1.op_count; i++ {
				if ho[i] != ho2[i] {
					det = false
				}
			}
			int_out = i64(r1.distance)
			bool_out = same_bytes && non_eq == exp && r1.distance == exp
			bool_sec = det
			observed_writes << 'scratch'
		}
		'hirschberg_output_small' {
			s_any := ctx.when_any(case_id, 'samples')!
			mut guard_s := decode_int_samples_edit(s_any)!
			mut guard_op := [edit.EditOp{
				kind:  .delete
				a_idx: 9
				b_idx: 8
			}]
			a := 'ab'.bytes()
			b := 'cd'.bytes()
			defer {
				unsafe {
					guard_s.free()
					guard_op.free()
					a.free()
					b.free()
				}
			}
			frame_before = fmt_int_slice_edit(guard_s)
			if _ := edit.hirschberg_script_u8_into(mut guard_op, mut guard_s, a, b) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = fmt_int_slice_edit(guard_s)
			k_name := if guard_op[0].kind == .delete { 'delete' } else { 'other' }
			text_out = '${frame_after}|op=${k_name}:${guard_op[0].a_idx}:${guard_op[0].b_idx}'
		}
		'myers_simd_batch' {
			p_b := 'abcdefghijklmnop'.bytes()
			pat := edit.compile_myers_u8(p_b)!
			mut texts := [][]u8{len: 9}
			mut pats := [][]u8{len: 9}
			for i := 0; i < 9; i++ {
				tlen := if i == 0 { 0 } else { 5 + i * 7 }
				mut tb := []u8{len: tlen}
				for j := 0; j < tlen; j++ {
					tb[j] = u8(`a` + ((i + j) % 20))
				}
				texts[i] = tb
				plen := if i == 0 { 0 } else { 4 + i * 5 }
				mut pb := []u8{len: plen}
				for j := 0; j < plen; j++ {
					pb[j] = u8(`a` + ((i * 2 + j) % 20))
				}
				pats[i] = pb
			}
			mut out_d := []int{len: 9}
			mut out_w := []edit.WithinOutcome{len: 9}
			mut out_pd := []int{len: 9}
			mut out_pw := []edit.WithinOutcome{len: 9}
			mut small_out := [555]
			mut pats_short := [][]u8{len: 1}
			pats_short[0] = p_b
			p65 := []u8{len: 65, init: u8(`z`)}
			mut pats_long := [][]u8{len: 9}
			for i := 0; i < 9; i++ {
				pats_long[i] = if i == 4 { p65 } else { pats[i] }
			}
			defer {
				for i := 0; i < 9; i++ {
					unsafe {
						texts[i].free()
						pats[i].free()
					}
				}
				unsafe {
					p_b.free()
					texts.free()
					pats.free()
					out_d.free()
					out_w.free()
					out_pd.free()
					out_pw.free()
					small_out.free()
					pats_short.free()
					p65.free()
					pats_long.free()
				}
			}
			pat.distance_batch_into(mut out_d, texts)!
			pat.within_batch_into(mut out_w, texts, 12)!
			edit.myers_distance_u8_batch_into(mut out_pd, pats, texts)!
			edit.myers_within_u8_batch_into(mut out_pw, pats, texts, 12)!
			mut shared_ok := true
			mut indep_ok := true
			for i := 0; i < 9; i++ {
				if out_d[i] != pat.distance(texts[i])! || out_w[i] != pat.within(texts[i], 12)! {
					shared_ok = false
				}
				if out_pd[i] != edit.myers_distance_u8(pats[i], texts[i])!
					|| out_pw[i] != edit.myers_within_u8(pats[i], texts[i], 12)! {
					indep_ok = false
				}
			}
			mut c_out := 0
			if _ := pat.distance_batch_into(mut small_out, texts) {
			} else {
				c_out = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_len := 0
			if _ := edit.myers_distance_u8_batch_into(mut out_pd, pats_short, texts) {
			} else {
				c_len = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_long := 0
			if _ := edit.myers_distance_u8_batch_into(mut out_pd, pats_long, texts) {
			} else {
				c_long = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_uninit := 0
			uninit_p := edit.MyersPatternU8{}
			if _ := uninit_p.distance_batch_into(mut out_d, texts) {
			} else {
				c_uninit = errors.code_of(err)
				errors.destroy_error(err)
			}
			bool_out = shared_ok && small_out[0] == 555
			bool_sec = indep_ok
			text_out = 'out=${c_out}|len=${c_len}|long=${c_long}|uninit=${c_uninit}'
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
		'within-u8-small-k-specialized-exact',
		'block-myers-word-boundaries-exact',
		'block-myers-scratch-too-small-atomic',
		'wfa-distance-and-within-exact',
		'hirschberg-optimal-script-replay-exact',
		'hirschberg-output-too-small-atomic',
		'myers-simd-batch-parity-and-errors-atomic',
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
