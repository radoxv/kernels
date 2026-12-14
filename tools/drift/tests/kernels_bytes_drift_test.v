module main

import drift_v
import base.errors
import kernels.bytes as kbytes
import x.json2

fn decode_u8_samples(any_val json2.Any) ![]u8 {
	arr := any_val as []json2.Any
	mut out := []u8{cap: arr.len}
	for item in arr {
		match item {
			i64 { out << u8(item) }
			int { out << u8(item) }
			f64 { out << u8(item) }
			else { return error('sample item is not an integer') }
		}
	}
	return out
}

fn fmt_u8_slice(vals []u8) string {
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

fn fmt_digest_hex(d [32]u8) string {
	hex_chars := '0123456789abcdef'
	mut buf := []u8{len: 64}
	defer {
		unsafe { buf.free() }
	}
	for i := 0; i < 32; i++ {
		buf[i * 2] = hex_chars[d[i] >> 4]
		buf[i * 2 + 1] = hex_chars[d[i] & 0x0f]
	}
	return buf.bytestr()
}

fn run_kernels_bytes_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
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
		'equal_mask_8_raw' {
			samples_any := ctx.when_any(case_id, 'samples')!
			samples := decode_u8_samples(samples_any)!
			defer {
				unsafe { samples.free() }
			}
			target := u8(ctx.when_int(case_id, 'int_arg')!)
			mut blk := [8]u8{}
			for i in 0 .. 8 {
				blk[i] = samples[i]
			}
			int_out = i64(kbytes.equal_mask_8(blk, target))
		}
		'equal_mask_slice_limit' {
			limit := int(ctx.when_int(case_id, 'int_input')!)
			buf := []u8{len: limit, init: u8(1)}
			defer {
				unsafe { buf.free() }
			}
			if _ := kbytes.equal_mask_slice(buf, 0) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'find_byte' {
			txt := ctx.when_str(case_id, 'text_arg')!
			needle := u8(ctx.when_int(case_id, 'int_arg')!)
			b := txt.bytes()
			defer {
				unsafe { b.free() }
			}
			if idx := kbytes.find(b, needle) {
				int_out = i64(idx)
				bool_out = true
			}
		}
		'validate_utf8_valid' {
			b := [u8(`h`), `i`, 0xe2, 0x82, 0xac, 0xf0, 0x9f, 0x9a, 0x80]
			defer {
				unsafe { b.free() }
			}
			kbytes.validate_utf8(b)!
			bool_out = kbytes.first_invalid_utf8_offset(b) == none
		}
		'validate_utf8_invalid' {
			samples_any := ctx.when_any(case_id, 'samples')!
			samples := decode_u8_samples(samples_any)!
			defer {
				unsafe { samples.free() }
			}
			if off := kbytes.first_invalid_utf8_offset(samples) {
				int_out = i64(off)
			}
			if _ := kbytes.validate_utf8(samples) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'xor_overlap' {
			mode := ctx.when_str(case_id, 'text_arg')!
			samples_any := ctx.when_any(case_id, 'samples')!
			mut buf := decode_u8_samples(samples_any)!
			defer {
				unsafe { buf.free() }
			}
			if mode == 'allow_inplace' {
				check_frame_needed = false
				samples_b_any := ctx.when_any(case_id, 'samples_b')!
				samples_b := decode_u8_samples(samples_b_any)!
				defer {
					unsafe { samples_b.free() }
				}
				kbytes.xor_into(mut buf, buf, samples_b, .allow_overlap)!
				text_out = fmt_u8_slice(buf)
				observed_writes << 'out'
			} else if mode == 'forbid' {
				frame_before = fmt_u8_slice(buf)
				mut out := unsafe { buf[0..buf.len] }
				if _ := kbytes.xor_into(mut out, buf[0..buf.len], buf[0..buf.len], .forbid_overlap) {
				} else {
					ok = false
					err_code = '${errors.code_of(err)}'
					category = errors.code_name(errors.category_of(err))
					errors.destroy_error(err)
				}
				frame_after = fmt_u8_slice(buf)
				text_out = frame_after.clone()
			} else {
				frame_before = fmt_u8_slice(buf)
				mut out := unsafe { buf[1..buf.len] }
				if _ := kbytes.xor_into(mut out, buf[0..buf.len - 1], buf[0..buf.len - 1],
					.allow_overlap)
				{
				} else {
					ok = false
					err_code = '${errors.code_of(err)}'
					category = errors.code_name(errors.category_of(err))
					errors.destroy_error(err)
				}
				frame_after = fmt_u8_slice(buf)
				text_out = frame_after.clone()
			}
		}
		'xor_invalid_args' {
			mut out := [u8(1), 2]
			a := [u8(3), 4]
			b := [u8(5), 6]
			b_short := [u8(5)]
			defer {
				unsafe {
					out.free()
					a.free()
					b.free()
					b_short.free()
				}
			}
			frame_before = fmt_u8_slice(out)
			mut c1 := ''
			if _ := kbytes.xor_into(mut out, a, b, .unset) {
			} else {
				c1 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c2 := ''
			if _ := kbytes.xor_into(mut out, a, b_short, .forbid_overlap) {
			} else {
				c2 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			frame_after = fmt_u8_slice(out)
			text_out = '${c1}|${c2}'
			unsafe {
				c1.free()
				c2.free()
			}
		}
		'sha256_empty_and_abc' {
			empty := []u8{}
			abc := [u8(`a`), `b`, `c`]
			defer {
				unsafe { abc.free() }
			}
			h1 := fmt_digest_hex(kbytes.sha256(empty))
			h2 := fmt_digest_hex(kbytes.sha256(abc))
			text_out = '${h1}|${h2}'
			unsafe {
				h1.free()
				h2.free()
			}
		}
		'sha256_nist_448_split' {
			txt := ctx.when_str(case_id, 'text_arg')!
			split := int(ctx.when_int(case_id, 'int_arg')!)
			b := txt.bytes()
			defer {
				unsafe { b.free() }
			}
			single := kbytes.sha256(b)
			mut hasher := kbytes.new_sha256()
			hasher.update(unsafe { b[0..split] })
			hasher.update(unsafe { b[split..b.len] })
			streamed := hasher.finalize()
			mut same := true
			for i := 0; i < 32; i++ {
				if single[i] != streamed[i] {
					same = false
					break
				}
			}
			bool_out = same
			text_out = fmt_digest_hex(streamed)
		}
		'utf8_boundary_31_32' {
			// Leading valid 2-byte UTF-8 codepoint prevents ASCII prefix skip so AVX2/SSE4.2
			// Keiser-Lemire runs from byte 0 and crosses the 32B block boundary at 31..33.
			mut buf := []u8{len: 64, init: u8(`a`)}
			defer {
				unsafe { buf.free() }
			}
			buf[0] = u8(0xc2)
			buf[1] = u8(0xa2)
			buf[31] = u8(0xed)
			buf[32] = u8(0xa0)
			buf[33] = u8(0x80)
			if off := kbytes.first_invalid_utf8_offset(buf) {
				int_out = i64(off)
			}
			if _ := kbytes.validate_utf8(buf) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'find_subslice_edges' {
			hay_str := ctx.when_str(case_id, 'text_arg')!
			big_str := ctx.when_str(case_id, 'text_secondary')!
			hay := hay_str.bytes()
			big := big_str.bytes()
			empty := []u8{}
			defer {
				unsafe {
					hay.free()
					big.free()
				}
			}
			int_out = -1
			if idx := kbytes.find_subslice(hay, empty) {
				int_out = i64(idx)
			}
			bool_out = kbytes.find_subslice(hay, big) != none
		}
		'find_subslice_periodic_and_nul' {
			hay_str := ctx.when_str(case_id, 'text_arg')!
			ndl_str := ctx.when_str(case_id, 'text_secondary')!
			hay := hay_str.bytes()
			ndl := ndl_str.bytes()
			nul_hay := 'hello\x00world\x00world'.bytes()
			nul_ndl := '\x00w'.bytes()
			defer {
				unsafe {
					hay.free()
					ndl.free()
					nul_hay.free()
					nul_ndl.free()
				}
			}
			if idx := kbytes.find_subslice(hay, ndl) {
				int_out = i64(idx)
			}
			if nidx := kbytes.find_subslice(nul_hay, nul_ndl) {
				int_sec = i64(nidx)
				bool_out = true
			}
		}
		'find_subslice_adversarial' {
			// Two (a*12 + b*12) blocks generate 24 false pair hits before offset 36
			// (16th hit at offset 27 < 16*24=384), forcing the Two-Way fallback path.
			mut adv_hay := []u8{len: 2048, init: u8(`a`)}
			mut adv_ndl := []u8{len: 24, init: u8(`a`)}
			defer {
				unsafe {
					adv_hay.free()
					adv_ndl.free()
				}
			}
			for k := 12; k < 24; k++ {
				adv_hay[k] = u8(`b`)
			}
			for k := 36; k < 48; k++ {
				adv_hay[k] = u8(`b`)
			}
			adv_ndl[12] = u8(`b`)
			adv_hay[2000 + 12] = u8(`b`)
			if idx := kbytes.find_subslice(adv_hay, adv_ndl) {
				int_out = i64(idx)
				bool_out = true
			}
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
	obs_map['bool_output'] = json2.Any(bool_out)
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

fn test_kernels_bytes_contract() ! {
	cases := [
		'equal-mask-adjacent-zero-one-lanes',
		'equal-mask-slice-over-64-rejected',
		'swar-find-across-tail-boundary',
		'utf8-valid-multibyte-accepted',
		'utf8-overlong-after-ascii-prefix-rejected',
		'utf8-surrogate-after-ascii-prefix-rejected',
		'xor-into-forbid-overlap-atomic',
		'xor-into-allow-overlap-inplace-distinct-b',
		'xor-into-staggered-overlap-denied',
		'xor-into-unset-and-length-mismatch',
		'sha256-nist-empty-and-abc',
		'sha256-nist-448bit-boundary-streaming',
		'utf8-simd-block-boundary-start-offset',
		'find-subslice-empty-and-oversize-needle',
		'find-subslice-periodic-and-nul-first-match',
		'find-subslice-adversarial-periodic-fallback',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-bytes'
		test:     'tools.drift.tests.kernels_bytes_drift_test#test_kernels_bytes_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_kernels_bytes_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
