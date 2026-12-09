module main

import drift_v
import base.errors
import memory
import kernels.bits
import x.json2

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

fn fmt_u64_slice(vals []u64) string {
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

fn run_kernels_bits_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
	mut bool_out := false
	mut text_out := ''
	mut frame_before := 'empty'
	mut frame_after := 'empty'
	defer {
		unsafe {
			if frame_before != 'empty' {
				frame_before.free()
			}
			if frame_after != 'empty' {
				frame_after.free()
			}
		}
	}

	match op {
		'popcount' {
			samples_any := ctx.when_any(case_id, 'samples')!
			samples := decode_u64_samples(samples_any)!
			defer {
				unsafe { samples.free() }
			}
			int_out = i64(bits.popcount_u64(0))
			int_sec = i64(bits.popcount_u64_slice(samples))
		}
		'extract_u64' {
			w := u64(ctx.when_int(case_id, 'int_input')!)
			m := u64(ctx.when_int(case_id, 'int_arg')!)
			int_out = i64(bits.extract_u64(w, m))
		}
		'deposit_u64' {
			w := u64(ctx.when_int(case_id, 'int_input')!)
			m := u64(ctx.when_int(case_id, 'int_arg')!)
			int_out = i64(bits.deposit_u64(w, m))
		}
		'extract_deposit_roundtrip' {
			w := u64(ctx.when_int(case_id, 'int_input')!)
			m := u64(ctx.when_int(case_id, 'int_arg')!)
			ext := bits.extract_u64(w, m)
			dep := bits.deposit_u64(ext, m)
			int_out = i64(dep)
			bool_out = dep == (w & m)
		}
		'crc32c_single' {
			txt := ctx.when_str(case_id, 'text_arg')!
			b := txt.bytes()
			defer {
				unsafe { b.free() }
			}
			crc := bits.crc32c(b)
			text_out = '0x${crc:08x}'
		}
		'crc32c_split' {
			p1 := ctx.when_str(case_id, 'text_arg')!
			p2 := ctx.when_str(case_id, 'text_secondary')!
			full := p1 + p2
			b_full := full.bytes()
			b1 := p1.bytes()
			b2 := p2.bytes()
			defer {
				unsafe {
					full.free()
					b_full.free()
					b1.free()
					b2.free()
				}
			}
			crc_single := bits.crc32c(b_full)
			mut h := bits.crc32c_init()
			h = bits.crc32c_update(h, b1)
			h = bits.crc32c_update(h, b2)
			crc_split := bits.crc32c_finalize(h)
			text_out = '0x${crc_split:08x}'
			bool_out = crc_split == crc_single
		}
		'find_first_set' {
			samples_any := ctx.when_any(case_id, 'samples')!
			samples := decode_u64_samples(samples_any)!
			defer {
				unsafe { samples.free() }
			}
			if pos := bits.find_first_set_u64_slice(samples) {
				int_out = i64(pos)
				bool_out = true
			}
		}
		'bitwise_xor_mismatch' {
			samples_any := ctx.when_any(case_id, 'samples')!
			mut out := decode_u64_samples(samples_any)!
			a := [u64(1), 2, 3]
			b := [u64(4), 5]
			defer {
				unsafe {
					out.free()
					a.free()
					b.free()
				}
			}
			frame_before = fmt_u64_slice(out)
			if _ := bits.bitwise_xor_into(mut out, a, b, .forbid_overlap) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = fmt_u64_slice(out)
			text_out = frame_after.clone()
		}
		'bitwise_xor_overlap' {
			pol_str := ctx.when_str(case_id, 'text_arg')!
			samples_any := ctx.when_any(case_id, 'samples')!
			mut buf := decode_u64_samples(samples_any)!
			defer {
				unsafe { buf.free() }
			}
			frame_before = fmt_u64_slice(buf)
			pol := if pol_str == 'forbid' {
				memory.AliasPolicy.forbid_overlap
			} else {
				memory.AliasPolicy.unset
			}
			mut out := unsafe { buf[0..4] }
			if _ := bits.bitwise_xor_into(mut out, buf[0..4], buf[0..4], pol) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			frame_after = fmt_u64_slice(buf)
			text_out = frame_after.clone()
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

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
		ctx.record_observation_with_writes(case_id, payload, []string{})
	}
}

fn test_kernels_bits_contract() ! {
	cases := [
		'popcount-zero-and-slice',
		'extract-u64-non-contiguous-mask',
		'deposit-u64-non-contiguous-ignores-high-bits',
		'pext-pdep-non-contiguous-roundtrip',
		'crc32c-standard-check-vector',
		'crc32c-streaming-equals-single-shot',
		'find-first-set-across-words',
		'bitwise-xor-length-mismatch-atomic',
		'bitwise-xor-forbid-overlap-atomic',
		'bitwise-xor-unset-policy-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-bits'
		test:     'tools.drift.tests.kernels_bits_drift_test#test_kernels_bits_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_kernels_bits_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
