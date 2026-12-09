module main

import drift_v
import base.errors
import kernels.random
import math
import x.json2

fn when_f64_rand(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	v := ctx.when_any(case_id, key)!
	return match v {
		f64 { v }
		i64 { f64(v) }
		int { f64(v) }
		else { error('when."${key}" is not a number') }
	}
}

fn run_random_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	mut observed_writes := []string{}
	mut has_frame := false
	mut state_before := ''
	mut state_after := ''

	match op {
		'pcg32_golden' {
			lo := u64(ctx.when_int(case_id, 'int_input')!)
			hi := u64(ctx.when_int(case_id, 'int_arg')!)
			mut rng := random.seeded(random.Seed{ lo: lo, hi: hi }, .pcg32_v1)!
			v0 := rng.next_u32()!
			v1 := rng.next_u32()!
			v2 := rng.next_u32()!
			v3 := rng.next_u32()!
			text_out = '${v0:08x},${v1:08x},${v2:08x},${v3:08x}'
			observed_writes = ['state']
		}
		'pcg32_split_golden' {
			lo := u64(ctx.when_int(case_id, 'int_input')!)
			hi := u64(ctx.when_int(case_id, 'int_arg')!)
			mut rng := random.seeded(random.Seed{ lo: lo, hi: hi }, .pcg32_v1)!
			u0 := rng.next_u64()!
			mut child := rng.split()!
			c0 := child.next_u64()!
			p1 := rng.next_u64()!
			text_out = 'u64=${u0:016x}|child=${c0:016x}|parent=${p1:016x}'
			observed_writes = ['state']
		}
		'xoshiro_split_golden' {
			lo := u64(ctx.when_int(case_id, 'int_input')!)
			hi := u64(ctx.when_int(case_id, 'int_arg')!)
			mut rng := random.seeded(random.Seed{ lo: lo, hi: hi }, .xoshiro256ss_v1)!
			u0 := rng.next_u64()!
			u1 := rng.next_u64()!
			mut child := rng.split()!
			c0 := child.next_u64()!
			p2 := rng.next_u64()!
			text_out = 'u0=${u0:016x}|u1=${u1:016x}|child=${c0:016x}|parent=${p2:016x}'
			observed_writes = ['state']
		}
		'seeded_unset' {
			seed_val := u64(ctx.when_int(case_id, 'int_input')!)
			seed := random.seed_from_u64(seed_val)
			if _ := random.seeded(seed, .unset) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			has_frame = true
		}
		'uninitialized_next' {
			mut rng := random.Rng{}
			if _ := rng.next_u64() {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			has_frame = true
		}
		'bounded_zero_atomic' {
			seed_val := u64(ctx.when_int(case_id, 'int_input')!)
			seed := random.seed_from_u64(seed_val)
			mut r1 := random.seeded(seed, .pcg32_v1)!
			mut r2 := random.seeded(seed, .pcg32_v1)!
			if _ := r1.next_u64_bounded(0) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			v1 := r1.next_u64()!
			v2 := r2.next_u64()!
			bool_out = v1 == v2
			has_frame = true
			state_before = '${v2:016x}'
			state_after = '${v1:016x}'
		}
		'range_i64_full_span' {
			seed_val := u64(ctx.when_int(case_id, 'int_input')!)
			mut rng := random.seeded(random.seed_from_u64(seed_val), .xoshiro256ss_v1)!
			mut all_lt := true
			mut has_neg := false
			mut has_nonneg := false
			for _ in 0 .. 128 {
				v := rng.range_i64(min_i64, max_i64)!
				if v >= max_i64 {
					all_lt = false
				}
				if v < 0 {
					has_neg = true
				} else {
					has_nonneg = true
				}
			}
			bool_out = all_lt
			bool_sec = has_neg && has_nonneg
			observed_writes = ['state']
		}
		'normal_invalid_sigma' {
			seed_val := u64(ctx.when_int(case_id, 'int_input')!)
			mu := when_f64_rand(ctx, case_id, 'float_input')!
			bad_sigma := when_f64_rand(ctx, case_id, 'float_arg')!
			seed := random.seed_from_u64(seed_val)
			mut r1 := random.seeded(seed, .pcg32_v1)!
			mut r2 := random.seeded(seed, .pcg32_v1)!
			_ = r1.normal(mu, 1.0)!
			_ = r2.normal(mu, 1.0)!
			if _ := r1.normal(mu, bad_sigma) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			n1 := r1.normal(mu, 1.0)!
			n2 := r2.normal(mu, 1.0)!
			b1 := math.f64_bits(n1)
			b2 := math.f64_bits(n2)
			bool_out = b1 == b2
			has_frame = true
			state_before = '${b2:016x}'
			state_after = '${b1:016x}'
		}
		'sample_indices' {
			seed_val := u64(ctx.when_int(case_id, 'int_input')!)
			pop := int(ctx.when_int(case_id, 'int_arg')!)
			k := int(ctx.when_int(case_id, 'int_limit')!)
			mut rng := random.seeded(random.seed_from_u64(seed_val), .pcg32_v1)!
			mut out := []int{len: k}
			defer {
				unsafe { out.free() }
			}
			rng.sample_indices_into(pop, mut out)!
			int_out = i64(out.len)
			mut all_distinct_in_range := true
			mut trivial := true
			for i := 0; i < out.len; i++ {
				if out[i] < 0 || out[i] >= pop {
					all_distinct_in_range = false
				}
				if out[i] != i {
					trivial = false
				}
				for j := i + 1; j < out.len; j++ {
					if out[i] == out[j] {
						all_distinct_in_range = false
					}
				}
			}
			bool_out = all_distinct_in_range
			bool_sec = !trivial
			observed_writes = ['state', 'out']
		}
		'sample_indices_oversized' {
			pop := int(ctx.when_int(case_id, 'int_input')!)
			k := int(ctx.when_int(case_id, 'int_arg')!)
			seed := random.seed_from_u64(123)
			mut r1 := random.seeded(seed, .pcg32_v1)!
			mut r2 := random.seeded(seed, .pcg32_v1)!
			mut out := []int{len: k, init: 9}
			defer {
				unsafe { out.free() }
			}
			if _ := r1.sample_indices_into(pop, mut out) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			mut out_intact := true
			for v in out {
				if v != 9 {
					out_intact = false
				}
			}
			v1 := r1.next_u64()!
			v2 := r2.next_u64()!
			bool_out = out_intact && v1 == v2
			has_frame = true
			state_before = '${v2:016x}'
			state_after = '${v1:016x}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut frame_map := map[string]json2.Any{}
	if 'state' !in observed_writes {
		if state_before != '' || state_after != '' {
			mut st := map[string]json2.Any{}
			st['before'] = json2.Any(state_before)
			st['after'] = json2.Any(state_after)
			frame_map['state'] = json2.Any(st)
		} else {
			frame_map['state'] = json2.Any(0)
		}
	}
	if 'out' !in observed_writes {
		frame_map['out'] = json2.Any(0)
	}
	if frame_map.len > 0 {
		frame_json := json2.Any(frame_map).json_str()
		defer {
			unsafe {
				frame_json.free()
				if state_before != '' {
					state_before.free()
				}
				if state_after != '' {
					state_after.free()
				}
			}
		}
		ctx.check_frame(case_id, frame_json)!
	}
	_ = has_frame

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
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

fn test_kernels_random_contract() ! {
	cases := [
		'pcg32-v1-official-golden-vector',
		'pcg32-v1-u64-and-split-golden',
		'xoshiro256ss-v1-golden-and-split',
		'seeded-unset-algorithm-rejected',
		'uninitialized-rng-fails-closed',
		'bounded-zero-rejected-without-advancing',
		'range-i64-full-span-valid',
		'normal-invalid-sigma-preserves-state-and-spare',
		'sample-indices-distinct-and-non-trivial-order',
		'sample-indices-oversized-rejected-atomic',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-random'
		test:     'tools.drift.tests.kernels_random_drift_test#test_kernels_random_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_random_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
