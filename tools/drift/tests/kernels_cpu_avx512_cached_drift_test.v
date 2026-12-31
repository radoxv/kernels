module main

import drift_v
import kernels.cpu
import x.json2

fn run_kernels_cpu_avx512_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut bool_out := false
	mut bool_sec := false

	match op {
		'synthetic_ext_osxsave_gate' {
			flag_any := ctx.when_any(case_id, 'flag')!
			flag := flag_any as bool
			raw := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.fma) | cpu.feature_bit(.f16c) | cpu.feature_bit(.avx512f) | cpu.feature_bit(.avx512dq) | cpu.feature_bit(.avx512bw) | cpu.feature_bit(.avx512vl) | cpu.feature_bit(.avx512vnni)
			f := cpu.synthetic_features(.amd64, raw, flag, flag)
			bool_out = f.has(.f16c)
			bool_sec = f.has(.avx512dq) || f.has(.avx512bw) || f.has(.avx512vl)
				|| f.has(.avx512vnni)
		}
		'synthetic_avx512_sub_requires_f' {
			flag_any := ctx.when_any(case_id, 'flag')!
			flag := flag_any as bool
			// Sub-extensions set without AVX-512F must be stripped even when XCR0 0xE6 is active.
			sub_only := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.avx512dq) | cpu.feature_bit(.avx512bw) | cpu.feature_bit(.avx512vl) | cpu.feature_bit(.avx512vnni)
			f_no_f := cpu.synthetic_features(.amd64, sub_only, true, flag)
			leaked_no_f := f_no_f.has(.avx512dq) || f_no_f.has(.avx512bw) || f_no_f.has(.avx512vl)
				|| f_no_f.has(.avx512vnni)
			// Sub-extensions with AVX-512F but without OS AVX-512 XCR0 (0xE6) must also be stripped.
			with_f := sub_only | cpu.feature_bit(.avx512f)
			f_no_xcr0 := cpu.synthetic_features(.amd64, with_f, true, false)
			leaked_no_xcr0 := f_no_xcr0.has(.avx512f) || f_no_xcr0.has(.avx512dq)
				|| f_no_xcr0.has(.avx512bw) || f_no_xcr0.has(.avx512vl)
				|| f_no_xcr0.has(.avx512vnni)
			bool_out = leaked_no_f || leaked_no_xcr0
		}
		'host_cached_snapshot_parity' {
			f := cpu.features()
			bits1 := cpu.host_feature_bits()
			bits2 := cpu.host_feature_bits()
			all_feats := [
				cpu.Feature.sse42,
				.avx,
				.avx2,
				.fma,
				.f16c,
				.avx512f,
				.avx512dq,
				.avx512bw,
				.avx512vl,
				.avx512vnni,
				.neon,
				.sve,
			]
			defer {
				unsafe { all_feats.free() }
			}
			mut parity := bits1 == bits2 && bits1 == f.bits()
			for i := 0; i < all_feats.len; i++ {
				feat := all_feats[i]
				bit_match := ((bits1 & cpu.feature_bit(feat)) != 0) == f.has(feat)
				if cpu.host_has(feat) != f.has(feat) || !bit_match {
					parity = false
				}
			}
			bool_out = parity
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, []string{})
	}
}

fn test_kernels_cpu_avx512_cached_contract() ! {
	cases := [
		'osxsave-disabled-strips-f16c-and-avx512-subextensions',
		'avx512-subextensions-require-avx512f-and-xcr0-e6',
		'cached-host-feature-bits-matches-features',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-cpu-avx512-cached'
		test:     'tools.drift.tests.kernels_cpu_avx512_cached_drift_test#test_kernels_cpu_avx512_cached_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_kernels_cpu_avx512_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
