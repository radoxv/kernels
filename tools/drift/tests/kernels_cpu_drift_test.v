module main

import drift_v
import base.errors
import kernels.cpu
import x.json2

fn run_kernels_cpu_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''

	match op {
		'host_probe' {
			f := cpu.features()
			t := cpu.topology()
			bool_out = t.logical_cores >= 1 && f.is_host_verified()
				&& (f.pointer_bits() == 32 || f.pointer_bits() == 64)
			bool_sec = (!f.has(.avx2) || f.os_avx_state())
				&& (!f.has(.avx512f) || (f.os_avx512_state() && f.has(.avx2)))
				&& (!t.physical_known
					|| (t.physical_cores >= 1 && t.physical_cores <= t.logical_cores))
		}
		'synthetic_osxsave_gate' {
			flag_any := ctx.when_any(case_id, 'flag')!
			flag := flag_any as bool
			mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2) | cpu.feature_bit(.fma)
			f := cpu.synthetic_features(.amd64, mask, flag, false)
			bool_out = f.has(.avx2)
			bool_sec = f.has(.fma)
			text_out = 'host=${f.is_host_verified()}'
		}
		'synthetic_avx512_requires_avx2' {
			f := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx512f), true, true)
			bool_out = f.has(.avx512f)
		}
		'choose_kernel_best' {
			flag_any := ctx.when_any(case_id, 'flag')!
			flag := flag_any as bool
			cands := [
				cpu.KernelCandidate{
					id:            1
					name:          'scalar'
					required_mask: 0
					priority:      1
				},
				cpu.KernelCandidate{
					id:            2
					name:          'avx2'
					required_mask: cpu.feature_bit(.avx2)
					priority:      10
				},
			]
			defer {
				unsafe { cands.free() }
			}
			f := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx2), flag, false)
			c := cpu.choose_kernel(f, cands, .best_available)!
			int_out = i64(c.id)
			bool_out = c.used_fallback
		}
		'choose_kernel_force_scalar' {
			cands := [
				cpu.KernelCandidate{
					id:            1
					name:          'scalar'
					required_mask: 0
					priority:      1
				},
				cpu.KernelCandidate{
					id:            2
					name:          'avx2'
					required_mask: cpu.feature_bit(.avx2)
					priority:      10
				},
			]
			defer {
				unsafe { cands.free() }
			}
			f := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx2), true, false)
			c := cpu.choose_kernel(f, cands, .force_scalar)!
			int_out = i64(c.id)
			bool_out = c.used_fallback
		}
		'choose_kernel_unset_policy' {
			cands := [
				cpu.KernelCandidate{
					id:            1
					name:          'scalar'
					required_mask: 0
					priority:      1
				},
			]
			defer {
				unsafe { cands.free() }
			}
			f := cpu.synthetic_features(.amd64, 0, false, false)
			if _ := cpu.choose_kernel(f, cands, .unset) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'choose_kernel_no_fallback' {
			cands := [
				cpu.KernelCandidate{
					id:            2
					name:          'avx2'
					required_mask: cpu.feature_bit(.avx2)
					priority:      10
				},
			]
			defer {
				unsafe { cands.free() }
			}
			f := cpu.synthetic_features(.amd64, cpu.feature_bit(.avx2), true, false)
			if _ := cpu.choose_kernel(f, cands, .best_available) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'choose_kernel_invalid_lists' {
			f := cpu.synthetic_features(.amd64, 0, false, false)
			mut c1 := ''
			empty_cands := []cpu.KernelCandidate{}
			if _ := cpu.choose_kernel(f, empty_cands, .best_available) {
			} else {
				c1 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c2 := ''
			empty_name_cands := [
				cpu.KernelCandidate{
					id:            1
					name:          ''
					required_mask: 0
					priority:      1
				},
			]
			defer {
				unsafe { empty_name_cands.free() }
			}
			if _ := cpu.choose_kernel(f, empty_name_cands, .best_available) {
			} else {
				c2 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut c3 := ''
			dup_cands := [
				cpu.KernelCandidate{
					id:            1
					name:          'a'
					required_mask: 0
					priority:      1
				},
				cpu.KernelCandidate{
					id:            1
					name:          'b'
					required_mask: 0
					priority:      2
				},
			]
			defer {
				unsafe { dup_cands.free() }
			}
			if _ := cpu.choose_kernel(f, dup_cands, .best_available) {
			} else {
				c3 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = '${c1}|${c2}|${c3}'
			unsafe {
				c1.free()
				c2.free()
				c3.free()
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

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
		ctx.record_observation_with_writes(case_id, payload, []string{})
	}
}

fn test_kernels_cpu_contract() ! {
	cases := [
		'host-probe-invariants',
		'synthetic-osxsave-disabled-strips-avx',
		'synthetic-osxsave-enabled-retains-avx',
		'synthetic-avx512-stripped-without-avx2',
		'choose-kernel-selects-highest-eligible',
		'choose-kernel-falls-back-without-osxsave',
		'choose-kernel-force-scalar-policy',
		'choose-kernel-unset-policy-rejected',
		'choose-kernel-missing-fallback-rejected',
		'choose-kernel-duplicate-and-empty-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-cpu'
		test:     'tools.drift.tests.kernels_cpu_drift_test#test_kernels_cpu_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_kernels_cpu_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
