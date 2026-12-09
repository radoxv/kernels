module main

import drift_v
import base.errors
import kernels.numeric
import math
import x.json2

fn decode_f64_samples_num(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not a number') }
		}
	}
	return out
}

fn when_f64_num(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	v := ctx.when_any(case_id, key)!
	return match v {
		f64 { v }
		i64 { f64(v) }
		int { f64(v) }
		else { error('when."${key}" is not a number') }
	}
}

fn oracle_pairwise_sum(xs []f64) f64 {
	if xs.len == 0 {
		return 0.0
	}
	if xs.len == 1 {
		return xs[0]
	}
	mid := xs.len / 2
	return oracle_pairwise_sum(xs[..mid]) + oracle_pairwise_sum(xs[mid..])
}

fn fn_x2_minus_2(x f64, _ voidptr) f64 {
	return x * x - 2.0
}

fn fn_tiny_const(_ f64, _ voidptr) f64 {
	return 1e-200
}

fn run_numeric_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut float_out := 0.0
	mut float_sec := 0.0
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''

	match op {
		'sum_compensated_and_inf' {
			s1 := numeric.sum_compensated([1e16, 1.0, -1e16], .reject)!
			s2 := numeric.sum_compensated([1.0, math.inf(1), 2.0], .propagate)!
			text_out = 'cancel=0x${math.f64_bits(s1):016x}|lone_inf=0x${math.f64_bits(s2):016x}'
		}
		'accumulator_atomic_and_overflow' {
			mut a := numeric.new_accumulator(.reject)!
			a.add(1e16)!
			a.add(1.0)!
			a.add(-1e16)!
			mut c1 := 0
			if _ := a.add(math.nan()) {
			} else {
				c1 = errors.code_of(err)
				errors.destroy_error(err)
			}
			s := a.sum()!
			cnt := a.count()

			mut b := numeric.new_accumulator(.reject)!
			b.add(1.0)!
			mut c2 := 0
			for _ in 0 .. 64 {
				if nb := b.merge(b) {
					b = nb
				} else {
					c2 = errors.code_of(err)
					errors.destroy_error(err)
					break
				}
			}

			mut c3 := 0
			uninit := numeric.Accumulator{}
			if _ := uninit.sum() {
			} else {
				c3 = errors.code_of(err)
				errors.destroy_error(err)
			}

			mut c4 := 0
			prop := numeric.new_accumulator(.propagate)!
			if _ := a.merge(prop) {
			} else {
				c4 = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'nan=${c1}|sum=${int(s)}|count=${cnt}|ovf=${c2}|uninit=${c3}|pol=${c4}'
		}
		'dot2_cancellation' {
			a := [1e8, 1.0, -1e8]
			b := [1e8, 1.0, 1e8]
			d := numeric.dot_compensated(a, b, .reject)!
			text_out = '0x${math.f64_bits(d):016x}'
		}
		'sum_pairwise_lengths' {
			mut xs17 := []f64{cap: 17}
			defer {
				unsafe { xs17.free() }
			}
			for i in 0 .. 17 {
				xs17 << if i % 2 == 0 { 1e12 + f64(i) } else { -1e12 + f64(i) * 0.125 }
			}
			p17 := numeric.sum_pairwise(xs17, .reject)!
			o17 := oracle_pairwise_sum(xs17)
			bool_out = math.f64_bits(p17) == math.f64_bits(o17)

			mut xs33 := []f64{cap: 33}
			defer {
				unsafe { xs33.free() }
			}
			for i in 0 .. 33 {
				xs33 << if i % 2 == 0 { 1e12 + f64(i) } else { -1e12 + f64(i) * 0.25 }
			}
			p33 := numeric.sum_pairwise(xs33, .reject)!
			o33 := oracle_pairwise_sum(xs33)
			bool_sec = math.f64_bits(p33) == math.f64_bits(o33)
		}
		'norm_l2_extreme' {
			big := numeric.norm_l2([1e200, 1e200], .reject)!
			small := numeric.norm_l2([1e-200, 1e-200], .reject)!
			exp_big := math.sqrt(2.0) * 1e200
			exp_small := math.sqrt(2.0) * 1e-200
			bool_out = math.is_finite(big) && math.abs(big - exp_big) <= 1e-14 * exp_big
				&& math.is_finite(small) && math.abs(small - exp_small) <= 1e-14 * exp_small

			n_nan := numeric.norm_l2([math.inf(1), math.nan()], .propagate)!
			n_inf := numeric.norm_l2([1.0, math.inf(-1)], .propagate)!
			bool_sec = math.is_nan(n_nan) && math.is_inf(n_inf, 1)
		}
		'variance_ddof' {
			samples := decode_f64_samples_num(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			float_out = numeric.variance(samples, 0, .reject)!
			float_sec = numeric.variance(samples, 1, .reject)!
		}
		'variance_bad_ddof' {
			samples := decode_f64_samples_num(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			ddof := int(ctx.when_int(case_id, 'int_arg')!)
			if _ := numeric.variance(samples, ddof, .reject) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'root_sqrt2_both' {
			lo := when_f64_num(ctx, case_id, 'float_input')!
			hi := when_f64_num(ctx, case_id, 'float_arg')!
			br := numeric.Bracket{
				low:  lo
				high: hi
			}
			r_brent := numeric.root(fn_x2_minus_2, unsafe { nil }, br, numeric.RootOptions{
				method:    .brent
				abs_tol:   1e-14
				rel_tol:   0.0
				max_iters: 100
			})!
			r_bisect := numeric.root(fn_x2_minus_2, unsafe { nil }, br, numeric.RootOptions{
				method:    .bisection
				abs_tol:   1e-14
				rel_tol:   0.0
				max_iters: 100
			})!
			float_out = r_brent.root
			float_sec = r_bisect.root
		}
		'root_tiny_same_sign' {
			br := numeric.Bracket{
				low:  1.0
				high: 2.0
			}
			if _ := numeric.root(fn_tiny_const, unsafe { nil }, br, numeric.RootOptions{
				method:    .brent
				abs_tol:   1e-12
				rel_tol:   0.0
				max_iters: 50
			})
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'numeric_error_codes' {
			mut c1 := 0
			if _ := numeric.sum_compensated([1.0], .unset) {
			} else {
				c1 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c2 := 0
			if _ := numeric.mean([]f64{}, .reject) {
			} else {
				c2 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c3 := 0
			if _ := numeric.dot_compensated([1.0], [1.0, 2.0], .reject) {
			} else {
				c3 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c4 := 0
			if _ := numeric.root(fn_x2_minus_2, unsafe { nil }, numeric.Bracket{
				low:  1.0
				high: 2.0
			}, numeric.RootOptions{
				method:    .brent
				abs_tol:   -1.0
				rel_tol:   0.0
				max_iters: 10
			})
			{
			} else {
				c4 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c5 := 0
			if _ := numeric.root(fn_x2_minus_2, unsafe { nil }, numeric.Bracket{
				low:  1.0
				high: 2.0
			}, numeric.RootOptions{
				method:    .bisection
				abs_tol:   1e-15
				rel_tol:   0.0
				max_iters: 1
			})
			{
			} else {
				c5 = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'pol=${c1}|empty=${c2}|len=${c3}|opts=${c4}|iters=${c5}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	ctx.check_frame(case_id, '{"state": 0}')!

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['float_secondary'] = json2.Any(float_sec)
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

fn test_kernels_numeric_contract() ! {
	cases := [
		'compensated-sum-resists-cancellation-and-lone-inf',
		'accumulator-reject-atomic-and-count-overflow',
		'dot-compensated-dot2-eliminates-cancellation',
		'sum-pairwise-midpoint-deterministic',
		'norm-l2-extreme-and-nan-first-precedence',
		'variance-explicit-ddof-sample-vs-pop',
		'variance-insufficient-samples-for-ddof-rejected',
		'root-brent-and-bisection-find-sqrt2',
		'root-tiny-same-sign-1e-200-rejected',
		'numeric-policy-empty-mismatch-options-maxiters',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-numeric'
		test:     'tools.drift.tests.kernels_numeric_drift_test#test_kernels_numeric_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_numeric_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
