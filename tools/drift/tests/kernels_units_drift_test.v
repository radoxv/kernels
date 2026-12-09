module main

import drift_v
import base.errors
import kernels.units
import math
import time
import x.json2

fn when_f64_units(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	v := ctx.when_any(case_id, key)!
	return match v {
		f64 { v }
		i64 { f64(v) }
		int { f64(v) }
		else { error('when."${key}" is not a number') }
	}
}

fn run_units_case(mut ctx drift_v.DriftContext, case_id string) ! {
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
		'convert_compatible' {
			km_val := when_f64_units(ctx, case_id, 'float_input')!
			f_val := when_f64_units(ctx, case_id, 'float_arg')!
			q_m := units.new_quantity(km_val, units.unit_kilometer())!.convert(units.unit_meter())!
			q_k := units.new_quantity(f_val, units.unit_fahrenheit())!.convert(units.unit_kelvin())!
			float_out = q_m.value()
			float_sec = q_k.value()
		}
		'convert_incompatible' {
			v := when_f64_units(ctx, case_id, 'float_input')!
			q := units.new_quantity(v, units.unit_meter())!
			if _ := q.convert(units.unit_second()) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'affine_both_orders' {
			v := when_f64_units(ctx, case_id, 'float_input')!
			c := units.new_quantity(v, units.unit_celsius())!
			k := units.new_quantity(v, units.unit_kelvin())!
			mut c1 := 0
			if _ := c.add(k) {
			} else {
				c1 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c2 := 0
			if _ := k.add(c) {
			} else {
				c2 = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'lhs=${c1}|rhs=${c2}'
		}
		'invalid_unit_and_nan' {
			mut c1 := 0
			if _ := units.new_quantity(1.0, units.Unit{}) {
			} else {
				c1 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c2 := 0
			if _ := units.new_quantity(math.nan(), units.unit_meter()) {
			} else {
				c2 = errors.code_of(err)
				errors.destroy_error(err)
			}
			q1 := units.new_quantity(1.0, units.unit_meter())!
			q0 := units.new_quantity(0.0, units.unit_second())!
			mut c3 := 0
			if _ := q1.div(q0) {
			} else {
				c3 = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'unit=${c1}|nan=${c2}|div0=${c3}'
		}
		'bytes_iec_vs_si' {
			n := u64(ctx.when_int(case_id, 'int_input')!)
			b1 := units.mib(n)!.count()
			b2 := units.mb(n)!.count()
			text_out = 'mib=${b1}|mb=${b2}'
		}
		'bytes_overflow' {
			if _ := units.tib(max_u64) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'duration_overflow_edges' {
			mut c1 := 0
			if _ := units.duration_add_checked(time.Duration(max_i64), time.Duration(1)) {
			} else {
				c1 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c2 := 0
			if _ := units.duration_scale_checked(time.Duration(min_i64), -1) {
			} else {
				c2 = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'add=${c1}|neg_min=${c2}'
		}
		'rate_scale_max_f64' {
			r := units.new_rate(math.max_f64, time.Duration(1))!
			s := r.scale_over(time.Duration(1))!
			bool_out = s == math.max_f64 && math.is_finite(s)
			if _ := r.per_second() {
				bool_sec = false
			} else {
				bool_sec = errors.code_of(err) == units.err_nan_or_inf
				errors.destroy_error(err)
			}
		}
		'rate_invalid_period' {
			amt := when_f64_units(ctx, case_id, 'float_input')!
			period := ctx.when_int(case_id, 'int_input')!
			if _ := units.new_rate(amt, time.Duration(period)) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'quantity_mul_div' {
			a := when_f64_units(ctx, case_id, 'float_input')!
			b := when_f64_units(ctx, case_id, 'float_arg')!
			q := units.new_quantity(a, units.unit_meter())!.div(units.new_quantity(b,
				units.unit_second())!)!
			d := q.unit().dimension()
			float_out = q.value()
			text_out = 'L=${d.length},T=${d.time}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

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

fn test_kernels_units_contract() ! {
	cases := [
		'convert-km-and-celsius-and-fahrenheit',
		'convert-incompatible-dimensions-rejected',
		'affine-op-both-operand-orders-rejected',
		'invalid-unit-and-nan-quantity-rejected',
		'bytes-binary-vs-decimal-distinct',
		'bytes-overflow-and-underflow-rejected',
		'duration-add-and-min-i64-scale-overflow-rejected',
		'rate-scale-over-avoids-spurious-per-second-overflow',
		'rate-non-positive-period-rejected',
		'quantity-algebra-mul-and-div-dimensions',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-units'
		test:     'tools.drift.tests.kernels_units_drift_test#test_kernels_units_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_units_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
