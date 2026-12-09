module main

import drift_v
import base.errors
import kernels.decimal
import x.json2

fn run_decimal_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut bool_out := false
	mut text_out := ''
	mut observed_writes := []string{}
	mut has_frame := false

	match op {
		'parse_scale_and_neg_zero' {
			t1 := ctx.when_str(case_id, 'text_arg')!
			t2 := ctx.when_str(case_id, 'text_secondary')!
			d1 := decimal.parse(t1)!
			d2 := decimal.parse(t2)!
			s1 := d1.format()
			s2 := d2.format()
			text_out = '${d1.mantissa()}:${d1.scale()}:${s1}|${d2.mantissa()}:${d2.scale()}:${s2}'
			unsafe {
				s1.free()
				s2.free()
			}
			has_frame = true
		}
		'parse_format' {
			t := ctx.when_str(case_id, 'text_arg')!
			if _ := decimal.parse(t) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			has_frame = true
		}
		'round_half_even_ties' {
			a := decimal.parse('2.25')!.round(1, .half_even)!
			b := decimal.parse('2.35')!.round(1, .half_even)!
			c := decimal.parse('-2.25')!.round(1, .half_even)!
			d := decimal.parse('-2.35')!.round(1, .half_even)!
			sa := a.format()
			sb := b.format()
			sc := c.format()
			sd := d.format()
			text_out = '${sa}|${sb}|${sc}|${sd}'
			unsafe {
				sa.free()
				sb.free()
				sc.free()
				sd.free()
			}
			has_frame = true
		}
		'divide_success' {
			ctx_ex := decimal.new_context(2, .exact)!
			ctx_he := decimal.new_context(4, .half_even)!
			q1 := ctx_ex.divide(decimal.from_i64(10), decimal.from_i64(4))!
			q2 := ctx_he.divide(decimal.from_i64(1), decimal.from_i64(3))!
			q3 := ctx_he.divide(decimal.from_i64(-1), decimal.from_i64(3))!
			s1 := q1.format()
			s2 := q2.format()
			s3 := q3.format()
			text_out = 'exact=${s1}|half_even=${s2}|neg_half_even=${s3}'
			unsafe {
				s1.free()
				s2.free()
				s3.free()
			}
			has_frame = true
		}
		'divide_error' {
			a_str := ctx.when_str(case_id, 'text_arg')!
			b_str := ctx.when_str(case_id, 'text_secondary')!
			scale := u8(ctx.when_int(case_id, 'int_arg')!)
			flag := ctx.when_any(case_id, 'flag')! as bool
			mode := if flag { decimal.RoundingMode.half_even } else { decimal.RoundingMode.exact }
			dctx := decimal.new_context(scale, mode)!
			a := decimal.parse(a_str)!
			b := decimal.parse(b_str)!
			if _ := dctx.divide(a, b) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			has_frame = true
		}
		'divide_inexact_and_overflow' {
			ctx_ex := decimal.new_context(2, .exact)!
			mut c1 := 0
			if _ := ctx_ex.divide(decimal.from_i64(1), decimal.from_i64(3)) {
			} else {
				c1 = errors.code_of(err)
				errors.destroy_error(err)
			}
			ctx_max := decimal.new_context(decimal.max_decimal_scale, .half_even)!
			big := decimal.from_scaled_i64(max_i64, 0)!
			tiny := decimal.from_scaled_i64(1, decimal.max_decimal_scale)!
			mut c2 := 0
			if _ := ctx_max.divide(big, tiny) {
			} else {
				c2 = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'inexact=${c1}|overflow=${c2}'
			has_frame = true
		}
		'money_add' {
			c_a := decimal.new_currency(ctx.when_str(case_id, 'text_arg')!)!
			c_b := decimal.new_currency(ctx.when_str(case_id, 'text_secondary')!)!
			m_a := decimal.new_money(decimal.from_i64(10), c_a)!
			m_b := decimal.new_money(decimal.from_i64(10), c_b)!
			dctx := decimal.new_context(2, .exact)!
			if _ := m_a.add(m_b, dctx) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			has_frame = true
		}
		'money_split' {
			amt := decimal.parse(ctx.when_str(case_id, 'text_arg')!)!
			n := int(ctx.when_int(case_id, 'int_arg')!)
			eur := decimal.new_currency('EUR')!
			m := decimal.new_money(amt, eur)!
			mut parts := []decimal.Money{len: n}
			defer {
				unsafe { parts.free() }
			}
			m.split_equal_into(mut parts)!
			s0 := parts[0].amount().format()
			s1 := parts[1].amount().format()
			s2 := parts[2].amount().format()
			text_out = '${s0},${s1},${s2}'
			unsafe {
				s0.free()
				s1.free()
				s2.free()
			}
			dctx := decimal.new_context(amt.scale(), .exact)!
			sum01 := parts[0].add(parts[1], dctx)!
			sum_all := sum01.add(parts[2], dctx)!
			bool_out = sum_all.amount().equals_numeric(m.amount())
			observed_writes = ['out']
		}
		'money_split_min_i64' {
			amt := decimal.from_scaled_i64(min_i64, 0)!
			eur := decimal.new_currency('EUR')!
			m := decimal.new_money(amt, eur)!
			mut parts := []decimal.Money{len: 3}
			defer {
				unsafe { parts.free() }
			}
			m.split_equal_into(mut parts)!
			s0 := parts[0].amount().format()
			s1 := parts[1].amount().format()
			s2 := parts[2].amount().format()
			text_out = '${s0},${s1},${s2}'
			unsafe {
				s0.free()
				s1.free()
				s2.free()
			}
			dctx := decimal.new_context(0, .exact)!
			sum01 := parts[0].add(parts[1], dctx)!
			sum_all := sum01.add(parts[2], dctx)!
			bool_out = sum_all.amount().equals_numeric(m.amount())
			observed_writes = ['out']
		}
		'decimal_error_codes' {
			mut c1 := 0
			if _ := decimal.from_scaled_i64(1, 19) {
			} else {
				c1 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c2 := 0
			if _ := decimal.new_context(2, .unset) {
			} else {
				c2 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c3 := 0
			if _ := decimal.new_currency('eu') {
			} else {
				c3 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c4 := 0
			uninit := decimal.DecimalContext{}
			if _ := uninit.add(decimal.from_i64(1), decimal.from_i64(2)) {
			} else {
				c4 = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c5 := 0
			mut small_buf := []u8{len: 2}
			defer {
				unsafe { small_buf.free() }
			}
			if _ := decimal.from_i64(12345).format_into(mut small_buf) {
			} else {
				c5 = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'scale=${c1}|round=${c2}|curr=${c3}|uninit=${c4}|buf=${c5}'
			has_frame = true
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	if has_frame {
		ctx.check_frame(case_id, '{"out": 0}')!
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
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

fn test_kernels_decimal_contract() ! {
	cases := [
		'parse-preserves-scale-and-canonicalizes-neg-zero',
		'parse-malformed-rejected',
		'round-half-even-positive-and-negative-ties',
		'divide-exact-and-rounded-success',
		'divide-by-zero-rejected',
		'divide-exact-inexact-and-overflow-precedence',
		'money-currency-mismatch-rejected',
		'money-split-equal-conserves-total',
		'money-split-min-i64-exact-conservation',
		'decimal-policy-currency-and-buffer-errors',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-decimal'
		test:     'tools.drift.tests.kernels_decimal_drift_test#test_kernels_decimal_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_decimal_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
