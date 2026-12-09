module decimal

import base.errors

fn assert_err_code(err IError, expected_code int) {
	defer {
		errors.destroy_error(err)
	}
	assert err.code() == expected_code
}

fn assert_fmt_eq(d Decimal, expected string) {
	s := d.format()
	defer {
		unsafe { s.free() }
	}
	assert s == expected
}

fn assert_money_fmt_eq(m Money, expected string) ! {
	s := m.format()!
	defer {
		unsafe { s.free() }
	}
	assert s == expected
}

fn parse_and_format_impl() ! {
	d1 := parse('12.50')!
	assert d1.mantissa() == 1250
	assert d1.scale() == 2
	assert_fmt_eq(d1, '12.50')

	neg_zero := parse('-0.00')!
	assert neg_zero.mantissa() == 0
	assert neg_zero.scale() == 2
	assert neg_zero.is_zero()
	assert !neg_zero.is_negative()
	assert neg_zero.sign() == 0
	assert_fmt_eq(neg_zero, '0.00')

	d_plain_neg_zero := parse('-0')!
	assert d_plain_neg_zero.mantissa() == 0
	assert d_plain_neg_zero.scale() == 0
	assert_fmt_eq(d_plain_neg_zero, '0')

	d_plus := parse('+42')!
	assert d_plus.mantissa() == 42
	assert d_plus.scale() == 0
	assert_fmt_eq(d_plus, '42')

	d_frac := parse('.5')!
	assert d_frac.mantissa() == 5
	assert d_frac.scale() == 1
	assert_fmt_eq(d_frac, '0.5')

	d_neg_frac := parse('-0.0001')!
	assert d_neg_frac.mantissa() == -1
	assert d_neg_frac.scale() == 4
	assert_fmt_eq(d_neg_frac, '-0.0001')

	d_min := parse('-9223372036854775808')!
	assert d_min.mantissa() == min_i64
	assert_fmt_eq(d_min, '-9223372036854775808')

	d_max := parse('9223372036854775807')!
	assert d_max.mantissa() == max_i64
	assert_fmt_eq(d_max, '9223372036854775807')

	bad_syntax := ['', ' ', '+', '-', '.', '+.', '-.', '12.3.4', '1_000', '1e5', ' 1.0', '1.0 ']!
	for s in bad_syntax {
		if _ := parse(s) {
			assert false
		} else {
			assert_err_code(err, err_invalid_syntax)
		}
	}

	if _ := parse('0.1234567890123456789') {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}

	if _ := parse('9223372036854775808') {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}

	if _ := parse('-9223372036854775809') {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}
}

fn test_parse_and_format() {
	parse_and_format_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn normalize_compare_neg_abs_impl() ! {
	d := from_scaled_i64(12500, 3)!
	n := d.normalize()
	assert n.mantissa() == 125
	assert n.scale() == 1
	assert d.equals_numeric(n)

	z := from_scaled_i64(0, 5)!
	zn := z.normalize()
	assert zn.mantissa() == 0
	assert zn.scale() == 0
	assert z.compare(zn) == 0

	a := from_scaled_i64(-150, 2)!
	b := from_scaled_i64(-15, 1)!
	c := from_scaled_i64(-20, 1)!
	assert a.compare(b) == 0
	assert c.compare(a) == -1
	assert a.compare(c) == 1

	d_min := from_i64(min_i64)
	if _ := d_min.neg() {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}
	if _ := d_min.abs() {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}
}

fn test_normalize_compare_neg_abs() {
	normalize_compare_neg_abs_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn round_all_modes_impl() ! {
	p1 := parse('2.25')!
	p2 := parse('2.35')!
	n1 := parse('-2.25')!
	n2 := parse('-2.35')!

	assert_fmt_eq(p1.round(1, .half_even)!, '2.2')
	assert_fmt_eq(p2.round(1, .half_even)!, '2.4')
	assert_fmt_eq(n1.round(1, .half_even)!, '-2.2')
	assert_fmt_eq(n2.round(1, .half_even)!, '-2.4')

	assert_fmt_eq(p1.round(1, .half_up)!, '2.3')
	assert_fmt_eq(n1.round(1, .half_up)!, '-2.3')
	assert_fmt_eq(p1.round(1, .half_down)!, '2.2')
	assert_fmt_eq(n1.round(1, .half_down)!, '-2.2')

	p_tiny := parse('2.21')!
	n_tiny := parse('-2.21')!
	assert_fmt_eq(p_tiny.round(1, .floor)!, '2.2')
	assert_fmt_eq(n_tiny.round(1, .floor)!, '-2.3')
	assert_fmt_eq(p_tiny.round(1, .ceiling)!, '2.3')
	assert_fmt_eq(n_tiny.round(1, .ceiling)!, '-2.2')
	assert_fmt_eq(p_tiny.round(1, .trunc)!, '2.2')
	assert_fmt_eq(n_tiny.round(1, .trunc)!, '-2.2')

	p_exact := parse('2.20')!
	assert_fmt_eq(p_exact.round(1, .exact)!, '2.2')
	if _ := p_tiny.round(1, .exact) {
		assert false
	} else {
		assert_err_code(err, err_inexact)
	}
	if _ := p_tiny.round(1, .unset) {
		assert false
	} else {
		assert_err_code(err, err_invalid_rounding)
	}
	if _ := p_tiny.round(19, .half_even) {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
}

fn test_round_all_modes() {
	round_all_modes_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn format_into_atomicity_impl() ! {
	d := from_scaled_i64(1250, 2)!
	mut small := [u8(0xAA), 0xBB, 0xCC]
	defer {
		unsafe { small.free() }
	}
	if _ := d.format_into(mut small) {
		assert false
	} else {
		assert_err_code(err, err_buffer_too_small)
	}
	assert small[0] == 0xAA
	assert small[1] == 0xBB
	assert small[2] == 0xCC

	mut exact := [u8(0), 0, 0, 0, 0]
	defer {
		unsafe { exact.free() }
	}
	n := d.format_into(mut exact)!
	assert n == 5
	assert exact[0] == `1`
	assert exact[1] == `2`
	assert exact[2] == `.`
	assert exact[3] == `5`
	assert exact[4] == `0`
}

fn test_format_into_atomicity() {
	format_into_atomicity_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn context_arithmetic_and_divide_impl() ! {
	uninit := DecimalContext{}
	assert !uninit.is_valid()
	one := from_i64(1)
	if _ := uninit.add(one, one) {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}
	if _ := uninit.divide(one, from_i64(0)) {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}

	if _ := new_context(19, .half_even) {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
	if _ := new_context(2, .unset) {
		assert false
	} else {
		assert_err_code(err, err_invalid_rounding)
	}

	ctx2_exact := new_context(2, .exact)!
	ctx4_he := new_context(4, .half_even)!
	ctx18_he := new_context(18, .half_even)!

	ten := from_scaled_i64(1000, 2)!
	four := from_scaled_i64(400, 2)!
	zero_s2 := from_scaled_i64(0, 2)!
	three := from_i64(3)
	neg_one := from_i64(-1)

	assert_fmt_eq(ctx2_exact.divide(ten, four)!, '2.50')
	assert_fmt_eq(ctx4_he.divide(one, three)!, '0.3333')
	assert_fmt_eq(ctx4_he.divide(neg_one, three)!, '-0.3333')

	if _ := ctx2_exact.divide(ten, zero_s2) {
		assert false
	} else {
		assert_err_code(err, err_division_by_zero)
	}
	if _ := ctx2_exact.divide(one, three) {
		assert false
	} else {
		assert_err_code(err, err_inexact)
	}

	// Scale diff 36 overflow: 1 / 10^-18 at max_scale = 18
	tiny := from_scaled_i64(1, 18)!
	if _ := ctx18_he.divide(one, tiny) {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}

	// min_i64 / -1 overflows i64
	ctx0_he := new_context(0, .half_even)!
	if _ := ctx0_he.divide(from_i64(min_i64), neg_one) {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}
	min_div_1 := ctx0_he.divide(from_i64(min_i64), one)!
	assert min_div_1.mantissa() == min_i64

	// Negative shift division (shift = -18): tiny / 2 at max_scale = 0 -> 0
	neg_shift := ctx0_he.divide(tiny, from_i64(2))!
	assert neg_shift.mantissa() == 0

	// 2-stage multiplication rounding (drop = 36 > 18): 0.500... * 10^-18 rounded to scale 0
	half := from_scaled_i64(5, 1)!
	mul_tiny := ctx0_he.mul(half, tiny)!
	assert mul_tiny.mantissa() == 0
}

fn test_context_arithmetic_and_divide() {
	context_arithmetic_and_divide_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn currency_and_money_impl() ! {
	eur := new_currency('EUR')!
	usd := new_currency('USD')!
	assert eur.is_valid()
	assert eur.equals(eur)
	assert !eur.equals(usd)
	assert eur.code_bytes() == [u8(`E`), `U`, `R`]!
	code_s := eur.code()!
	assert code_s == 'EUR'
	unsafe { code_s.free() }

	for bad in ['', 'EU', 'EURO', 'eur', 'EU1', 'E R'] {
		if _ := new_currency(bad) {
			assert false
		} else {
			assert_err_code(err, err_invalid_currency)
		}
	}
	if _ := (Currency{}).code() {
		assert false
	} else {
		assert_err_code(err, err_invalid_currency)
	}

	ctx2 := new_context(2, .half_even)!
	m_eur := new_money(parse('10.00')!, eur)!
	m_usd := new_money(parse('5.00')!, usd)!
	if _ := m_eur.add(m_usd, ctx2) {
		assert false
	} else {
		assert_err_code(err, err_currency_mismatch)
	}
	if _ := (Money{}).format() {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}

	mut parts := []Money{len: 3}
	defer {
		unsafe { parts.free() }
	}
	m_eur.split_equal_into(mut parts)!
	assert_fmt_eq(parts[0].amount(), '3.34')
	assert_fmt_eq(parts[1].amount(), '3.33')
	assert_fmt_eq(parts[2].amount(), '3.33')

	m_min := new_money(from_i64(min_i64), eur)!
	mut min_parts := []Money{len: 3}
	defer {
		unsafe { min_parts.free() }
	}
	m_min.split_equal_into(mut min_parts)!
	assert min_parts[0].amount().mantissa() == -3074457345618258603
	assert min_parts[1].amount().mantissa() == -3074457345618258603
	assert min_parts[2].amount().mantissa() == -3074457345618258602

	mut empty_parts := []Money{}
	if _ := m_eur.split_equal_into(mut empty_parts) {
		assert false
	} else {
		assert_err_code(err, err_division_by_zero)
	}

	assert_money_fmt_eq(m_eur, '10.00 EUR')!
	mut small_buf := [u8(0x55), 0x66]
	defer {
		unsafe { small_buf.free() }
	}
	if _ := m_eur.format_into(mut small_buf) {
		assert false
	} else {
		assert_err_code(err, err_buffer_too_small)
	}
	assert small_buf[0] == 0x55
	assert small_buf[1] == 0x66
}

fn test_currency_and_money() {
	currency_and_money_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn phase4_decimal_regressions_impl() ! {
	// Reject trailing decimal point without fractional digits; allow '.5'
	for bad in ['0.', '1.', '5.', '-1.'] {
		if _ := parse(bad) {
			assert false
		} else {
			assert_err_code(err, err_invalid_syntax)
		}
	}
	half := parse('.5')!
	assert_fmt_eq(half, '0.5')

	// DecimalContext.add and sub with rescale + rounding
	ctx2 := new_context(2, .half_even)!
	a1 := parse('1.000')!
	b1 := parse('0.005')!
	assert_fmt_eq(ctx2.add(a1, b1)!, '1.00')
	a2 := parse('1.010')!
	assert_fmt_eq(ctx2.add(a2, b1)!, '1.02')
	assert_fmt_eq(ctx2.sub(a1, b1)!, '1.00')
	assert_fmt_eq(ctx2.sub(a2, b1)!, '1.00')

	// DecimalContext.mul 2-stage (drop > 18) tie & sticky bit vectors
	ctx0_he := new_context(0, .half_even)!
	one_s18 := from_scaled_i64(1_000_000_000_000_000_000, 18)!
	half_s18 := from_scaled_i64(500_000_000_000_000_000, 18)!
	one_half_s18 := from_scaled_i64(1_500_000_000_000_000_000, 18)!
	just_over_half_s18 := from_scaled_i64(500_000_000_000_000_001, 18)!
	assert ctx0_he.mul(half_s18, one_s18)!.mantissa() == 0
	assert ctx0_he.mul(one_half_s18, one_s18)!.mantissa() == 2
	assert ctx0_he.mul(just_over_half_s18, one_s18)!.mantissa() == 1

	// DecimalContext.divide den_hi != 0 path under .ceiling and .floor
	ctx0_ceil := new_context(0, .ceiling)!
	ctx0_floor := new_context(0, .floor)!
	big_tiny := from_scaled_i64(max_i64, 18)!
	assert ctx0_ceil.divide(big_tiny, from_i64(19))!.mantissa() == 1
	assert ctx0_floor.divide(big_tiny, from_i64(19))!.mantissa() == 0

	// Money.sub and Money.mul_decimal (positive, negative, currency mismatch, uninitialized)
	eur := new_currency('EUR')!
	usd := new_currency('USD')!
	m1 := new_money(parse('10.50')!, eur)!
	m2 := new_money(parse('3.25')!, eur)!
	m_usd := new_money(parse('1.00')!, usd)!
	assert_money_fmt_eq(m1.sub(m2, ctx2)!, '7.25 EUR')!
	assert_money_fmt_eq(m2.sub(m1, ctx2)!, '-7.25 EUR')!
	assert_money_fmt_eq(m1.mul_decimal(parse('1.5')!, ctx2)!, '15.75 EUR')!
	assert_money_fmt_eq(m1.mul_decimal(parse('-2')!, ctx2)!, '-21.00 EUR')!
	if _ := m1.sub(m_usd, ctx2) {
		assert false
	} else {
		assert_err_code(err, err_currency_mismatch)
	}
	if _ := (Money{}).sub(m1, ctx2) {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}
	if _ := (Money{}).mul_decimal(parse('2')!, ctx2) {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}
}

fn test_phase4_decimal_regressions() {
	phase4_decimal_regressions_impl() or {
		unsafe { err.free() }
		assert false
	}
}
