// Module decimal provides exact base-10 scaled decimal arithmetic (mantissa * 10^(-scale),
// scale in 0..18) using 128-bit intermediate integer math via math.bits, explicit rounding
// policies, and ISO-4217 Currency/Money types. Never uses f64 for monetary arithmetic.
module decimal

import base.errors
import math.bits as mbits

// Local stable error codes for module kernels.decimal (20700..20799).
pub const err_invalid_syntax = 20701
pub const err_invalid_scale = 20702
pub const err_invalid_rounding = 20703
pub const err_overflow = 20704
pub const err_division_by_zero = 20705
pub const err_inexact = 20706
pub const err_invalid_currency = 20707
pub const err_currency_mismatch = 20708
pub const err_uninitialized = 20709
pub const err_buffer_too_small = 20710

// max_decimal_scale is the maximum fractional digit scale supported by Decimal (18).
pub const max_decimal_scale = u8(18)

// RoundingMode specifies explicit decimal rounding policy. Zero value .unset fails closed.
pub enum RoundingMode {
	unset
	half_even
	half_up
	half_down
	floor
	ceiling
	trunc
	exact
}

const min_i64_mag = u64(1) << 63

const pow10_table = [
	u64(1),
	u64(10),
	u64(100),
	u64(1000),
	u64(10000),
	u64(100000),
	u64(1000000),
	u64(10000000),
	u64(100000000),
	u64(1000000000),
	u64(10000000000),
	u64(100000000000),
	u64(1000000000000),
	u64(10000000000000),
	u64(100000000000000),
	u64(1000000000000000),
	u64(10000000000000000),
	u64(100000000000000000),
	u64(1000000000000000000),
]!

struct U128 {
	hi u64
	lo u64
}

fn abs_i64_to_u64(v i64) u64 {
	if v >= 0 {
		return u64(v)
	}
	return u64(0) - u64(v)
}

fn signed_from_mag(mag u64, neg bool) !i64 {
	if !neg {
		if mag > u64(max_i64) {
			return errors.new_literal(err_overflow, .invalid_input, 'decimal overflow')
		}
		return i64(mag)
	}
	if mag == 0 {
		return 0
	}
	if mag > min_i64_mag {
		return errors.new_literal(err_overflow, .invalid_input, 'decimal overflow')
	}
	if mag == min_i64_mag {
		return min_i64
	}
	return -i64(mag)
}

fn pow10_u64(exp u8) u64 {
	if int(exp) >= pow10_table.len {
		return 0
	}
	return pow10_table[int(exp)]
}

fn u128_cmp(a U128, b U128) int {
	if a.hi < b.hi {
		return -1
	}
	if a.hi > b.hi {
		return 1
	}
	if a.lo < b.lo {
		return -1
	}
	if a.lo > b.lo {
		return 1
	}
	return 0
}

fn u128_add(a U128, b U128) (U128, u64) {
	lo, c := mbits.add_64(a.lo, b.lo, 0)
	hi, c2 := mbits.add_64(a.hi, b.hi, c)
	return U128{
		hi: hi
		lo: lo
	}, c2
}

fn u128_sub(a U128, b U128) U128 {
	lo, borrow := mbits.sub_64(a.lo, b.lo, 0)
	hi, _ := mbits.sub_64(a.hi, b.hi, borrow)
	return U128{
		hi: hi
		lo: lo
	}
}

fn u128_div_u64(n U128, d u64) (U128, u64) {
	if n.hi < d {
		q_lo, rem := mbits.div_64(n.hi, n.lo, d)
		return U128{
			hi: 0
			lo: q_lo
		}, rem
	}
	q_hi := n.hi / d
	rem_hi := n.hi % d
	q_lo, rem := mbits.div_64(rem_hi, n.lo, d)
	return U128{
		hi: q_hi
		lo: q_lo
	}, rem
}

fn apply_rounding_parts(q u64, is_zero_rem bool, is_half bool, gt_half bool, neg bool, mode RoundingMode) !(u64, bool) {
	if is_zero_rem {
		return q, false
	}
	if mode == .exact {
		return errors.new_literal(err_inexact, .invalid_input, 'inexact decimal rounding')
	}
	inc := match mode {
		.trunc { false }
		.floor { neg }
		.ceiling { !neg }
		.half_up { gt_half || is_half }
		.half_down { gt_half }
		.half_even { gt_half || (is_half && (q & 1) == 1) }
		.unset {
			return errors.new_literal(err_invalid_rounding, .invalid_input, 'unset rounding mode')
		}
		.exact { false }
	}
	if inc {
		if q == max_u64 {
			return errors.new_literal(err_overflow, .invalid_input, 'decimal rounding overflow')
		}
		return q + 1, true
	}
	return q, false
}

fn apply_rounding(q u64, rem u64, divisor u64, neg bool, mode RoundingMode) !(u64, bool) {
	if rem == 0 {
		return q, false
	}
	half := divisor / 2
	is_half := (divisor % 2 == 0) && (rem == half)
	gt_half := rem > half
	return apply_rounding_parts(q, false, is_half, gt_half, neg, mode)
}

fn format_stack(d Decimal, mut tmp [40]u8) int {
	neg := d.m < 0
	mut v := abs_i64_to_u64(d.m)
	mut rev := [24]u8{}
	mut n_digits := 0
	if v == 0 {
		rev[0] = `0`
		n_digits = 1
	} else {
		for v > 0 {
			rev[n_digits] = u8(`0` + v % 10)
			n_digits++
			v /= 10
		}
	}
	mut pos := 0
	if neg {
		tmp[pos] = `-`
		pos++
	}
	if d.s == 0 {
		for i in 0 .. n_digits {
			tmp[pos] = rev[n_digits - 1 - i]
			pos++
		}
		return pos
	}
	scale := int(d.s)
	if n_digits <= scale {
		tmp[pos] = `0`
		pos++
		tmp[pos] = `.`
		pos++
		zeros := scale - n_digits
		for _ in 0 .. zeros {
			tmp[pos] = `0`
			pos++
		}
		for i in 0 .. n_digits {
			tmp[pos] = rev[n_digits - 1 - i]
			pos++
		}
		return pos
	}
	int_digits := n_digits - scale
	for i in 0 .. int_digits {
		tmp[pos] = rev[n_digits - 1 - i]
		pos++
	}
	tmp[pos] = `.`
	pos++
	for i in 0 .. scale {
		tmp[pos] = rev[n_digits - 1 - int_digits - i]
		pos++
	}
	return pos
}

// Decimal represents an exact scaled base-10 integer (mantissa * 10^(-scale), 0 <= scale <= 18).
// Value type (0 heap allocations). Zero value Decimal{} represents exact 0 with scale 0.
pub struct Decimal {
	m i64
	s u8
}

// from_i64 constructs an exact Decimal with scale 0.
pub fn from_i64(n i64) Decimal {
	return Decimal{
		m: n
		s: 0
	}
}

// from_scaled_i64 constructs a Decimal from an explicit mantissa and scale in 0..18.
pub fn from_scaled_i64(mantissa i64, scale u8) !Decimal {
	if scale > max_decimal_scale {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'decimal scale exceeds max_decimal_scale')
	}
	return Decimal{
		m: mantissa
		s: scale
	}
}

// parse parses a strict base-10 decimal string (preserving fractional scale).
pub fn parse(text string) !Decimal {
	if text == '' {
		return errors.new_literal(err_invalid_syntax, .invalid_input, 'empty decimal string')
	}
	mut idx := 0
	mut neg := false
	first := text[0]
	if first == `-` {
		neg = true
		idx = 1
	} else if first == `+` {
		idx = 1
	}
	max_mag := if neg { min_i64_mag } else { u64(max_i64) }
	mut mag := u64(0)
	mut scale := u8(0)
	mut seen_dot := false
	mut digits := 0
	mut frac_digits := 0
	for idx < text.len {
		ch := text[idx]
		if ch == `.` {
			if seen_dot {
				return errors.new_literal(err_invalid_syntax, .invalid_input, 'multiple decimal points')
			}
			seen_dot = true
		} else if ch >= `0` && ch <= `9` {
			digits++
			if seen_dot {
				if scale >= max_decimal_scale {
					return errors.new_literal(err_invalid_scale, .invalid_input, 'decimal scale exceeds max_decimal_scale')
				}
				scale++
				frac_digits++
			}
			d := u64(ch - `0`)
			if mag > max_mag / 10 || mag * 10 > max_mag - d {
				return errors.new_literal(err_overflow, .invalid_input, 'decimal mantissa overflow')
			}
			mag = mag * 10 + d
		} else {
			return errors.new_literal(err_invalid_syntax, .invalid_input, 'invalid character in decimal string')
		}
		idx++
	}
	if digits == 0 {
		return errors.new_literal(err_invalid_syntax, .invalid_input, 'decimal string contains no digits')
	}
	if seen_dot && frac_digits == 0 {
		return errors.new_literal(err_invalid_syntax, .invalid_input, 'decimal point requires trailing digits')
	}
	if mag == 0 {
		return Decimal{
			m: 0
			s: scale
		}
	}
	m := signed_from_mag(mag, neg)!
	return Decimal{
		m: m
		s: scale
	}
}

// mantissa returns the scaled signed integer mantissa.
pub fn (d Decimal) mantissa() i64 {
	return d.m
}

// scale returns the fractional scale (0..18).
pub fn (d Decimal) scale() u8 {
	return d.s
}

// is_zero reports whether d equals numeric zero.
pub fn (d Decimal) is_zero() bool {
	return d.m == 0
}

// is_negative reports whether d < 0.
pub fn (d Decimal) is_negative() bool {
	return d.m < 0
}

// sign returns -1, 0, or +1.
pub fn (d Decimal) sign() int {
	if d.m < 0 {
		return -1
	}
	if d.m > 0 {
		return 1
	}
	return 0
}

// neg returns -d, failing with err_overflow on min_i64.
pub fn (d Decimal) neg() !Decimal {
	if d.m == min_i64 {
		return errors.new_literal(err_overflow, .invalid_input, 'decimal negation overflow')
	}
	return Decimal{
		m: -d.m
		s: d.s
	}
}

// abs returns |d|, failing with err_overflow on min_i64.
pub fn (d Decimal) abs() !Decimal {
	if d.m < 0 {
		return d.neg()
	}
	return d
}

// normalize strips trailing fractional zeros (0.00 -> 0).
pub fn (d Decimal) normalize() Decimal {
	if d.m == 0 {
		return Decimal{
			m: 0
			s: 0
		}
	}
	mut m := d.m
	mut s := d.s
	for s > 0 && (m % 10) == 0 {
		m /= 10
		s--
	}
	return Decimal{
		m: m
		s: s
	}
}

// compare returns -1, 0, or +1 under exact numeric ordering.
pub fn (d Decimal) compare(other Decimal) int {
	if d.m == 0 && other.m == 0 {
		return 0
	}
	if d.m < 0 && other.m >= 0 {
		return -1
	}
	if d.m >= 0 && other.m < 0 {
		return 1
	}
	a_mag := abs_i64_to_u64(d.m)
	b_mag := abs_i64_to_u64(other.m)
	mut a_128 := U128{
		hi: 0
		lo: a_mag
	}
	mut b_128 := U128{
		hi: 0
		lo: b_mag
	}
	if d.s < other.s {
		hi, lo := mbits.mul_64(a_mag, pow10_u64(other.s - d.s))
		a_128 = U128{
			hi: hi
			lo: lo
		}
	} else if other.s < d.s {
		hi, lo := mbits.mul_64(b_mag, pow10_u64(d.s - other.s))
		b_128 = U128{
			hi: hi
			lo: lo
		}
	}
	cmp := u128_cmp(a_128, b_128)
	if d.m < 0 {
		return -cmp
	}
	return cmp
}

// equals_numeric reports whether d and other represent the exact same numerical value.
pub fn (d Decimal) equals_numeric(other Decimal) bool {
	return d.compare(other) == 0
}

// round rescales d to target_scale using explicit RoundingMode.
pub fn (d Decimal) round(target_scale u8, mode RoundingMode) !Decimal {
	if target_scale > max_decimal_scale {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'target scale exceeds max_decimal_scale')
	}
	if mode == .unset {
		return errors.new_literal(err_invalid_rounding, .invalid_input, 'unset rounding mode')
	}
	if target_scale == d.s {
		return d
	}
	neg := d.m < 0
	mag := abs_i64_to_u64(d.m)
	if target_scale > d.s {
		if mag == 0 {
			return Decimal{
				m: 0
				s: target_scale
			}
		}
		hi, lo := mbits.mul_64(mag, pow10_u64(target_scale - d.s))
		if hi != 0 {
			return errors.new_literal(err_overflow, .invalid_input, 'decimal scale-up overflow')
		}
		m := signed_from_mag(lo, neg)!
		return Decimal{
			m: m
			s: target_scale
		}
	}
	div := pow10_u64(d.s - target_scale)
	q := mag / div
	rem := mag % div
	q_rounded, _ := apply_rounding(q, rem, div, neg, mode)!
	m := signed_from_mag(q_rounded, neg)!
	return Decimal{
		m: m
		s: target_scale
	}
}

// format_into writes canonical base-10 text into buf (0 heap allocations, atomic on small buffer).
pub fn (d Decimal) format_into(mut buf []u8) !int {
	mut tmp := [40]u8{}
	needed := format_stack(d, mut tmp)
	if buf.len < needed {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'buffer too small for formatted decimal')
	}
	for i in 0 .. needed {
		buf[i] = tmp[i]
	}
	return needed
}

// format returns a newly allocated canonical base-10 string (caller frees under -gc none).
pub fn (d Decimal) format() string {
	mut tmp := [40]u8{}
	needed := format_stack(d, mut tmp)
	unsafe {
		mut raw := malloc_noscan(needed + 1)
		for i in 0 .. needed {
			raw[i] = tmp[i]
		}
		raw[needed] = 0
		return tos(raw, needed)
	}
}

// DecimalContext holds explicit scale and rounding policy for decimal arithmetic.
// Zero value DecimalContext{} is invalid (is_valid() == false) and fails closed.
pub struct DecimalContext {
	max_s       u8
	round_mode  RoundingMode
	initialized bool
}

// new_context constructs a validated DecimalContext.
pub fn new_context(max_scale u8, rounding RoundingMode) !DecimalContext {
	if max_scale > max_decimal_scale {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'max_scale exceeds max_decimal_scale')
	}
	if rounding == .unset {
		return errors.new_literal(err_invalid_rounding, .invalid_input, 'unset rounding mode')
	}
	return DecimalContext{
		max_s:       max_scale
		round_mode:  rounding
		initialized: true
	}
}

// is_valid reports whether c was constructed via new_context.
pub fn (c DecimalContext) is_valid() bool {
	return c.initialized && c.round_mode != .unset && c.max_s <= max_decimal_scale
}

// max_scale returns the configured maximum scale.
pub fn (c DecimalContext) max_scale() u8 {
	return c.max_s
}

// rounding returns the configured RoundingMode.
pub fn (c DecimalContext) rounding() RoundingMode {
	return c.round_mode
}

fn (c DecimalContext) add_signed(a Decimal, b_m i64, b_s u8, b_neg_in bool) !Decimal {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized decimal context')
	}
	a_mag := abs_i64_to_u64(a.m)
	b_mag := abs_i64_to_u64(b_m)
	a_neg := a.m < 0
	b_neg := if b_mag == 0 { false } else { b_neg_in }
	work_scale := if a.s >= b_s { a.s } else { b_s }
	a_hi, a_lo := mbits.mul_64(a_mag, pow10_u64(work_scale - a.s))
	b_hi, b_lo := mbits.mul_64(b_mag, pow10_u64(work_scale - b_s))
	a_128 := U128{
		hi: a_hi
		lo: a_lo
	}
	b_128 := U128{
		hi: b_hi
		lo: b_lo
	}
	mut sum_128 := U128{}
	mut res_neg := false
	if a_neg == b_neg {
		s, _ := u128_add(a_128, b_128)
		sum_128 = s
		res_neg = a_neg
	} else {
		cmp := u128_cmp(a_128, b_128)
		if cmp == 0 {
			out_s := if work_scale <= c.max_s { work_scale } else { c.max_s }
			return Decimal{
				m: 0
				s: out_s
			}
		} else if cmp > 0 {
			sum_128 = u128_sub(a_128, b_128)
			res_neg = a_neg
		} else {
			sum_128 = u128_sub(b_128, a_128)
			res_neg = b_neg
		}
	}
	if work_scale <= c.max_s {
		if sum_128.hi != 0 {
			return errors.new_literal(err_overflow, .invalid_input, 'decimal addition overflow')
		}
		m := signed_from_mag(sum_128.lo, res_neg)!
		return Decimal{
			m: m
			s: work_scale
		}
	}
	div := pow10_u64(work_scale - c.max_s)
	q_128, rem := u128_div_u64(sum_128, div)
	if q_128.hi != 0 {
		return errors.new_literal(err_overflow, .invalid_input, 'decimal addition overflow')
	}
	q_rounded, _ := apply_rounding(q_128.lo, rem, div, res_neg, c.round_mode)!
	m := signed_from_mag(q_rounded, res_neg)!
	return Decimal{
		m: m
		s: c.max_s
	}
}

// add computes checked exact decimal addition under context c.
pub fn (c DecimalContext) add(a Decimal, b Decimal) !Decimal {
	return c.add_signed(a, b.m, b.s, b.m < 0)
}

// sub computes checked exact decimal subtraction under context c.
pub fn (c DecimalContext) sub(a Decimal, b Decimal) !Decimal {
	return c.add_signed(a, b.m, b.s, !(b.m < 0))
}

// mul computes checked exact 128-bit decimal multiplication under context c.
pub fn (c DecimalContext) mul(a Decimal, b Decimal) !Decimal {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized decimal context')
	}
	a_mag := abs_i64_to_u64(a.m)
	b_mag := abs_i64_to_u64(b.m)
	neg := (a.m < 0) != (b.m < 0)
	prod_scale := int(a.s) + int(b.s)
	target_scale := if prod_scale <= int(c.max_s) { u8(prod_scale) } else { c.max_s }
	if a_mag == 0 || b_mag == 0 {
		return Decimal{
			m: 0
			s: target_scale
		}
	}
	prod_hi, prod_lo := mbits.mul_64(a_mag, b_mag)
	prod := U128{
		hi: prod_hi
		lo: prod_lo
	}
	if prod_scale <= int(c.max_s) {
		if prod.hi != 0 {
			return errors.new_literal(err_overflow, .invalid_input, 'decimal multiplication overflow')
		}
		m := signed_from_mag(prod.lo, neg)!
		return Decimal{
			m: m
			s: u8(prod_scale)
		}
	}
	drop := prod_scale - int(c.max_s)
	if drop <= int(max_decimal_scale) {
		div := pow10_u64(u8(drop))
		q_128, rem := u128_div_u64(prod, div)
		if q_128.hi != 0 {
			return errors.new_literal(err_overflow, .invalid_input, 'decimal multiplication overflow')
		}
		q_rounded, _ := apply_rounding(q_128.lo, rem, div, neg, c.round_mode)!
		m := signed_from_mag(q_rounded, neg)!
		return Decimal{
			m: m
			s: c.max_s
		}
	}
	div1 := pow10_u64(max_decimal_scale)
	div2 := pow10_u64(u8(drop - int(max_decimal_scale)))
	q1, rem1 := u128_div_u64(prod, div1)
	q2, rem2 := u128_div_u64(q1, div2)
	if q2.hi != 0 {
		return errors.new_literal(err_overflow, .invalid_input, 'decimal multiplication overflow')
	}
	half2 := div2 / 2
	is_zero_rem := rem2 == 0 && rem1 == 0
	is_half := rem2 == half2 && rem1 == 0
	gt_half := rem2 > half2 || (rem2 == half2 && rem1 > 0)
	q_rounded, _ := apply_rounding_parts(q2.lo, is_zero_rem, is_half, gt_half, neg, c.round_mode)!
	m := signed_from_mag(q_rounded, neg)!
	return Decimal{
		m: m
		s: c.max_s
	}
}

// divide computes exact decimal division at scale c.max_scale under c.rounding.
// Rejects zero divisor (err_division_by_zero), overflow (err_overflow), and .exact inexactness (err_inexact).
pub fn (c DecimalContext) divide(a Decimal, b Decimal) !Decimal {
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized decimal context')
	}
	if b.is_zero() {
		return errors.new_literal(err_division_by_zero, .invalid_input, 'decimal division by zero')
	}
	if a.is_zero() {
		return Decimal{
			m: 0
			s: c.max_s
		}
	}
	num_mag := abs_i64_to_u64(a.m)
	den_mag := abs_i64_to_u64(b.m)
	neg := (a.m < 0) != (b.m < 0)
	shift := int(c.max_s) + int(b.s) - int(a.s)
	if shift >= 0 {
		max_unrounded := if neg { min_i64_mag } else { u64(max_i64) }
		mut q := num_mag / den_mag
		if q > max_unrounded {
			return errors.new_literal(err_overflow, .invalid_input, 'decimal division overflow')
		}
		mut rem := num_mag % den_mag
		for _ in 0 .. shift {
			hi_r, lo_r := mbits.mul_64(rem, 10)
			q_hi := hi_r / den_mag
			r_hi := hi_r % den_mag
			q_lo, new_rem := mbits.div_64(r_hi, lo_r, den_mag)
			_ = q_hi
			if q > max_unrounded / 10 {
				return errors.new_literal(err_overflow, .invalid_input, 'decimal division overflow')
			}
			q = q * 10 + q_lo
			if q > max_unrounded {
				return errors.new_literal(err_overflow, .invalid_input, 'decimal division overflow')
			}
			rem = new_rem
		}
		q_rounded, _ := apply_rounding(q, rem, den_mag, neg, c.round_mode)!
		m := signed_from_mag(q_rounded, neg)!
		return Decimal{
			m: m
			s: c.max_s
		}
	}
	den_hi, den_lo := mbits.mul_64(den_mag, pow10_u64(u8(-shift)))
	if den_hi == 0 {
		q := num_mag / den_lo
		rem := num_mag % den_lo
		q_rounded, _ := apply_rounding(q, rem, den_lo, neg, c.round_mode)!
		m := signed_from_mag(q_rounded, neg)!
		return Decimal{
			m: m
			s: c.max_s
		}
	}
	two_num := U128{
		hi: num_mag >> 63
		lo: num_mag << 1
	}
	den_128 := U128{
		hi: den_hi
		lo: den_lo
	}
	cmp := u128_cmp(two_num, den_128)
	q_rounded, _ := apply_rounding_parts(0, false, cmp == 0, cmp > 0, neg, c.round_mode)!
	m := signed_from_mag(q_rounded, neg)!
	return Decimal{
		m: m
		s: c.max_s
	}
}

// Currency stores a validated 3-letter uppercase ASCII ISO-4217 currency code inline (0 heap allocations).
// Zero value Currency{} is invalid (is_valid() == false).
pub struct Currency {
	bytes [3]u8
	valid bool
}

// new_currency validates and constructs an inline 3-letter uppercase ASCII ISO-4217 Currency.
pub fn new_currency(code string) !Currency {
	if code.len != 3 {
		return errors.new_literal(err_invalid_currency, .invalid_input, 'currency code must be 3 uppercase ASCII letters')
	}
	b0 := code[0]
	b1 := code[1]
	b2 := code[2]
	if b0 < `A` || b0 > `Z` || b1 < `A` || b1 > `Z` || b2 < `A` || b2 > `Z` {
		return errors.new_literal(err_invalid_currency, .invalid_input, 'currency code must be 3 uppercase ASCII letters')
	}
	return Currency{
		bytes: [b0, b1, b2]!
		valid: true
	}
}

// is_valid reports whether c holds a validated currency code.
pub fn (c Currency) is_valid() bool {
	return c.valid
}

// code_bytes returns the 3 ASCII bytes of the currency code (0 heap allocations).
pub fn (c Currency) code_bytes() [3]u8 {
	return c.bytes
}

// equals reports whether c and other are both valid and identical.
pub fn (c Currency) equals(other Currency) bool {
	return c.valid && other.valid && c.bytes[0] == other.bytes[0] && c.bytes[1] == other.bytes[1]
		&& c.bytes[2] == other.bytes[2]
}

// code returns an owned 3-byte currency code string (caller frees under -gc none).
// Fails closed with err_invalid_currency on zero-value Currency{}.
pub fn (c Currency) code() !string {
	if !c.valid {
		return errors.new_literal(err_invalid_currency, .invalid_input, 'uninitialized currency')
	}
	unsafe {
		mut raw := malloc_noscan(4)
		raw[0] = c.bytes[0]
		raw[1] = c.bytes[1]
		raw[2] = c.bytes[2]
		raw[3] = 0
		return tos(raw, 3)
	}
}

// Money pairs an exact Decimal amount with a validated Currency (0 heap allocations).
// Zero value Money{} is invalid (is_valid() == false).
pub struct Money {
	amt   Decimal
	curr  Currency
	valid bool
}

// new_money constructs a validated Money value.
pub fn new_money(amount Decimal, currency Currency) !Money {
	if !currency.is_valid() {
		return errors.new_literal(err_invalid_currency, .invalid_input, 'invalid currency')
	}
	return Money{
		amt:   amount
		curr:  currency
		valid: true
	}
}

// is_valid reports whether m was constructed via new_money.
pub fn (m Money) is_valid() bool {
	return m.valid && m.curr.valid
}

// amount returns the Decimal amount of m.
pub fn (m Money) amount() Decimal {
	return m.amt
}

// currency returns the Currency of m.
pub fn (m Money) currency() Currency {
	return m.curr
}

// add adds two Money values of the same Currency under ctx.
pub fn (m Money) add(other Money, ctx DecimalContext) !Money {
	if !m.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized money')
	}
	if !m.curr.equals(other.curr) {
		return errors.new_literal(err_currency_mismatch, .conflict, 'currency mismatch')
	}
	amt := ctx.add(m.amt, other.amt)!
	return Money{
		amt:   amt
		curr:  m.curr
		valid: true
	}
}

// sub subtracts other from m of the same Currency under ctx.
pub fn (m Money) sub(other Money, ctx DecimalContext) !Money {
	if !m.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized money')
	}
	if !m.curr.equals(other.curr) {
		return errors.new_literal(err_currency_mismatch, .conflict, 'currency mismatch')
	}
	amt := ctx.sub(m.amt, other.amt)!
	return Money{
		amt:   amt
		curr:  m.curr
		valid: true
	}
}

// mul_decimal multiplies m by a dimensionless Decimal factor under ctx, preserving Currency.
pub fn (m Money) mul_decimal(factor Decimal, ctx DecimalContext) !Money {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized money')
	}
	amt := ctx.mul(m.amt, factor)!
	return Money{
		amt:   amt
		curr:  m.curr
		valid: true
	}
}

// split_equal_into splits m across out.len > 0 equal parts conserving exact total (remainder distributed from index 0).
pub fn (m Money) split_equal_into(mut out []Money) ! {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized money')
	}
	if out.len == 0 {
		return errors.new_literal(err_division_by_zero, .invalid_input, 'split parts must be > 0')
	}
	n := u64(out.len)
	mag := abs_i64_to_u64(m.amt.m)
	neg := m.amt.m < 0
	base_q := mag / n
	rem := mag % n
	for i in 0 .. out.len {
		part_mag := if u64(i) < rem { base_q + 1 } else { base_q }
		part_m := signed_from_mag(part_mag, neg)!
		out[i] = Money{
			amt:   Decimal{
				m: part_m
				s: m.amt.s
			}
			curr:  m.curr
			valid: true
		}
	}
}

// format_into writes "<amount> <CCC>" into buf (0 heap allocations, atomic on small buffer).
pub fn (m Money) format_into(mut buf []u8) !int {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized money')
	}
	mut tmp := [40]u8{}
	amt_len := format_stack(m.amt, mut tmp)
	needed := amt_len + 4
	if buf.len < needed {
		return errors.new_literal(err_buffer_too_small, .invalid_input, 'buffer too small for formatted money')
	}
	for i in 0 .. amt_len {
		buf[i] = tmp[i]
	}
	buf[amt_len] = ` `
	buf[amt_len + 1] = m.curr.bytes[0]
	buf[amt_len + 2] = m.curr.bytes[1]
	buf[amt_len + 3] = m.curr.bytes[2]
	return needed
}

// format returns an owned "<amount> <CCC>" string (caller frees under -gc none).
// Fails closed with err_uninitialized on zero-value Money{}.
pub fn (m Money) format() !string {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized money')
	}
	mut tmp := [40]u8{}
	amt_len := format_stack(m.amt, mut tmp)
	needed := amt_len + 4
	unsafe {
		mut raw := malloc_noscan(needed + 1)
		for i in 0 .. amt_len {
			raw[i] = tmp[i]
		}
		raw[amt_len] = ` `
		raw[amt_len + 1] = m.curr.bytes[0]
		raw[amt_len + 2] = m.curr.bytes[1]
		raw[amt_len + 3] = m.curr.bytes[2]
		raw[needed] = 0
		return tos(raw, needed)
	}
}
