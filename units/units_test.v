module units

import base.errors
import math
import time

fn approx_eq(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_linear_and_affine_conversions() {
	km := new_quantity(2.5, unit_kilometer()) or {
		unsafe { err.free() }
		assert false
		return
	}
	m := km.convert(unit_meter()) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert approx_eq(m.value(), 2500.0, 1e-12)

	abs_zero_f := new_quantity(-459.67, unit_fahrenheit()) or {
		unsafe { err.free() }
		assert false
		return
	}
	abs_zero_k := abs_zero_f.convert(unit_kelvin()) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert approx_eq(abs_zero_k.value(), 0.0, 1e-12)

	c_boil := new_quantity(100.0, unit_celsius()) or {
		unsafe { err.free() }
		assert false
		return
	}
	f_boil := c_boil.convert(unit_fahrenheit()) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert approx_eq(f_boil.value(), 212.0, 1e-12)
}

fn test_convert_same_affine_unit_preserves_bits() {
	celsius := unit_celsius()
	negative_zero := math.f64_from_bits(u64(0x8000000000000000))
	for value in [1e-14, negative_zero]! {
		q := new_quantity(value, celsius) or {
			errors.destroy_error(err)
			assert false
			return
		}
		converted := q.convert(celsius) or {
			errors.destroy_error(err)
			assert false
			return
		}
		assert math.f64_bits(converted.value()) == math.f64_bits(value)
	}
}

fn test_convert_same_scaled_unit_preserves_bits() {
	km := unit_kilometer()
	for value in [1e-300, math.max_f64]! {
		q := new_quantity(value, km) or {
			errors.destroy_error(err)
			assert false
			return
		}
		converted := q.convert(km) or {
			errors.destroy_error(err)
			assert false
			return
		}
		assert math.f64_bits(converted.value()) == math.f64_bits(value)
	}
}

fn test_convert_rejects_invalid_and_non_finite_quantities() {
	invalid := Quantity{}
	if _ := invalid.convert(Unit{}) {
		assert false
	} else {
		code := err.code()
		errors.destroy_error(err)
		assert code == err_invalid_unit
	}

	celsius := unit_celsius()
	for value in [math.nan(), math.inf(1), math.inf(-1)]! {
		q := Quantity{
			val:   value
			u:     celsius
			valid: true
		}
		if _ := q.convert(celsius) {
			assert false
		} else {
			code := err.code()
			errors.destroy_error(err)
			assert code == err_nan_or_inf
		}
	}
}

fn test_incompatible_and_affine_errors() {
	len := new_quantity(10.0, unit_meter()) or {
		unsafe { err.free() }
		assert false
		return
	}
	if _ := len.convert(unit_second()) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_dimension_mismatch
	}

	c := new_quantity(25.0, unit_celsius()) or {
		unsafe { err.free() }
		assert false
		return
	}
	k := new_quantity(25.0, unit_kelvin()) or {
		unsafe { err.free() }
		assert false
		return
	}
	// Bidirectional affine rejection
	if _ := c.add(k) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_affine_op_disallowed
	}
	if _ := k.add(c) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_affine_op_disallowed
	}
	if _ := k.sub(c) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_affine_op_disallowed
	}
	if _ := c.scale(2.0) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_affine_op_disallowed
	}
	if _ := k.mul(c) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_affine_op_disallowed
	}
	if _ := k.div(c) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_affine_op_disallowed
	}

	// Invalid unit, NaN, div by zero
	if _ := new_unit(Dimension{}, 0.0, 0.0) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_unit
	}
	if _ := new_quantity(1.0, Unit{}) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_unit
	}
	if _ := new_quantity(math.nan(), unit_meter()) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_nan_or_inf
	}
	zero_t := new_quantity(0.0, unit_second()) or {
		unsafe { err.free() }
		assert false
		return
	}
	if _ := len.div(zero_t) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_division_by_zero
	}
}

fn test_quantity_algebra() {
	dist := new_quantity(100.0, unit_meter()) or {
		unsafe { err.free() }
		assert false
		return
	}
	dur := new_quantity(20.0, unit_second()) or {
		unsafe { err.free() }
		assert false
		return
	}
	vel := dist.div(dur) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert approx_eq(vel.value(), 5.0, 1e-12)
	assert vel.unit().dimension().equals(Dimension{ length: 1, time: -1 })

	force := new_quantity(10.0, unit_newton()) or {
		unsafe { err.free() }
		assert false
		return
	}
	work := force.mul(dist) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert approx_eq(work.value(), 1000.0, 1e-12)
	assert work.unit().dimension().equals(unit_joule().dimension())
}

fn test_bytes_iec_vs_si_and_overflow() {
	one_mib := mib(1) or {
		unsafe { err.free() }
		assert false
		return
	}
	one_mb := mb(1) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert one_mib.count() == u64(1048576)
	assert one_mb.count() == u64(1000000)
	assert one_mib.count() != one_mb.count()

	if _ := tib(max_u64) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_overflow
	}
	if _ := one_mb.sub(one_mib) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_overflow
	}
	if _ := one_mib.as_f64(.unset) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_unit
	}
}

fn test_duration_and_rate() {
	if _ := duration_add_checked(time.Duration(max_i64), time.Duration(1)) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_overflow
	}
	if _ := duration_scale_checked(time.Duration(min_i64), -1) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_overflow
	}
	if _ := duration_from_seconds_i64(max_i64) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_overflow
	}

	if _ := new_rate(100.0, time.Duration(0)) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_period
	}
	r_max := new_rate(math.max_f64, time.Duration(1)) or {
		unsafe { err.free() }
		assert false
		return
	}
	if _ := r_max.per_second() {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_nan_or_inf
	}
	scaled := r_max.scale_over(time.Duration(1)) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert scaled == math.max_f64
}
