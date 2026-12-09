module units

import math
import time

fn test_law_unit_conversion_round_trip() {
	pairs := [
		[unit_meter(), unit_kilometer()]!,
		[unit_millimeter(), unit_micrometer()]!,
		[unit_kilogram(), unit_gram()]!,
		[unit_second(), unit_hour()]!,
		[unit_kelvin(), unit_celsius()]!,
		[unit_celsius(), unit_fahrenheit()]!,
		[unit_kib(), unit_mib()]!,
		[unit_kb(), unit_gb()]!,
	]!
	vals := [0.0, 1.0, -40.0, 123.456]!
	for pair in pairs {
		u1 := pair[0]
		u2 := pair[1]
		for v in vals {
			q1 := new_quantity(v, u1) or {
				unsafe { err.free() }
				assert false
				return
			}
			q2 := q1.convert(u2) or {
				unsafe { err.free() }
				assert false
				return
			}
			back := q2.convert(u1) or {
				unsafe { err.free() }
				assert false
				return
			}
			tol := 1e-12 * math.max(1.0, math.abs(v))
			assert math.abs(back.value() - v) <= tol
		}
	}
}

fn test_law_dimension_homomorphism_and_overflow() {
	d1 := Dimension{
		length: 120
	}
	d2 := Dimension{
		length: 10
	}
	if _ := d1.mul(d2) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_overflow
	}
	d_neg := Dimension{
		length: -10
	}
	if _ := d_neg.div(d1) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_overflow
	}

	// (a * b) / b == a dimensionally
	m := new_quantity(12.0, unit_meter()) or {
		unsafe { err.free() }
		assert false
		return
	}
	s := new_quantity(3.0, unit_second()) or {
		unsafe { err.free() }
		assert false
		return
	}
	prod := m.mul(s) or {
		unsafe { err.free() }
		assert false
		return
	}
	quot := prod.div(s) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert quot.unit().dimension().equals(m.unit().dimension())
	assert math.abs(quot.value() - 12.0) <= 1e-12
}

fn test_law_bytes_and_duration_arithmetic_boundaries() {
	b1 := kib(1) or {
		unsafe { err.free() }
		assert false
		return
	}
	b2 := kb(1) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert b1.count() == 1024 && b2.count() == 1000
	sum := b1.add(b2) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert sum.count() == 2024
	diff := sum.sub(b1) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert diff.count() == b2.count()

	d_us := duration_from_us(500) or {
		unsafe { err.free() }
		assert false
		return
	}
	d_ms := duration_from_ms(2) or {
		unsafe { err.free() }
		assert false
		return
	}
	d_sum := duration_add_checked(d_us, d_ms) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert i64(d_sum) == 2_500_000

	d_neg := duration_scale_checked(time.Duration(1000), -3) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert i64(d_neg) == -3000
}
