// Module units provides dimensional quantities with explicit unit conversion,
// distinct IEC binary (KiB/MiB/GiB/TiB) vs SI decimal (KB/MB/GB/TB) checked Bytes,
// overflow-checked time.Duration arithmetic, and positive-period Rate values.
// All types are pure value structs (0 heap allocations).
module units

import base.errors
import math
import time

// Local stable error codes for module kernels.units (20600..20699).
pub const err_invalid_unit = 20601
pub const err_dimension_mismatch = 20602
pub const err_nan_or_inf = 20603
pub const err_overflow = 20604
pub const err_division_by_zero = 20605
pub const err_invalid_period = 20606
pub const err_affine_op_disallowed = 20607

// Dimension encodes SI base and information dimension exponents.
pub struct Dimension {
pub:
	length      i8
	mass        i8
	time        i8
	current     i8
	temperature i8
	amount      i8
	luminous    i8
	information i8
}

// equals reports whether d and other have identical dimensional exponents.
pub fn (d Dimension) equals(other Dimension) bool {
	return d.length == other.length && d.mass == other.mass && d.time == other.time
		&& d.current == other.current && d.temperature == other.temperature
		&& d.amount == other.amount && d.luminous == other.luminous
		&& d.information == other.information
}

fn add_i8_checked(a i8, b i8) !i8 {
	s := i16(a) + i16(b)
	if s < -128 || s > 127 {
		return errors.new_literal(err_overflow, .invalid_input, 'dimension exponent overflow')
	}
	return i8(s)
}

fn sub_i8_checked(a i8, b i8) !i8 {
	d := i16(a) - i16(b)
	if d < -128 || d > 127 {
		return errors.new_literal(err_overflow, .invalid_input, 'dimension exponent overflow')
	}
	return i8(d)
}

// mul adds dimension exponents with checked i8 overflow detection.
pub fn (d Dimension) mul(other Dimension) !Dimension {
	return Dimension{
		length:      add_i8_checked(d.length, other.length)!
		mass:        add_i8_checked(d.mass, other.mass)!
		time:        add_i8_checked(d.time, other.time)!
		current:     add_i8_checked(d.current, other.current)!
		temperature: add_i8_checked(d.temperature, other.temperature)!
		amount:      add_i8_checked(d.amount, other.amount)!
		luminous:    add_i8_checked(d.luminous, other.luminous)!
		information: add_i8_checked(d.information, other.information)!
	}
}

// div subtracts dimension exponents with checked i8 overflow detection.
pub fn (d Dimension) div(other Dimension) !Dimension {
	return Dimension{
		length:      sub_i8_checked(d.length, other.length)!
		mass:        sub_i8_checked(d.mass, other.mass)!
		time:        sub_i8_checked(d.time, other.time)!
		current:     sub_i8_checked(d.current, other.current)!
		temperature: sub_i8_checked(d.temperature, other.temperature)!
		amount:      sub_i8_checked(d.amount, other.amount)!
		luminous:    sub_i8_checked(d.luminous, other.luminous)!
		information: sub_i8_checked(d.information, other.information)!
	}
}

// Unit defines a dimensional measurement unit with linear scale and optional affine offset.
// Zero value Unit{} is invalid (is_valid() == false).
pub struct Unit {
	dim    Dimension
	scale  f64
	offset f64
	valid  bool
}

// new_unit constructs a validated Unit with strictly positive finite scale and finite offset.
pub fn new_unit(dim Dimension, scale f64, offset f64) !Unit {
	if !math.is_finite(scale) || scale <= 0.0 || !math.is_finite(offset) {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid unit scale or offset')
	}
	return Unit{
		dim:    dim
		scale:  scale
		offset: offset
		valid:  true
	}
}

// is_valid reports whether u is a validly constructed Unit.
pub fn (u Unit) is_valid() bool {
	return u.valid
}

// dimension returns the Dimension of u.
pub fn (u Unit) dimension() Dimension {
	return u.dim
}

// scale returns the linear conversion factor to the SI/base unit.
pub fn (u Unit) scale() f64 {
	return u.scale
}

// offset returns the affine conversion offset to the base unit.
pub fn (u Unit) offset() f64 {
	return u.offset
}

// is_affine reports whether u has a non-zero affine offset (e.g. Celsius, Fahrenheit).
pub fn (u Unit) is_affine() bool {
	return u.offset != 0.0
}

// unit_scalar returns the dimensionless scalar unit.
pub fn unit_scalar() Unit {
	return Unit{
		scale: 1.0
		valid: true
	}
}

// unit_meter returns the SI base length unit (meter).
pub fn unit_meter() Unit {
	return Unit{
		dim:   Dimension{
			length: 1
		}
		scale: 1.0
		valid: true
	}
}

// unit_kilometer returns the kilometer length unit (1000 m).
pub fn unit_kilometer() Unit {
	return Unit{
		dim:   Dimension{
			length: 1
		}
		scale: 1000.0
		valid: true
	}
}

// unit_millimeter returns the millimeter length unit (1e-3 m).
pub fn unit_millimeter() Unit {
	return Unit{
		dim:   Dimension{
			length: 1
		}
		scale: 1e-3
		valid: true
	}
}

// unit_micrometer returns the micrometer length unit (1e-6 m).
pub fn unit_micrometer() Unit {
	return Unit{
		dim:   Dimension{
			length: 1
		}
		scale: 1e-6
		valid: true
	}
}

// unit_kilogram returns the SI base mass unit (kilogram).
pub fn unit_kilogram() Unit {
	return Unit{
		dim:   Dimension{
			mass: 1
		}
		scale: 1.0
		valid: true
	}
}

// unit_gram returns the gram mass unit (1e-3 kg).
pub fn unit_gram() Unit {
	return Unit{
		dim:   Dimension{
			mass: 1
		}
		scale: 1e-3
		valid: true
	}
}

// unit_milligram returns the milligram mass unit (1e-6 kg).
pub fn unit_milligram() Unit {
	return Unit{
		dim:   Dimension{
			mass: 1
		}
		scale: 1e-6
		valid: true
	}
}

// unit_second returns the SI base time unit (second).
pub fn unit_second() Unit {
	return Unit{
		dim:   Dimension{
			time: 1
		}
		scale: 1.0
		valid: true
	}
}

// unit_millisecond returns the millisecond time unit (1e-3 s).
pub fn unit_millisecond() Unit {
	return Unit{
		dim:   Dimension{
			time: 1
		}
		scale: 1e-3
		valid: true
	}
}

// unit_microsecond returns the microsecond time unit (1e-6 s).
pub fn unit_microsecond() Unit {
	return Unit{
		dim:   Dimension{
			time: 1
		}
		scale: 1e-6
		valid: true
	}
}

// unit_nanosecond returns the nanosecond time unit (1e-9 s).
pub fn unit_nanosecond() Unit {
	return Unit{
		dim:   Dimension{
			time: 1
		}
		scale: 1e-9
		valid: true
	}
}

// unit_minute returns the minute time unit (60 s).
pub fn unit_minute() Unit {
	return Unit{
		dim:   Dimension{
			time: 1
		}
		scale: 60.0
		valid: true
	}
}

// unit_hour returns the hour time unit (3600 s).
pub fn unit_hour() Unit {
	return Unit{
		dim:   Dimension{
			time: 1
		}
		scale: 3600.0
		valid: true
	}
}

// unit_kelvin returns the SI base thermodynamic temperature unit (kelvin).
pub fn unit_kelvin() Unit {
	return Unit{
		dim:   Dimension{
			temperature: 1
		}
		scale: 1.0
		valid: true
	}
}

// unit_celsius returns the affine Celsius temperature unit (K = C + 273.15).
pub fn unit_celsius() Unit {
	return Unit{
		dim:    Dimension{
			temperature: 1
		}
		scale:  1.0
		offset: 273.15
		valid:  true
	}
}

// unit_fahrenheit returns the affine Fahrenheit temperature unit (K = (F - 32) * 5/9 + 273.15).
pub fn unit_fahrenheit() Unit {
	return Unit{
		dim:    Dimension{
			temperature: 1
		}
		scale:  5.0 / 9.0
		offset: 273.15 - (32.0 * 5.0 / 9.0)
		valid:  true
	}
}

// unit_hertz returns the SI derived frequency unit (1 / s).
pub fn unit_hertz() Unit {
	return Unit{
		dim:   Dimension{
			time: -1
		}
		scale: 1.0
		valid: true
	}
}

// unit_newton returns the SI derived force unit (kg * m / s^2).
pub fn unit_newton() Unit {
	return Unit{
		dim:   Dimension{
			length: 1
			mass:   1
			time:   -2
		}
		scale: 1.0
		valid: true
	}
}

// unit_pascal returns the SI derived pressure unit (kg / (m * s^2)).
pub fn unit_pascal() Unit {
	return Unit{
		dim:   Dimension{
			length: -1
			mass:   1
			time:   -2
		}
		scale: 1.0
		valid: true
	}
}

// unit_joule returns the SI derived energy unit (kg * m^2 / s^2).
pub fn unit_joule() Unit {
	return Unit{
		dim:   Dimension{
			length: 2
			mass:   1
			time:   -2
		}
		scale: 1.0
		valid: true
	}
}

// unit_watt returns the SI derived power unit (kg * m^2 / s^3).
pub fn unit_watt() Unit {
	return Unit{
		dim:   Dimension{
			length: 2
			mass:   1
			time:   -3
		}
		scale: 1.0
		valid: true
	}
}

// unit_byte returns the base information unit (1 byte).
pub fn unit_byte() Unit {
	return Unit{
		dim:   Dimension{
			information: 1
		}
		scale: 1.0
		valid: true
	}
}

// unit_kib returns the IEC binary kibibyte unit (1024 B).
pub fn unit_kib() Unit {
	return Unit{
		dim:   Dimension{
			information: 1
		}
		scale: 1024.0
		valid: true
	}
}

// unit_mib returns the IEC binary mebibyte unit (1024^2 B).
pub fn unit_mib() Unit {
	return Unit{
		dim:   Dimension{
			information: 1
		}
		scale: 1048576.0
		valid: true
	}
}

// unit_gib returns the IEC binary gibibyte unit (1024^3 B).
pub fn unit_gib() Unit {
	return Unit{
		dim:   Dimension{
			information: 1
		}
		scale: 1073741824.0
		valid: true
	}
}

// unit_kb returns the SI decimal kilobyte unit (1000 B).
pub fn unit_kb() Unit {
	return Unit{
		dim:   Dimension{
			information: 1
		}
		scale: 1000.0
		valid: true
	}
}

// unit_mb returns the SI decimal megabyte unit (1000^2 B).
pub fn unit_mb() Unit {
	return Unit{
		dim:   Dimension{
			information: 1
		}
		scale: 1000000.0
		valid: true
	}
}

// unit_gb returns the SI decimal gigabyte unit (1000^3 B).
pub fn unit_gb() Unit {
	return Unit{
		dim:   Dimension{
			information: 1
		}
		scale: 1000000000.0
		valid: true
	}
}

// Quantity pairs a finite scalar value with its explicit dimensional Unit.
// Zero value Quantity{} is invalid (is_valid() == false).
pub struct Quantity {
	val   f64
	u     Unit
	valid bool
}

// new_quantity constructs a validated Quantity. Rejects invalid unit or non-finite value.
pub fn new_quantity(value f64, unit Unit) !Quantity {
	if !unit.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid unit')
	}
	if !math.is_finite(value) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'quantity value must be finite')
	}
	return Quantity{
		val:   value
		u:     unit
		valid: true
	}
}

// is_valid reports whether q was constructed via new_quantity or an arithmetic/conversion operation.
pub fn (q Quantity) is_valid() bool {
	return q.valid && q.u.valid
}

// value returns the numeric scalar value in q.unit().
pub fn (q Quantity) value() f64 {
	return q.val
}

// unit returns the Unit of q.
pub fn (q Quantity) unit() Unit {
	return q.u
}

// convert transforms q into target Unit after verifying dimensional compatibility.
// Equal scales and offsets preserve the exact bits of a finite value.
pub fn (q Quantity) convert(target Unit) !Quantity {
	if !q.is_valid() || !target.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid quantity or target unit')
	}
	if !q.u.dim.equals(target.dim) {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'dimension mismatch')
	}
	if q.u.scale == target.scale && q.u.offset == target.offset {
		if !math.is_finite(q.val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'conversion overflow')
		}
		return Quantity{
			val:   q.val
			u:     target
			valid: true
		}
	}
	base_val := q.val * q.u.scale + q.u.offset
	res := (base_val - target.offset) / target.scale
	if !math.is_finite(base_val) || !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'conversion overflow')
	}
	return Quantity{
		val:   res
		u:     target
		valid: true
	}
}

// add adds other (converted into q.unit()) to q. Rejects affine units and mismatched dimensions.
pub fn (q Quantity) add(other Quantity) !Quantity {
	if !q.is_valid() || !other.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid quantity')
	}
	if q.u.is_affine() || other.u.is_affine() {
		return errors.new_literal(err_affine_op_disallowed, .invalid_input, 'affine unit operation disallowed')
	}
	if !q.u.dim.equals(other.u.dim) {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'dimension mismatch')
	}
	other_conv := other.convert(q.u)!
	res := q.val + other_conv.val
	if !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'addition overflow')
	}
	return Quantity{
		val:   res
		u:     q.u
		valid: true
	}
}

// sub subtracts other (converted into q.unit()) from q. Rejects affine units and mismatched dimensions.
pub fn (q Quantity) sub(other Quantity) !Quantity {
	if !q.is_valid() || !other.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid quantity')
	}
	if q.u.is_affine() || other.u.is_affine() {
		return errors.new_literal(err_affine_op_disallowed, .invalid_input, 'affine unit operation disallowed')
	}
	if !q.u.dim.equals(other.u.dim) {
		return errors.new_literal(err_dimension_mismatch, .invalid_input, 'dimension mismatch')
	}
	other_conv := other.convert(q.u)!
	res := q.val - other_conv.val
	if !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'subtraction overflow')
	}
	return Quantity{
		val:   res
		u:     q.u
		valid: true
	}
}

// scale multiplies q by a finite dimensionless factor. Rejects affine units.
pub fn (q Quantity) scale(factor f64) !Quantity {
	if !q.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid quantity')
	}
	if q.u.is_affine() {
		return errors.new_literal(err_affine_op_disallowed, .invalid_input, 'affine unit operation disallowed')
	}
	if !math.is_finite(factor) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'scale factor must be finite')
	}
	res := q.val * factor
	if !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'scale overflow')
	}
	return Quantity{
		val:   res
		u:     q.u
		valid: true
	}
}

// mul multiplies two non-affine quantities, returning a base-unit Quantity with summed dimensions.
pub fn (q Quantity) mul(other Quantity) !Quantity {
	if !q.is_valid() || !other.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid quantity')
	}
	if q.u.is_affine() || other.u.is_affine() {
		return errors.new_literal(err_affine_op_disallowed, .invalid_input, 'affine unit operation disallowed')
	}
	new_dim := q.u.dim.mul(other.u.dim)!
	a_base := q.val * q.u.scale
	b_base := other.val * other.u.scale
	res := a_base * b_base
	if !math.is_finite(a_base) || !math.is_finite(b_base) || !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'multiplication overflow')
	}
	return Quantity{
		val:   res
		u:     Unit{
			dim:   new_dim
			scale: 1.0
			valid: true
		}
		valid: true
	}
}

// div divides two non-affine quantities, returning a base-unit Quantity with subtracted dimensions.
pub fn (q Quantity) div(other Quantity) !Quantity {
	if !q.is_valid() || !other.is_valid() {
		return errors.new_literal(err_invalid_unit, .invalid_input, 'invalid quantity')
	}
	if q.u.is_affine() || other.u.is_affine() {
		return errors.new_literal(err_affine_op_disallowed, .invalid_input, 'affine unit operation disallowed')
	}
	if other.val == 0.0 {
		return errors.new_literal(err_division_by_zero, .invalid_input, 'division by zero')
	}
	new_dim := q.u.dim.div(other.u.dim)!
	a_base := q.val * q.u.scale
	b_base := other.val * other.u.scale
	if b_base == 0.0 {
		return errors.new_literal(err_division_by_zero, .invalid_input, 'division by zero')
	}
	res := a_base / b_base
	if !math.is_finite(a_base) || !math.is_finite(b_base) || !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'division overflow')
	}
	return Quantity{
		val:   res
		u:     Unit{
			dim:   new_dim
			scale: 1.0
			valid: true
		}
		valid: true
	}
}

// ByteUnit explicitly separates IEC binary units from SI decimal units. Zero value .unset fails closed.
pub enum ByteUnit {
	unset
	b
	kib
	mib
	gib
	tib
	kb
	mb
	gb
	tb
}

// Bytes represents an exact checked unsigned byte count (0 heap allocations).
pub struct Bytes {
	raw u64
}

// bytes constructs Bytes from an exact byte count.
pub fn bytes(n u64) Bytes {
	return Bytes{
		raw: n
	}
}

fn bytes_mul_checked(n u64, mult u64) !Bytes {
	if mult > 0 && n > max_u64 / mult {
		return errors.new_literal(err_overflow, .invalid_input, 'bytes overflow')
	}
	return Bytes{
		raw: n * mult
	}
}

// kib constructs Bytes from n kibibytes (n * 1024) with u64 overflow checking.
pub fn kib(n u64) !Bytes {
	return bytes_mul_checked(n, u64(1024))
}

// mib constructs Bytes from n mebibytes (n * 1024^2) with u64 overflow checking.
pub fn mib(n u64) !Bytes {
	return bytes_mul_checked(n, u64(1048576))
}

// gib constructs Bytes from n gibibytes (n * 1024^3) with u64 overflow checking.
pub fn gib(n u64) !Bytes {
	return bytes_mul_checked(n, u64(1073741824))
}

// tib constructs Bytes from n tebibytes (n * 1024^4) with u64 overflow checking.
pub fn tib(n u64) !Bytes {
	return bytes_mul_checked(n, u64(1099511627776))
}

// kb constructs Bytes from n decimal kilobytes (n * 1000) with u64 overflow checking.
pub fn kb(n u64) !Bytes {
	return bytes_mul_checked(n, u64(1000))
}

// mb constructs Bytes from n decimal megabytes (n * 1000^2) with u64 overflow checking.
pub fn mb(n u64) !Bytes {
	return bytes_mul_checked(n, u64(1000000))
}

// gb constructs Bytes from n decimal gigabytes (n * 1000^3) with u64 overflow checking.
pub fn gb(n u64) !Bytes {
	return bytes_mul_checked(n, u64(1000000000))
}

// tb constructs Bytes from n decimal terabytes (n * 1000^4) with u64 overflow checking.
pub fn tb(n u64) !Bytes {
	return bytes_mul_checked(n, u64(1000000000000))
}

// count returns the exact byte count.
pub fn (b Bytes) count() u64 {
	return b.raw
}

// add returns checked b + other.
pub fn (b Bytes) add(other Bytes) !Bytes {
	if b.raw > max_u64 - other.raw {
		return errors.new_literal(err_overflow, .invalid_input, 'bytes addition overflow')
	}
	return Bytes{
		raw: b.raw + other.raw
	}
}

// sub returns checked b - other (rejects underflow with err_overflow).
pub fn (b Bytes) sub(other Bytes) !Bytes {
	if b.raw < other.raw {
		return errors.new_literal(err_overflow, .invalid_input, 'bytes subtraction underflow')
	}
	return Bytes{
		raw: b.raw - other.raw
	}
}

// mul returns checked b * factor.
pub fn (b Bytes) mul(factor u64) !Bytes {
	return bytes_mul_checked(b.raw, factor)
}

// as_f64 converts b into the requested ByteUnit (rejects .unset with err_invalid_unit).
pub fn (b Bytes) as_f64(unit ByteUnit) !f64 {
	return match unit {
		.unset { errors.new_literal(err_invalid_unit, .invalid_input, 'unset byte unit') }
		.b { f64(b.raw) }
		.kib { f64(b.raw) / 1024.0 }
		.mib { f64(b.raw) / 1048576.0 }
		.gib { f64(b.raw) / 1073741824.0 }
		.tib { f64(b.raw) / 1099511627776.0 }
		.kb { f64(b.raw) / 1000.0 }
		.mb { f64(b.raw) / 1000000.0 }
		.gb { f64(b.raw) / 1000000000.0 }
		.tb { f64(b.raw) / 1000000000000.0 }
	}
}

// duration_seconds converts a native time.Duration into f64 seconds.
pub fn duration_seconds(d time.Duration) f64 {
	return f64(i64(d)) / 1e9
}

// duration_from_ns converts signed nanoseconds directly to time.Duration.
pub fn duration_from_ns(ns i64) time.Duration {
	return time.Duration(ns)
}

fn duration_mul_i64_checked(a i64, b i64) !time.Duration {
	if a == 0 || b == 0 {
		return time.Duration(0)
	}
	if (a == min_i64 && b == -1) || (a == -1 && b == min_i64) {
		return errors.new_literal(err_overflow, .invalid_input, 'duration overflow')
	}
	if a > 0 && b > 0 && a > max_i64 / b {
		return errors.new_literal(err_overflow, .invalid_input, 'duration overflow')
	}
	if a > 0 && b < 0 && b < min_i64 / a {
		return errors.new_literal(err_overflow, .invalid_input, 'duration overflow')
	}
	if a < 0 && b > 0 && a < min_i64 / b {
		return errors.new_literal(err_overflow, .invalid_input, 'duration overflow')
	}
	if a < 0 && b < 0 && a < max_i64 / b {
		return errors.new_literal(err_overflow, .invalid_input, 'duration overflow')
	}
	return time.Duration(a * b)
}

// duration_from_us converts signed microseconds to time.Duration with i64 overflow checking.
pub fn duration_from_us(us i64) !time.Duration {
	return duration_mul_i64_checked(us, 1000)
}

// duration_from_ms converts signed milliseconds to time.Duration with i64 overflow checking.
pub fn duration_from_ms(ms i64) !time.Duration {
	return duration_mul_i64_checked(ms, 1_000_000)
}

// duration_from_seconds_i64 converts signed seconds to time.Duration with i64 overflow checking.
pub fn duration_from_seconds_i64(sec i64) !time.Duration {
	return duration_mul_i64_checked(sec, 1_000_000_000)
}

// duration_add_checked adds two time.Duration values with signed i64 overflow checking.
pub fn duration_add_checked(a time.Duration, b time.Duration) !time.Duration {
	ai := i64(a)
	bi := i64(b)
	if (bi > 0 && ai > max_i64 - bi) || (bi < 0 && ai < min_i64 - bi) {
		return errors.new_literal(err_overflow, .invalid_input, 'duration addition overflow')
	}
	return time.Duration(ai + bi)
}

// duration_sub_checked subtracts two time.Duration values with signed i64 overflow checking.
pub fn duration_sub_checked(a time.Duration, b time.Duration) !time.Duration {
	ai := i64(a)
	bi := i64(b)
	if (bi < 0 && ai > max_i64 + bi) || (bi > 0 && ai < min_i64 + bi) {
		return errors.new_literal(err_overflow, .invalid_input, 'duration subtraction overflow')
	}
	return time.Duration(ai - bi)
}

// duration_scale_checked multiplies a time.Duration by an integer factor with i64 overflow checking.
pub fn duration_scale_checked(d time.Duration, factor i64) !time.Duration {
	return duration_mul_i64_checked(i64(d), factor)
}

// Rate represents a finite amount over a strictly positive time.Duration period.
// Zero value Rate{} is invalid (is_valid() == false).
pub struct Rate {
	amt   f64
	per   time.Duration
	valid bool
}

// new_rate constructs a Rate after verifying finite amount and period > 0.
pub fn new_rate(amount f64, period time.Duration) !Rate {
	if i64(period) <= 0 {
		return errors.new_literal(err_invalid_period, .invalid_input, 'rate period must be positive')
	}
	if !math.is_finite(amount) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'rate amount must be finite')
	}
	return Rate{
		amt:   amount
		per:   period
		valid: true
	}
}

// is_valid reports whether r was constructed via new_rate.
pub fn (r Rate) is_valid() bool {
	return r.valid && i64(r.per) > 0
}

// amount returns the numerator amount of r.
pub fn (r Rate) amount() f64 {
	return r.amt
}

// period returns the strictly positive time.Duration denominator of r.
pub fn (r Rate) period() time.Duration {
	return r.per
}

// per_second returns the normalized per-second rate, failing if uninitialized or non-finite.
pub fn (r Rate) per_second() !f64 {
	if !r.is_valid() {
		return errors.new_literal(err_invalid_period, .invalid_input, 'uninitialized rate')
	}
	res := r.amt / duration_seconds(r.per)
	if !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'rate per_second overflow')
	}
	return res
}

// scale_over projects r over a non-negative time.Duration window.
pub fn (r Rate) scale_over(window time.Duration) !f64 {
	if !r.is_valid() || i64(window) < 0 {
		return errors.new_literal(err_invalid_period, .invalid_input, 'invalid rate or negative window')
	}
	ratio := f64(i64(window)) / f64(i64(r.per))
	res := r.amt * ratio
	if !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'rate scale_over overflow')
	}
	return res
}
