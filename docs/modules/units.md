# Module `kernels.units` (P1 — Layer 0)

- **Import:** `import kernels.units`
- **File:** `units/units.v` (`module units`)
- **Runtime imports:** `base.errors`, `math`, `time` (vlib)
- **Canonical owner of:** `Dimension`, `Unit`, `Quantity`, `ByteUnit`, `Bytes`, `Rate`, SI/IEC canonical unit constructors, and overflow-checked `time.Duration` helpers.

Enforces explicit dimensional analysis, binary (`KiB`/`MiB`/`GiB`/`TiB`) vs
decimal (`KB`/`MB`/`GB`/`TB`) byte separation, overflow-checked integer
arithmetic on `Bytes` and `time.Duration`, and strictly positive-period rates.
Reuses `vlib/time.Duration` directly instead of inventing a parallel duration
type. All types are pure value structs (**0 heap allocations**).

## Error Codes (`20600..20699`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_unit` | `20601` | `.invalid_input` | Zero-value / non-finite / non-positive-scale `Unit` or `.unset` `ByteUnit` |
| `err_dimension_mismatch` | `20602` | `.invalid_input` | Conversion, addition, or subtraction across incompatible dimensions |
| `err_nan_or_inf` | `20603` | `.invalid_input` | Non-finite quantity, rate, or conversion result |
| `err_overflow` | `20604` | `.invalid_input` | Integer overflow/underflow in `Bytes`, `time.Duration`, or dimension exponent arithmetic |
| `err_division_by_zero` | `20605` | `.invalid_input` | Division by zero `Quantity` or zero factor |
| `err_invalid_period` | `20606` | `.invalid_input` | Non-positive (`<= 0`) `time.Duration` denominator in `Rate` |
| `err_affine_op_disallowed` | `20607` | `.invalid_input` | Multiplication or division on affine-offset units (e.g. Celsius/Fahrenheit — convert to Kelvin first) |

## Public Types & Operations

### `Dimension` (SI Base + Information Exponents)
```v
pub struct Dimension {
pub:
	length      i8 // m
	mass        i8 // kg
	time        i8 // s
	current     i8 // A
	temperature i8 // K
	amount      i8 // mol
	luminous    i8 // cd
	information i8 // bit/byte
}
```
- `pub fn (d Dimension) equals(other Dimension) bool`
- `pub fn (d Dimension) mul(other Dimension) !Dimension` — checked `i8` exponent addition (`err_overflow` if out of `[-128, 127]`).
- `pub fn (d Dimension) div(other Dimension) !Dimension` — checked `i8` exponent subtraction.

### `Unit` & `Quantity`
```v
pub struct Unit {
	dim    Dimension
	scale  f64 // strictly positive finite linear factor to SI base unit
	offset f64 // finite affine offset to base unit: base_val = value * scale + offset
	valid  bool
}
```
- `pub fn new_unit(dim Dimension, scale f64, offset f64) !Unit` — rejects `scale <= 0` or non-finite `scale`/`offset`.
- `pub fn (u Unit) is_valid() bool`, `dimension() Dimension`, `scale() f64`, `offset() f64`, `is_affine() bool`.
- Canonical unit constructors (pure value functions):
  - Dimensionless: `unit_scalar()`
  - Length: `unit_meter()`, `unit_kilometer()`, `unit_millimeter()`, `unit_micrometer()`
  - Mass: `unit_kilogram()`, `unit_gram()`, `unit_milligram()`
  - Time: `unit_second()`, `unit_millisecond()`, `unit_microsecond()`, `unit_nanosecond()`, `unit_minute()`, `unit_hour()`
  - Temperature: `unit_kelvin()`, `unit_celsius()` (`scale: 1.0, offset: 273.15`), `unit_fahrenheit()` (`scale: 5.0/9.0, offset: 273.15 - (32.0 * 5.0 / 9.0)` — evaluated as `base = value * scale + offset`, with documented `1e-12` absolute tolerance near absolute zero `-459.67°F`).
  - Derived SI: `unit_hertz()`, `unit_newton()`, `unit_pascal()`, `unit_joule()`, `unit_watt()`
  - Information: `unit_byte()`, `unit_kib()`, `unit_mib()`, `unit_gib()`, `unit_kb()`, `unit_mb()`, `unit_gb()`

```v
pub struct Quantity {
	val   f64
	u     Unit
	valid bool
}
```
- `pub fn new_quantity(value f64, unit Unit) !Quantity` — rejects invalid `unit` (`err_invalid_unit`) or non-finite `value` (`err_nan_or_inf`).
- `pub fn (q Quantity) is_valid() bool`, `value() f64`, `unit() Unit`.
- `pub fn (q Quantity) convert(target Unit) !Quantity` — rejects uninitialized/invalid quantities or units, incompatible dimensions (`err_dimension_mismatch`), and non-finite inputs or conversion overflow (`err_nan_or_inf`). When scale and offset match, it returns the target unit with the original finite value's bits unchanged, including signed zero.
- `pub fn (q Quantity) add(other Quantity) !Quantity` — requires compatible dimensions; converts `other` into `q.unit`. Rejects with `err_affine_op_disallowed` if **either** `q` or `other` is affine (convert to Kelvin first).
- `pub fn (q Quantity) sub(other Quantity) !Quantity` — same-dimension subtraction; rejects with `err_affine_op_disallowed` if **either** operand is affine.
- `pub fn (q Quantity) scale(factor f64) !Quantity` — rejects affine `q` and non-finite inputs/results.
- `pub fn (q Quantity) mul(other Quantity) !Quantity` — algebraic product producing a base-unit `Quantity` with `q.dim.mul(other.dim)`; rejects if **either** operand is affine.
- `pub fn (q Quantity) div(other Quantity) !Quantity` — algebraic quotient producing a base-unit `Quantity` with `q.dim.div(other.dim)`; rejects zero divisor (`err_division_by_zero`) or if **either** operand is affine.

### Binary vs Decimal `Bytes` (Checked `u64`)
- `pub enum ByteUnit { unset, b, kib, mib, gib, tib, kb, mb, gb, tb }` — zero value `.unset` fails closed.
- `pub struct Bytes { raw u64 }` (exact byte count; `0` bytes is a valid quantity!)
- Constructors (checked multiplication against `max_u64`, failing with `err_overflow`):
  - `pub fn bytes(n u64) Bytes`
  - Binary IEC (powers of 1024): `kib(n u64) !Bytes`, `mib(n u64) !Bytes`, `gib(n u64) !Bytes`, `tib(n u64) !Bytes`
  - Decimal SI (powers of 1000): `kb(n u64) !Bytes`, `mb(n u64) !Bytes`, `gb(n u64) !Bytes`, `tb(n u64) !Bytes`
- Methods:
  - `pub fn (b Bytes) count() u64`
  - `pub fn (b Bytes) add(other Bytes) !Bytes` (checked `u64` addition)
  - `pub fn (b Bytes) sub(other Bytes) !Bytes` (checked `u64` subtraction; rejects underflow with `err_overflow`)
  - `pub fn (b Bytes) mul(factor u64) !Bytes` (checked `u64` multiplication)
  - `pub fn (b Bytes) as_f64(unit ByteUnit) !f64` (rejects `.unset` with `err_invalid_unit`)

### Checked `time.Duration` Helpers (Native `time.Duration` Reuse)
- `pub fn duration_seconds(d time.Duration) f64` — `f64(i64(d)) / 1e9`.
- `pub fn duration_from_ns(ns i64) time.Duration`
- `pub fn duration_from_us(us i64) !time.Duration` — checked against `i64` overflow (`err_overflow`).
- `pub fn duration_from_ms(ms i64) !time.Duration` — checked against `i64` overflow (`err_overflow`).
- `pub fn duration_from_seconds_i64(sec i64) !time.Duration` — checked against `i64` overflow (`err_overflow`).
- `pub fn duration_add_checked(a time.Duration, b time.Duration) !time.Duration`
- `pub fn duration_sub_checked(a time.Duration, b time.Duration) !time.Duration`
- `pub fn duration_scale_checked(d time.Duration, factor i64) !time.Duration`

### `Rate` (Strictly Positive `time.Duration` Denominator)
```v
pub struct Rate {
	amount f64
	period time.Duration
	valid  bool
}
```
- `pub fn new_rate(amount f64, period time.Duration) !Rate` — rejects `period <= 0` (`err_invalid_period`) and non-finite `amount` (`err_nan_or_inf`).
- `pub fn (r Rate) is_valid() bool`, `amount() f64`, `period() time.Duration`.
- `pub fn (r Rate) per_second() !f64` — returns `r.amount / duration_seconds(r.period)`, rejecting uninitialized `Rate` or non-finite overflow (`err_nan_or_inf`).
- `pub fn (r Rate) scale_over(window time.Duration) !f64` — rejects uninitialized `Rate` or `window < 0` (`err_invalid_period`), computes `r.amount * (f64(i64(window)) / f64(i64(r.period)))` directly (avoiding spurious overflow through `per_second()` when `window ≈ period`), failing with `err_nan_or_inf` if the final scaled product overflows.
