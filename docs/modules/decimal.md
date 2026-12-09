# Module `kernels.decimal` (P2 — Layer 0)

- **Import:** `import kernels.decimal`
- **File:** `decimal/decimal.v` (`module decimal`)
- **Runtime imports:** `base.errors`, `math.bits` (vlib)
- **Canonical owner of:** `RoundingMode`, `Decimal`, `DecimalContext`, `Currency`, `Money`, `parse`, `from_i64`, `from_scaled_i64`, `new_context`, `new_currency`, `new_money`.

Provides exact base-10 scaled decimal arithmetic (`mantissa * 10^(-scale)` with
`i64` mantissa and `scale in 0..18`) and explicit-currency `Money` operations.
All intermediate multiplications, rescalings, and divisions use exact 128-bit
unsigned integer arithmetic via `vlib/math.bits` (`mul_64`, `add_64`, `sub_64`,
`div_64`) — **never converting monetary or exact decimal values through
binary `f64`**. All structs are pure value types (**0 heap allocations**);
heap-allocating `format()` methods are paired with zero-allocation
`format_into(mut buf []u8)`.

## Error Codes (`20700..20799`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_syntax` | `20701` | `.invalid_input` | Malformed decimal text in `parse` |
| `err_invalid_scale` | `20702` | `.invalid_input` | Scale `< 0` or `> max_decimal_scale` (`18`) |
| `err_invalid_rounding` | `20703` | `.invalid_input` | `.unset` `RoundingMode` |
| `err_overflow` | `20704` | `.invalid_input` | Result exceeds signed 64-bit mantissa or scale bounds |
| `err_division_by_zero` | `20705` | `.invalid_input` | Zero divisor in `DecimalContext.divide` or zero split parts |
| `err_inexact` | `20706` | `.invalid_input` | Non-zero digits would be discarded under `RoundingMode.exact` |
| `err_invalid_currency` | `20707` | `.invalid_input` | Invalid ISO-4217 3-letter uppercase ASCII currency code or zero-value `Currency` |
| `err_currency_mismatch` | `20708` | `.conflict` | Arithmetic attempted between `Money` values of different currencies |
| `err_uninitialized` | `20709` | `.invalid_input` | Operation on zero-value `DecimalContext{}` or `Money{}` |
| `err_buffer_too_small` | `20710` | `.invalid_input` | Caller buffer in `format_into` too small (left unchanged) |

## Constants & Policy Enum

- `pub const max_decimal_scale = u8(18)`
- `pub enum RoundingMode { unset, half_even, half_up, half_down, floor, ceiling, trunc, exact }`
  - Zero value `.unset` fails closed with `err_invalid_rounding`.
  - `.half_even`: ties to nearest even digit (banker's rounding).
  - `.half_up`: ties away from zero (`+0.5 -> +1`, `-0.5 -> -1`).
  - `.half_down`: ties toward zero (`+0.5 -> 0`, `-0.5 -> 0`).
  - `.floor`: toward `-∞`; `.ceiling`: toward `+∞`; `.trunc`: toward `0`.
  - `.exact`: succeeds iff discarded remainder is identically zero; otherwise fails with `err_inexact`.

## Public Types & Operations

### `Decimal` (value struct, 0 heap allocs)
- Private fields: `mantissa i64`, `scale u8` (`0 <= scale <= 18`). Note: `Decimal{}` represents exact `0` with scale `0` (valid numeric zero!).
- Constructors:
  - `pub fn from_i64(n i64) Decimal`
  - `pub fn from_scaled_i64(mantissa i64, scale u8) !Decimal` — rejects `scale > max_decimal_scale` with `err_invalid_scale`.
  - `pub fn parse(text string) !Decimal` — strict grammar: optional `+`/`-`, at least one ASCII digit, optional single `.` followed by digits (no leading/trailing whitespace, no underscores, no `NaN`/`Inf`/scientific exponent). Preserves input fractional scale (`'12.50'` -> mantissa `1250`, scale `2`). Negative zero inputs (`'-0'`, `'-0.00'`) normalize to exact signed-zero-free mantissa `0` with preserved scale (`'-0.00'` -> mantissa `0`, scale `2`, `format() == '0.00'`). Rejects overflow (`err_overflow`), scale `> 18` (`err_invalid_scale`), or syntax errors (`err_invalid_syntax`).
- Inspection & formatting:
  - `pub fn (d Decimal) mantissa() i64`, `scale() u8`, `is_zero() bool`, `is_negative() bool`, `sign() int` (`-1`, `0`, `+1`).
  - `pub fn (d Decimal) neg() !Decimal` — rejects `min_i64` negation overflow with `err_overflow`.
  - `pub fn (d Decimal) abs() !Decimal` — rejects `min_i64` overflow with `err_overflow`.
  - `pub fn (d Decimal) normalize() Decimal` — strips trailing fractional zeros (`12.500 -> 12.5`, `0.00 -> 0`).
  - `pub fn (d Decimal) compare(other Decimal) int` — exact total numeric ordering (`-1`, `0`, `+1`) using 128-bit alignment without overflow.
  - `pub fn (d Decimal) equals_numeric(other Decimal) bool` — `d.compare(other) == 0` (`12.50 == 12.5`).
  - `pub fn (d Decimal) round(target_scale u8, mode RoundingMode) !Decimal` — rounds/rescales `d` to exact `target_scale` using explicit `mode` (rejects `.unset`, `target_scale > 18`, overflow, or `.exact` remainder).
  - `pub fn (d Decimal) format_into(mut buf []u8) !int` — writes canonical base-10 string into `buf` (0 heap allocs), returning bytes written or `err_buffer_too_small` leaving `buf` untouched.
  - `pub fn (d Decimal) format() string` — returns newly allocated owned string (caller frees under `-gc none`).

### `DecimalContext` (explicit arithmetic policy; fail-closed zero value)
- Private fields: `max_scale u8`, `rounding RoundingMode`, `initialized bool`.
- `pub fn new_context(max_scale u8, rounding RoundingMode) !DecimalContext` — rejects `max_scale > max_decimal_scale` (`err_invalid_scale`) and `rounding == .unset` (`err_invalid_rounding`).
- `pub fn (c DecimalContext) is_valid() bool`, `max_scale() u8`, `rounding() RoundingMode`.
- `pub fn (c DecimalContext) add(a Decimal, b Decimal) !Decimal` — exact alignment at `max(a.scale, b.scale)`, then rounds to `c.max_scale` if exceeding `c.max_scale` using `c.rounding`.
- `pub fn (c DecimalContext) sub(a Decimal, b Decimal) !Decimal`
- `pub fn (c DecimalContext) mul(a Decimal, b Decimal) !Decimal` — exact 128-bit product `a.mantissa * b.mantissa` at scale `a.scale + b.scale`, rounded to `min(a.scale + b.scale, c.max_scale)` using `c.rounding`.
- `pub fn (c DecimalContext) divide(a Decimal, b Decimal) !Decimal` — rejects uninitialized context (`err_uninitialized`) and `b.is_zero()` (`err_division_by_zero`). Uses bounded digit/chunk unsigned long division on `u64` magnitudes (handling `|min_i64| = 2^63` and scale exponents up to `36` without ever invoking `math.bits.div_64` with `hi >= divisor`!):
  - Precedence: uninitialized (`20709`) → division by zero (`20705`) → unrounded integer quotient overflow (`20704`) → `.exact` non-zero remainder (`20706`) → post-rounding sign-aware `i64` range overflow (`20704`).

### `Currency` & `Money`
- `pub struct Currency` (inline `[3]u8` + `valid bool`, 0 heap allocs; zero value invalid).
  - `pub fn new_currency(code string) !Currency` — requires exact 3 ASCII uppercase letters (`A`..`Z`); rejects everything else with `err_invalid_currency`.
  - `pub fn (c Currency) is_valid() bool`, `code_bytes() [3]u8`, `equals(other Currency) bool`, `code() !string` (owned 3-byte string; fails with `err_invalid_currency` on zero-value `Currency{}`; caller frees under `-gc none`).
- `pub struct Money` (`amt Decimal`, `curr Currency`, `valid bool`, 0 heap allocs; zero value invalid).
  - `pub fn new_money(amount Decimal, currency Currency) !Money` — rejects invalid `currency` (`err_invalid_currency`).
  - `pub fn (m Money) is_valid() bool`, `amount() Decimal`, `currency() Currency`.
  - `pub fn (m Money) add(other Money, ctx DecimalContext) !Money` — rejects invalid/uninitialized args or mismatched currency (`err_currency_mismatch`).
  - `pub fn (m Money) sub(other Money, ctx DecimalContext) !Money`
  - `pub fn (m Money) mul_decimal(factor Decimal, ctx DecimalContext) !Money`
  - `pub fn (m Money) split_equal_into(mut out []Money) !` — splits `m` across `out.len > 0` parts at `m.amount.scale()` using unsigned magnitude division so even `min_i64` minor units split without overflow (e.g. `min_i64` across 3 parts yields `[-3074457345618258603, -3074457345618258603, -3074457345618258602]`), conserving exact total `sum(out) == m` with remainder units distributed from index `0` onward matching sign of `m`. Fails with `err_division_by_zero` if `out.len == 0` without mutating `out`.
  - `pub fn (m Money) format_into(mut buf []u8) !int` — writes `<amount> <CCC>` (e.g. `12.50 EUR`), 0 heap allocs, atomic on small buffer.
  - `pub fn (m Money) format() !string` — owned formatted string (fails with `err_uninitialized` on zero-value `Money{}`; caller frees under `-gc none`).
