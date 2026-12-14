# Module `kernels.edit` (Layer 0)

- **Import:** `import kernels.edit`
- **Files:** `edit/distance.v`, `edit/myers.v` (`module edit`)
- **Runtime imports:** `base.errors` (zero dependency on `codec` or `memory`)
- **Canonical owner of:** zero-allocation exact unit-cost Levenshtein edit distance over `[]u8` and `[]u32` via prefix/suffix affix trimming and Ukkonen's tight banded DP (`distance_u8_into`, `distance_u32_into`, `within_u8_into`, `within_u32_into`, `WithinOutcome`), plus Myers 64-bit bit-vector search for patterns of up to 64 symbols (`MyersPatternU8`, `MyersPatternU32`, `compile_myers_u8`, `compile_myers_u32`, `myers_distance_*`, `myers_within_*`).

All operations perform **0 heap allocations on the success path** under both
default GC and `-gc none` (verified leak-free by `make lsan`). Caller-supplied
scratch slices (`mut scratch []int`) are left completely unchanged on error.

## Error Codes (`21000..21099`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_limit` | `21001` | `.invalid_input` | Negative length or negative `max_dist` |
| `err_scratch_too_small` | `21002` | `.invalid_input` | Caller `scratch` slice is shorter than required for the trimmed DP width |
| `err_pattern_too_long` | `21003` | `.invalid_input` | Myers 64-bit pattern length exceeds `myers_max_pattern_len` (64) |
| `err_uninitialized` | `21004` | `.invalid_input` | Zero-value `MyersPatternU8{}` or `MyersPatternU32{}` queried without compilation |
| `err_overflow` | `21005` | `.invalid_input` | Scratch or band-width arithmetic overflow |

## Public Types & Constants

- `pub const myers_max_pattern_len = 64`
- `pub struct WithinOutcome`
  - `within bool` — `true` iff the exact Levenshtein distance is `<= max_dist`. Exceeding `max_dist` is an ordinary domain outcome (`within == false`, `distance == 0`), never an error.
  - `distance int` — exact edit distance when `within == true`; `0` when `within == false`.
- `pub struct MyersPatternU8` — concrete, value-typed precompiled 64-bit equality masks (`[256]u64`) for a `[]u8` pattern of length `0..64` (0 heap allocations; zero value fails closed with `err_uninitialized`).
- `pub struct MyersPatternU32` — concrete, value-typed precompiled 64-bit equality masks in a 128-slot open-addressed table (`load factor <= 0.5`, 0 heap allocations) for any `[]u32` symbol pattern of length `0..64` (zero value fails closed with `err_uninitialized`).

## Public Operations

### Scratch Sizing
- `pub fn distance_scratch_len(a_len int, b_len int) !int` — returns the maximum `scratch` length needed by `distance_u8_into` / `distance_u32_into` (`min(a_len, b_len) + 1`, or `0` when either input is empty).
- `pub fn within_scratch_len(a_len int, b_len int, max_dist int) !int` — returns the maximum `scratch` length needed by `within_u8_into` / `within_u32_into` (`min(max_dist, min(a_len, b_len)) + 1`, or `0` when empty, `max_dist == 0`, or `|a_len - b_len| > max_dist`).

### Affix-Trimmed Levenshtein & Ukkonen Banded Threshold
Common prefixes are stripped first, and common suffixes are stripped strictly
from the post-prefix residue so overlapping affixes (such as `'aba'` vs `'a'`)
are never double-counted.
- `pub fn distance_u8_into(mut scratch []int, a []u8, b []u8) !int`
- `pub fn distance_u32_into(mut scratch []int, a []u32, b []u32) !int`
- `pub fn within_u8_into(mut scratch []int, a []u8, b []u8, max_dist int) !WithinOutcome`
- `pub fn within_u32_into(mut scratch []int, a []u32, b []u32, max_dist int) !WithinOutcome`
  - Uses shifted diagonal coordinates in-place inside `scratch` with exact tight Ukkonen bounds (`delta + 2 * ((k_eff - delta) / 2) + 1`) and per-row minimum early exit.
  - On `err_invalid_limit`, `err_scratch_too_small`, or `err_overflow`, `scratch` is left bit-for-bit untouched.

### Myers 64-Bit Bit-Vector Search (`0..64` Symbols)
- `pub fn compile_myers_u8(pattern []u8) !MyersPatternU8`
- `pub fn (p &MyersPatternU8) len() int`
- `pub fn (p &MyersPatternU8) is_valid() bool`
- `pub fn (p &MyersPatternU8) distance(text []u8) !int`
- `pub fn (p &MyersPatternU8) within(text []u8, max_dist int) !WithinOutcome`
- `pub fn myers_distance_u8(pattern []u8, text []u8) !int`
- `pub fn myers_within_u8(pattern []u8, text []u8, max_dist int) !WithinOutcome`
- `pub fn compile_myers_u32(pattern []u32) !MyersPatternU32`
- `pub fn (p &MyersPatternU32) len() int`
- `pub fn (p &MyersPatternU32) is_valid() bool`
- `pub fn (p &MyersPatternU32) distance(text []u32) !int`
- `pub fn (p &MyersPatternU32) within(text []u32, max_dist int) !WithinOutcome`
- `pub fn myers_distance_u32(pattern []u32, text []u32) !int`
- `pub fn myers_within_u32(pattern []u32, text []u32, max_dist int) !WithinOutcome`

**Compiled-pattern invariant:** Precompiled `MyersPatternU8` / `MyersPatternU32`
masks are anchored to the original compiled pattern indices; never trim affixes
from `text` externally before querying a compiled pattern. The one-shot
`myers_distance_*` and `myers_within_*` helpers trim affixes before compiling a
fresh local mask table on the stack.
