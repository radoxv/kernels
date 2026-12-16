# Module `kernels.edit` (Layer 1)

- **Import:** `import kernels.edit`
- **Files:** `edit/distance.v`, `edit/small.v`, `edit/myers.v`, `edit/blocks.v`, `edit/wavefront.v`, `edit/trace.v`, `edit/myers_simd.v`, `edit/edit_simd.h` (`module edit`)
- **Runtime imports:** `kernels.cpu`, `base.errors`, `math.bits` (zero dependency on `codec` or `memory`)
- **Canonical owner of:** zero-allocation exact unit-cost Levenshtein edit distance over `[]u8` and `[]u32` via prefix/suffix affix trimming, tiny-threshold specialization (`k <= 3`), and Ukkonen's tight banded DP (`distance_*_into`, `within_*_into`, `WithinOutcome`), Myers 64-bit bit-vector search (`MyersPatternU8`, `MyersPatternU32`, `compile_myers_*`, `myers_*`), multi-lane AVX2/SSE2 SIMD batch Myers (`distance_batch_into`, `within_batch_into`, `myers_*_u8_batch_into`), multi-word Block Myers with proved active-band pruning (`block_myers_*`), diamond-pruned exact unit-cost Wavefront Alignment (`wfa_*`), and iterative linear-space Hirschberg optimal edit script reconstruction (`EditOpKind`, `EditOp`, `EditScriptResult`, `hirschberg_*`).

All operations perform **0 heap allocations on the success path** under both
default GC and `-gc none` (verified leak-free by `make lsan`). Caller-supplied
scratch and output slices are left completely unchanged on error. On native
x86-64 GCC/Clang builds, `edit/edit_simd.h` accelerates batch Myers64 via
per-function `target("avx2")` (4x `u64` lanes) and baseline SSE2 (2x `u64`
lanes) gated on `cpu.host_dispatch_mask()` with bit-exact scalar fallback.

## Error Codes (`20950..20999`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_limit` | `20951` | `.invalid_input` | Negative length or negative `max_dist` |
| `err_scratch_too_small` | `20952` | `.invalid_input` | Caller `scratch` slice is shorter than required |
| `err_pattern_too_long` | `20953` | `.invalid_input` | Myers 64-bit pattern length exceeds `myers_max_pattern_len` (64) |
| `err_uninitialized` | `20954` | `.invalid_input` | Zero-value `MyersPatternU8{}` or `MyersPatternU32{}` queried without compilation |
| `err_overflow` | `20955` | `.invalid_input` | Scratch, output, or band-width arithmetic overflow |
| `err_output_too_small` | `20956` | `.invalid_input` | Caller output slice (`dst []EditOp`, `out []int`, or `out []WithinOutcome`) is shorter than required |
| `err_length_mismatch` | `20957` | `.invalid_input` | Mismatched `patterns.len` and `texts.len` in independent batch Myers APIs |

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

### Tiny-Threshold Specialization (`k <= 3`)
Inside `within_u8_into` and `within_u32_into` (after `err_scratch_too_small`
preflight validation), thresholds `k_eff <= 3` dispatch automatically to
`edit/small.v`:
- `k == 1`: `O(1)` post-affix-trim check (`tm == 1 && tn == 1`).
- `k == 2`: `mbleven` dominating edit models (`1..3` models) with 8-byte SWAR match extension.
- `k == 3`: stack-only `[4]int` diamond-pruned wavefront (`<= 7` match extensions).

### Multi-Word Block Myers (`m > 64`, `edit/blocks.v`)
- `pub fn block_myers_scratch_len(a_len int, b_len int) !int` — returns required `[]u64` scratch length (`259 * ((min(a_len, b_len) - 1) / 64 + 1)`, or `0` when empty).
- `pub fn block_myers_distance_u8_into(mut scratch []u64, a []u8, b []u8) !int` — full multi-word bit-vector Levenshtein with exact cross-word `D0` carry and horizontal delta propagation, handling both full (`m % 64 == 0`) and partial final words.
- `pub fn block_myers_within_u8_into(mut scratch []u64, a []u8, b []u8, max_dist int) !WithinOutcome` — active-band pruning `[first_block..last_block]` backed by the Lipschitz-1 block lower bound `2 * D[r, col] >= sc_above + sc_last - w`.

### Exact Unit-Cost Wavefront Alignment (`edit/wavefront.v`)
- `pub fn wfa_distance_scratch_len(a_len int, b_len int) !int`
- `pub fn wfa_within_scratch_len(a_len int, b_len int, max_dist int) !int`
- `pub fn wfa_distance_u8_into(mut scratch []int, a []u8, b []u8) !int`
- `pub fn wfa_within_u8_into(mut scratch []int, a []u8, b []u8, max_dist int) !WithinOutcome`
  - Diamond-pruned in-place `O(k)` wavefront with 8-byte SWAR match extension; preferred over `within_u8_into` for `k >= 4` on low-divergence sequences (`<= 10%` edits) while remaining exact for all divergences. For high-divergence or large-`k` inputs with `m > 64`, prefer `block_myers_*_u8_into`.

### Linear-Space Hirschberg Edit Script (`edit/trace.v`)
- `pub enum EditOpKind { equal, substitute, insert, delete }`
- `pub struct EditOp { pub: kind EditOpKind, a_idx int, b_idx int }`
- `pub struct EditScriptResult { pub: op_count int, distance int }`
- `pub fn hirschberg_scratch_len(a_len int, b_len int) !int` (`2 * (min(a_len, b_len) + 1)`)
- `pub fn hirschberg_output_len(a_len int, b_len int) !int` (`a_len + b_len`)
- `pub fn hirschberg_script_u8_into(mut dst []EditOp, mut scratch []int, a []u8, b []u8) !EditScriptResult`
  - Reconstructs a deterministic optimal alignment in `O(min(a.len, b.len))` working space via an explicit iterative stack (no recursion overflow risk). Preflights both `scratch` (`err_scratch_too_small`) and `dst` (`err_output_too_small`) before writing.

### Multi-Lane SIMD Batch Myers (`edit/myers_simd.v`, `edit/edit_simd.h`)
- `pub fn (p &MyersPatternU8) distance_batch_into(mut out []int, texts [][]u8) !`
- `pub fn (p &MyersPatternU8) within_batch_into(mut out []WithinOutcome, texts [][]u8, max_dist int) !`
- `pub fn myers_distance_u8_batch_into(mut out []int, patterns [][]u8, texts [][]u8) !`
- `pub fn myers_within_u8_batch_into(mut out []WithinOutcome, patterns [][]u8, texts [][]u8, max_dist int) !`
  - Uses a zero-allocation streaming lane queue (4 lanes AVX2, 2 lanes SSE2, portable scalar fallback) supporting heterogeneous text and pattern lengths without sorting or heap allocation, preserving original output index order and preflight error atomicity.
