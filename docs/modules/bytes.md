# Module `kernels.bytes` (P2 — Layer 1)

- **Import:** `import kernels.bytes` (when co-importing `vlib/bytes`, alias e.g. `import kernels.bytes as kbytes`)
- **Files:** `bytes/bytes.v`, `bytes/bytes_simd.h` (`module bytes`)
- **Runtime imports:** `kernels.cpu`, `memory`, `base.errors`
- **Canonical owner of:** lane-exact byte masks (`equal_mask_8`, `equal_mask_16`, `equal_mask_32`, `equal_mask_slice`), zero-overread SWAR/SIMD byte search (`find`, `find_any`, `count_byte`, `equal_bytes`, `is_ascii`), strict RFC 3629 UTF-8 validation (`validate_utf8`, `first_invalid_utf8_offset`), and overlap-checked byte transforms (`xor_into`, `and_into`, `or_into`).

All functions perform **0 heap allocations on the success path**, use
alignment-safe byte loads (zero UBSan unaligned-pointer traps), never read a
single byte beyond slice bounds, and enforce the uniform `memory.AliasPolicy`
law on output transforms. On native x86-64 GCC/Clang builds, `bytes/bytes_simd.h`
provides bit-exact AVX2 (32-byte) and baseline SSE2 (16-byte) paths for `find`,
`count_byte` (255-vector `sad_epu8` lane chunking), `is_ascii`, UTF-8 ASCII
prefix skipping inside `first_invalid_utf8_offset`, `equal_bytes`, and
`xor_into`/`and_into`/`or_into`. Note: inside this repository, `./bytes/` shadows
`vlib/bytes` (`tools/check_imports.py` forbids bare `import bytes`); external
consumers co-importing `vlib/bytes` alias `import kernels.bytes as kbytes`.

## Error Codes (`20300..20399`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `20301` | `.invalid_input` | `.unset` `memory.AliasPolicy` |
| `err_length_mismatch` | `20302` | `.invalid_input` | Input/output slice lengths differ |
| `err_overlap_denied` | `20303` | `.conflict` | Overlapping output/input byte range under `.forbid_overlap` or clobbering partial overlap |
| `err_block_too_large` | `20304` | `.invalid_input` | `equal_mask_slice` input length exceeds 64 bytes |
| `err_invalid_utf8` | `20305` | `.invalid_input` | Input violates RFC 3629 UTF-8 encoding |

## Public Operations

### ByteMask (Exact Lane Mapping: Bit `i` == `block[i] == target`)
- `pub fn equal_mask_8(block [8]u8, target u8) u8`
- `pub fn equal_mask_16(block [16]u8, target u8) u16`
- `pub fn equal_mask_32(block [32]u8, target u8) u32`
- `pub fn equal_mask_slice(block []u8, target u8) !u64` — rejects `block.len > 64` with `err_block_too_large`. Bits `>= block.len` are guaranteed `0`.

### ByteSearch (Zero-Overread SWAR)
- `pub fn find(buf []u8, target u8) ?int`
  - Uses SWAR 8-byte `has_zero_byte((word ^ broadcast(target)))` loop over full 8-byte blocks strictly within `0 .. buf.len - (buf.len % 8)`, followed by scalar tail scan over the remaining `0..7` bytes. Never reads past `buf.len`. Returns first matching index or `none`.
- `pub fn find_any(buf []u8, needles []u8) ?int`
  - Builds a stack-local 256-bit (`[4]u64`) needle lookup table (0 heap allocs) and returns the lowest index in `buf` matching any byte in `needles`, or `none` if `needles.len == 0` or no match.
- `pub fn count_byte(buf []u8, target u8) int` — exact count of occurrences of `target` in `buf`.
- `pub fn equal_bytes(a []u8, b []u8) bool` — exact byte-for-byte equality (8-byte word comparison + safe tail).

### Utf8Scan (Strict RFC 3629 Validation)
- `pub fn is_ascii(buf []u8) bool` — SWAR 8-byte high-bit (`0x8080808080808080`) scan + safe tail; returns `true` iff every byte `<= 0x7f`.
- `pub fn validate_utf8(buf []u8) !` — fast-skips 8-byte ASCII chunks via SWAR high-bit check and validates all multibyte sequences strictly per RFC 3629 (rejecting overlong 2/3/4-byte encodings, UTF-16 surrogates `U+D800..U+DFFF`, codepoints `> U+10FFFF`, lone continuation bytes, and truncated trailing sequences with `err_invalid_utf8`).
- `pub fn first_invalid_utf8_offset(buf []u8) ?int` — returns the exact 0-based byte offset of the first invalid UTF-8 sequence, or `none` if `buf` is valid UTF-8.

### ByteTransform (Explicit Aliasing & Error Atomicity)
- `pub fn xor_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) !`
- `pub fn and_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) !`
- `pub fn or_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) !`
  - All three validate `policy != .unset` (`err_invalid_policy`) and `out.len == a.len && a.len == b.len` (`err_length_mismatch`) before touching `out`.
  - Under `.forbid_overlap`, reject any byte overlap between `out` and `a` or `b` with `err_overlap_denied`.
  - Under `.allow_overlap`, identical-start in-place aliasing (`out.data == a.data` or `out.data == b.data`) executes cleanly via alignment-safe 8-byte word loop + tail; partial staggered overlap is rejected atomically with `err_overlap_denied` before writing any byte.
