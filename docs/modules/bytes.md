# Module `kernels.bytes` (P2 — Layer 1)

- **Import:** `import kernels.bytes` (when co-importing `vlib/bytes`, alias e.g. `import kernels.bytes as kbytes`)
- **Files:** `bytes/bytes.v`, `bytes/bytes_simd.h`, `bytes/sha256.v`, `bytes/two_way.v` (`module bytes`)
- **Runtime imports:** `kernels.cpu`, `memory`, `base.errors`
- **Canonical owner of:** lane-exact byte masks (`equal_mask_8`, `equal_mask_16`, `equal_mask_32`, `equal_mask_slice`), zero-overread SWAR/SIMD byte search (`find`, `find_any`, `find_subslice`, `count_byte`, `equal_bytes`, `is_ascii`), strict RFC 3629 UTF-8 validation (`validate_utf8`, `first_invalid_utf8_offset`), pure-V FIPS 180-4 SHA-256 (`sha256`, `Sha256Hasher`), and overlap-checked byte transforms (`xor_into`, `and_into`, `or_into`).

All functions perform **0 heap allocations on the success path**, use
alignment-safe byte loads (zero UBSan unaligned-pointer traps), never read a
single byte beyond slice bounds, and enforce the uniform `memory.AliasPolicy`
law on output transforms. On native x86-64 GCC/Clang builds, `bytes/bytes_simd.h`
provides bit-exact AVX2 (32-byte), SSE4.2 (16-byte), and baseline SSE2 (16-byte)
paths for `find`, Two-Way short-needle pair prefiltering (`find_subslice`),
`count_byte` (255-vector `sad_epu8` lane chunking), `is_ascii`, Keiser–Lemire
lookup-table UTF-8 validation inside `first_invalid_utf8_offset`, `equal_bytes`,
and `xor_into`/`and_into`/`or_into`. Note: inside this repository, `./bytes/` shadows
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
- `pub fn find_subslice(haystack []u8, needle []u8) ?int`
  - Returns the lowest 0-based byte offset of `needle` in `haystack`, or `none`. An empty needle matches at index `0`.
  - Uses Crochemore–Perrin Two-Way search (`O(n + m)` worst-case time, `O(1)` space, 0 heap allocations) combined with a bounded two-byte SIMD/SWAR prefilter for short needles (`2..32` bytes) that automatically switches to pure Two-Way if false candidates exceed the linear work budget.
- `pub fn count_byte(buf []u8, target u8) int` — exact count of occurrences of `target` in `buf`.
- `pub fn equal_bytes(a []u8, b []u8) bool` — exact byte-for-byte equality (8-byte word comparison + safe tail).

### Utf8Scan (Strict RFC 3629 Validation)
- `pub fn is_ascii(buf []u8) bool` — SWAR 8-byte high-bit (`0x8080808080808080`) scan + safe tail; returns `true` iff every byte `<= 0x7f`.
- `pub fn validate_utf8(buf []u8) !` — validates ASCII and multibyte sequences strictly per RFC 3629 via AVX2 / SSE4.2 Keiser–Lemire lookup-table SIMD on verified x86-64 hosts with a bit-exact SWAR/scalar fallback (rejecting overlong 2/3/4-byte encodings, UTF-16 surrogates `U+D800..U+DFFF`, codepoints `> U+10FFFF`, lone continuation bytes, and truncated trailing sequences with `err_invalid_utf8`).
- `pub fn first_invalid_utf8_offset(buf []u8) ?int` — returns the exact 0-based byte offset of the start byte of the first invalid UTF-8 sequence, or `none` if `buf` is valid UTF-8. SIMD paths always rewind to a verified codepoint boundary before handing off to the scalar tail so error offsets match bit-for-bit across all tiers.

### Cryptographic Digest (FIPS 180-4 SHA-256)
- `pub fn sha256(data []u8) [32]u8` — single-shot pure-V FIPS 180-4 SHA-256 digest (0 heap allocations, `-gc none` verified).
- `pub struct Sha256Hasher` — zero-allocation infallible streaming SHA-256 state. As an explicit exception to fail-closed zero values, `Sha256Hasher{}` is a valid empty hasher (lazily initialized to the standard FIPS 180-4 IV on first `update`/`finalize`). Follows the FIPS 180-4 64-bit bit-length counter (exact for byte-aligned messages `< 2^61` bytes).
- `pub fn new_sha256() Sha256Hasher` — initializes a streaming hasher with the FIPS 180-4 IV.
- `pub fn (mut h Sha256Hasher) update(data []u8)` — incrementally absorbs bytes into `h` (0 heap allocations; safe across arbitrary split boundaries).
- `pub fn (h Sha256Hasher) finalize() [32]u8` — returns the 32-byte digest from a stack snapshot without mutating `h`, allowing repeated `finalize()` calls and mid-stream checkpoint digests.
- `pub fn (mut h Sha256Hasher) reset()` — resets `h` to the empty FIPS 180-4 initial state for reuse.

### ByteTransform (Explicit Aliasing & Error Atomicity)
- `pub fn xor_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) !`
- `pub fn and_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) !`
- `pub fn or_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) !`
  - All three validate `policy != .unset` (`err_invalid_policy`) and `out.len == a.len && a.len == b.len` (`err_length_mismatch`) before touching `out`.
  - Under `.forbid_overlap`, reject any byte overlap between `out` and `a` or `b` with `err_overlap_denied`.
  - Under `.allow_overlap`, identical-start in-place aliasing (`out.data == a.data` or `out.data == b.data`) executes cleanly via alignment-safe 8-byte word loop + tail; partial staggered overlap is rejected atomically with `err_overlap_denied` before writing any byte.
