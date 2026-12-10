# Module `kernels.bits` (P2 — Layer 1)

- **Import:** `import kernels.bits`
- **Files:** `bits/bits.v`, `bits/bits_simd.h` (`module bits`)
- **Runtime imports:** `kernels.cpu`, `memory`, `base.errors`, `math.bits` (vlib)
- **Canonical owner of:** bulk popcount (`popcount_u64`, `popcount_u32`, `popcount_u64_slice`, `popcount_bytes`), portable PEXT/PDEP (`extract_u64`, `deposit_u64`, `extract_u32`, `deposit_u32`), Castagnoli CRC32C (`crc32c_init`, `crc32c_update`, `crc32c_finalize`, `crc32c`), bulk bitwise slice transforms (`bitwise_and_into`, `bitwise_or_into`, `bitwise_xor_into`, `bitwise_not_into`), and `find_first_set_u64_slice`.

Builds directly above `vlib/math.bits` without reimplementing scalar bit
intrinsics, adding portable bulk bit manipulation, bit-order-stable PEXT/PDEP
fallbacks, compile-time 256-entry table-driven RFC 3720 / iSCSI Castagnoli
CRC32C, and confined x86-64 GCC/Clang SIMD paths (`bits/bits_simd.h`: SSE4.2
CRC32C, AVX2 PSHUFB nibble popcount with 31-vector lane-overflow guards,
POPCNT word/byte popcount, and AVX2/SSE2 bulk bitwise transforms). All functions
perform **0 heap allocations on the success path** and match the scalar
reference bit-for-bit.

## Error Codes (`20200..20299`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_length_mismatch` | `20201` | `.invalid_input` | Slice lengths differ in bulk bitwise `*_into` operation |
| `err_invalid_policy` | `20202` | `.invalid_input` | `.unset` `memory.AliasPolicy` |
| `err_overlap_denied` | `20203` | `.conflict` | Disallowed or staggered partial overlap between `out` and inputs |

## Public Operations

### Popcount (Zero Valid)
- `pub fn popcount_u64(word u64) int` — delegates to `math.bits.ones_count_64(word)`; `0 -> 0`.
- `pub fn popcount_u32(word u32) int` — delegates to `math.bits.ones_count_32(word)`; `0 -> 0`.
- `pub fn popcount_u64_slice(words []u64) u64` — exact sum of set bits across all words (`[] -> 0`).
- `pub fn popcount_bytes(data []u8) u64` — exact sum of set bits across all bytes (`[] -> 0`), using 8-byte word accumulation + safe byte tail (0 overread).

### Portable Parallel Bit Extract & Deposit (PEXT / PDEP)
- `pub fn extract_u64(word u64, mask u64) u64`
  - Contiguously packs bits of `word` selected by set bits of `mask` into the lowest `popcount(mask)` bits of the result, preserving LSB-to-MSB bit order (`mask == 0 -> 0`).
- `pub fn deposit_u64(word u64, mask u64) u64`
  - Scatters the lowest `popcount(mask)` bits of `word` into the bit positions selected by `mask`, preserving LSB-to-MSB bit order. Extra higher bits of `word` above `popcount(mask)` are deterministically ignored (`mask == 0 -> 0`).
- `pub fn extract_u32(word u32, mask u32) u32`
- `pub fn deposit_u32(word u32, mask u32) u32`

### Castagnoli CRC32C (Polynomial `0x82F63B78`, Reflected)
- `pub const crc32c_poly = u32(0x82f63b78)`
- `pub const crc32c_init_value = u32(0xffffffff)`
- `pub fn crc32c_init() u32` — returns `crc32c_init_value` (`0xffffffff`).
- `pub fn crc32c_update(crc u32, data []u8) u32` — updates running CRC32C state across `data` using the SSE4.2 hardware path on x86-64 GCC/Clang builds or a compile-time constant 256-entry Castagnoli lookup table fallback (0 heap allocs, 0 global mutable state).
- `pub fn crc32c_finalize(crc u32) u32` — returns `crc ^ u32(0xffffffff)`.
- `pub fn crc32c(data []u8) u32` — `crc32c_finalize(crc32c_update(crc32c_init(), data))`. Standard check vector: `crc32c("123456789".bytes()) == u32(0xe3069283)`.

### Bulk Bitwise Slice Operations & Bit Search
All `bitwise_*_into` operations enforce the uniform `memory.AliasPolicy` law
(`docs/ownership-lifetime.md` §2A): `.forbid_overlap` rejects any overlap,
`.allow_overlap` permits disjoint or identical-start in-place spans and rejects
staggered partial overlap atomically with `err_overlap_denied`.
- `pub fn bitwise_and_into(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy) !`
- `pub fn bitwise_or_into(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy) !`
- `pub fn bitwise_xor_into(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy) !`
- `pub fn bitwise_not_into(mut out []u64, a []u64, policy memory.AliasPolicy) !`
- `pub fn find_first_set_u64_slice(words []u64) ?u64` — returns 0-based bit index (`u64(word_idx) * 64 + u64(trailing_zeros_64(w))`) of the lowest set bit across `words`, or `none` if all words are zero.
