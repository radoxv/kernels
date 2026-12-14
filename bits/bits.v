// Module bits provides portable bulk bit manipulation above vlib/math.bits:
// bulk popcount, bit-order-stable PEXT/PDEP (extract/deposit) fallbacks,
// Castagnoli CRC32C, bulk bitwise slice transforms, and bit search. 0 heap allocations.
module bits

import base.errors
import kernels.cpu
import math.bits as mbits
import memory

#include "@VMODROOT/bits/bits_simd.h"

fn C.kernels_bits_simd_crc32c_sse42(crc u32, data &u8, n u64) u32
fn C.kernels_bits_simd_popcount_u64_popcnt(words &u64, n u64) u64
fn C.kernels_bits_simd_popcount_bytes_popcnt(data &u8, n u64) u64
fn C.kernels_bits_simd_popcount_bytes_avx2(data &u8, n u64) u64
fn C.kernels_bits_simd_and_avx2(out &u64, a &u64, b &u64, n u64)
fn C.kernels_bits_simd_or_avx2(out &u64, a &u64, b &u64, n u64)
fn C.kernels_bits_simd_xor_avx2(out &u64, a &u64, b &u64, n u64)
fn C.kernels_bits_simd_not_avx2(out &u64, a &u64, n u64)
fn C.kernels_bits_simd_and_sse2(out &u64, a &u64, b &u64, n u64)
fn C.kernels_bits_simd_or_sse2(out &u64, a &u64, b &u64, n u64)
fn C.kernels_bits_simd_xor_sse2(out &u64, a &u64, b &u64, n u64)
fn C.kernels_bits_simd_not_sse2(out &u64, a &u64, n u64)

// Local stable error codes for module kernels.bits (20200..20299).
pub const err_length_mismatch = 20201
pub const err_invalid_policy = 20202
pub const err_overlap_denied = 20203
pub const err_invalid_bit_len = 20204
pub const err_buffer_too_small = 20205

// Castagnoli CRC32C reflected polynomial and standard initial state.
pub const crc32c_poly = u32(0x82f63b78)
pub const crc32c_init_value = u32(0xffffffff)

const crc32c_table = [
	u32(0x00000000),
	u32(0xf26b8303),
	u32(0xe13b70f7),
	u32(0x1350f3f4),
	u32(0xc79a971f),
	u32(0x35f1141c),
	u32(0x26a1e7e8),
	u32(0xd4ca64eb),
	u32(0x8ad958cf),
	u32(0x78b2dbcc),
	u32(0x6be22838),
	u32(0x9989ab3b),
	u32(0x4d43cfd0),
	u32(0xbf284cd3),
	u32(0xac78bf27),
	u32(0x5e133c24),
	u32(0x105ec76f),
	u32(0xe235446c),
	u32(0xf165b798),
	u32(0x030e349b),
	u32(0xd7c45070),
	u32(0x25afd373),
	u32(0x36ff2087),
	u32(0xc494a384),
	u32(0x9a879fa0),
	u32(0x68ec1ca3),
	u32(0x7bbcef57),
	u32(0x89d76c54),
	u32(0x5d1d08bf),
	u32(0xaf768bbc),
	u32(0xbc267848),
	u32(0x4e4dfb4b),
	u32(0x20bd8ede),
	u32(0xd2d60ddd),
	u32(0xc186fe29),
	u32(0x33ed7d2a),
	u32(0xe72719c1),
	u32(0x154c9ac2),
	u32(0x061c6936),
	u32(0xf477ea35),
	u32(0xaa64d611),
	u32(0x580f5512),
	u32(0x4b5fa6e6),
	u32(0xb93425e5),
	u32(0x6dfe410e),
	u32(0x9f95c20d),
	u32(0x8cc531f9),
	u32(0x7eaeb2fa),
	u32(0x30e349b1),
	u32(0xc288cab2),
	u32(0xd1d83946),
	u32(0x23b3ba45),
	u32(0xf779deae),
	u32(0x05125dad),
	u32(0x1642ae59),
	u32(0xe4292d5a),
	u32(0xba3a117e),
	u32(0x4851927d),
	u32(0x5b016189),
	u32(0xa96ae28a),
	u32(0x7da08661),
	u32(0x8fcb0562),
	u32(0x9c9bf696),
	u32(0x6ef07595),
	u32(0x417b1dbc),
	u32(0xb3109ebf),
	u32(0xa0406d4b),
	u32(0x522bee48),
	u32(0x86e18aa3),
	u32(0x748a09a0),
	u32(0x67dafa54),
	u32(0x95b17957),
	u32(0xcba24573),
	u32(0x39c9c670),
	u32(0x2a993584),
	u32(0xd8f2b687),
	u32(0x0c38d26c),
	u32(0xfe53516f),
	u32(0xed03a29b),
	u32(0x1f682198),
	u32(0x5125dad3),
	u32(0xa34e59d0),
	u32(0xb01eaa24),
	u32(0x42752927),
	u32(0x96bf4dcc),
	u32(0x64d4cecf),
	u32(0x77843d3b),
	u32(0x85efbe38),
	u32(0xdbfc821c),
	u32(0x2997011f),
	u32(0x3ac7f2eb),
	u32(0xc8ac71e8),
	u32(0x1c661503),
	u32(0xee0d9600),
	u32(0xfd5d65f4),
	u32(0x0f36e6f7),
	u32(0x61c69362),
	u32(0x93ad1061),
	u32(0x80fde395),
	u32(0x72966096),
	u32(0xa65c047d),
	u32(0x5437877e),
	u32(0x4767748a),
	u32(0xb50cf789),
	u32(0xeb1fcbad),
	u32(0x197448ae),
	u32(0x0a24bb5a),
	u32(0xf84f3859),
	u32(0x2c855cb2),
	u32(0xdeeedfb1),
	u32(0xcdbe2c45),
	u32(0x3fd5af46),
	u32(0x7198540d),
	u32(0x83f3d70e),
	u32(0x90a324fa),
	u32(0x62c8a7f9),
	u32(0xb602c312),
	u32(0x44694011),
	u32(0x5739b3e5),
	u32(0xa55230e6),
	u32(0xfb410cc2),
	u32(0x092a8fc1),
	u32(0x1a7a7c35),
	u32(0xe811ff36),
	u32(0x3cdb9bdd),
	u32(0xceb018de),
	u32(0xdde0eb2a),
	u32(0x2f8b6829),
	u32(0x82f63b78),
	u32(0x709db87b),
	u32(0x63cd4b8f),
	u32(0x91a6c88c),
	u32(0x456cac67),
	u32(0xb7072f64),
	u32(0xa457dc90),
	u32(0x563c5f93),
	u32(0x082f63b7),
	u32(0xfa44e0b4),
	u32(0xe9141340),
	u32(0x1b7f9043),
	u32(0xcfb5f4a8),
	u32(0x3dde77ab),
	u32(0x2e8e845f),
	u32(0xdce5075c),
	u32(0x92a8fc17),
	u32(0x60c37f14),
	u32(0x73938ce0),
	u32(0x81f80fe3),
	u32(0x55326b08),
	u32(0xa759e80b),
	u32(0xb4091bff),
	u32(0x466298fc),
	u32(0x1871a4d8),
	u32(0xea1a27db),
	u32(0xf94ad42f),
	u32(0x0b21572c),
	u32(0xdfeb33c7),
	u32(0x2d80b0c4),
	u32(0x3ed04330),
	u32(0xccbbc033),
	u32(0xa24bb5a6),
	u32(0x502036a5),
	u32(0x4370c551),
	u32(0xb11b4652),
	u32(0x65d122b9),
	u32(0x97baa1ba),
	u32(0x84ea524e),
	u32(0x7681d14d),
	u32(0x2892ed69),
	u32(0xdaf96e6a),
	u32(0xc9a99d9e),
	u32(0x3bc21e9d),
	u32(0xef087a76),
	u32(0x1d63f975),
	u32(0x0e330a81),
	u32(0xfc588982),
	u32(0xb21572c9),
	u32(0x407ef1ca),
	u32(0x532e023e),
	u32(0xa145813d),
	u32(0x758fe5d6),
	u32(0x87e466d5),
	u32(0x94b49521),
	u32(0x66df1622),
	u32(0x38cc2a06),
	u32(0xcaa7a905),
	u32(0xd9f75af1),
	u32(0x2b9cd9f2),
	u32(0xff56bd19),
	u32(0x0d3d3e1a),
	u32(0x1e6dcdee),
	u32(0xec064eed),
	u32(0xc38d26c4),
	u32(0x31e6a5c7),
	u32(0x22b65633),
	u32(0xd0ddd530),
	u32(0x0417b1db),
	u32(0xf67c32d8),
	u32(0xe52cc12c),
	u32(0x1747422f),
	u32(0x49547e0b),
	u32(0xbb3ffd08),
	u32(0xa86f0efc),
	u32(0x5a048dff),
	u32(0x8ecee914),
	u32(0x7ca56a17),
	u32(0x6ff599e3),
	u32(0x9d9e1ae0),
	u32(0xd3d3e1ab),
	u32(0x21b862a8),
	u32(0x32e8915c),
	u32(0xc083125f),
	u32(0x144976b4),
	u32(0xe622f5b7),
	u32(0xf5720643),
	u32(0x07198540),
	u32(0x590ab964),
	u32(0xab613a67),
	u32(0xb831c993),
	u32(0x4a5a4a90),
	u32(0x9e902e7b),
	u32(0x6cfbad78),
	u32(0x7fab5e8c),
	u32(0x8dc0dd8f),
	u32(0xe330a81a),
	u32(0x115b2b19),
	u32(0x020bd8ed),
	u32(0xf0605bee),
	u32(0x24aa3f05),
	u32(0xd6c1bc06),
	u32(0xc5914ff2),
	u32(0x37faccf1),
	u32(0x69e9f0d5),
	u32(0x9b8273d6),
	u32(0x88d28022),
	u32(0x7ab90321),
	u32(0xae7367ca),
	u32(0x5c18e4c9),
	u32(0x4f48173d),
	u32(0xbd23943e),
	u32(0xf36e6f75),
	u32(0x0105ec76),
	u32(0x12551f82),
	u32(0xe03e9c81),
	u32(0x34f4f86a),
	u32(0xc69f7b69),
	u32(0xd5cf889d),
	u32(0x27a40b9e),
	u32(0x79b737ba),
	u32(0x8bdcb4b9),
	u32(0x988c474d),
	u32(0x6ae7c44e),
	u32(0xbe2da0a5),
	u32(0x4c4623a6),
	u32(0x5f16d052),
	u32(0xad7d5351),
]!

// popcount_u64 returns the number of set bits in word (0 -> 0).
pub fn popcount_u64(word u64) int {
	return mbits.ones_count_64(word)
}

// popcount_u32 returns the number of set bits in word (0 -> 0).
pub fn popcount_u32(word u32) int {
	return mbits.ones_count_32(word)
}

fn popcount_u64_slice_with_mask(words []u64, mask u64) u64 {
	avx2_mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
	if words.len >= 16 && (mask & avx2_mask) == avx2_mask {
		return C.kernels_bits_simd_popcount_bytes_avx2(&u8(words.data), u64(words.len) * 8)
	}
	if words.len > 0 && (mask & cpu.feature_bit(.popcnt)) != 0 {
		return C.kernels_bits_simd_popcount_u64_popcnt(&u64(words.data), u64(words.len))
	}
	mut total := u64(0)
	for w in words {
		total += u64(mbits.ones_count_64(w))
	}
	return total
}

// popcount_u64_slice returns the total set bit count across all elements of words.
pub fn popcount_u64_slice(words []u64) u64 {
	return popcount_u64_slice_with_mask(words, cpu.host_dispatch_mask())
}

fn popcount_bytes_with_mask(data []u8, mask u64) u64 {
	avx2_mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
	if data.len >= 64 && (mask & avx2_mask) == avx2_mask {
		return C.kernels_bits_simd_popcount_bytes_avx2(&u8(data.data), u64(data.len))
	}
	if data.len >= 16 && (mask & cpu.feature_bit(.popcnt)) != 0 {
		return C.kernels_bits_simd_popcount_bytes_popcnt(&u8(data.data), u64(data.len))
	}
	mut total := u64(0)
	mut i := 0
	for data.len - i >= 8 {
		mut w := u64(0)
		unsafe {
			vmemcpy(&w, &u8(data.data) + i, 8)
		}
		total += u64(mbits.ones_count_64(w))
		i += 8
	}
	for i < data.len {
		total += u64(mbits.ones_count_8(data[i]))
		i++
	}
	return total
}

// popcount_bytes returns the total set bit count across all bytes of data (0 overread).
pub fn popcount_bytes(data []u8) u64 {
	return popcount_bytes_with_mask(data, cpu.host_dispatch_mask())
}

// extract_u64 packs bits of word selected by mask contiguously into the lowest bits (PEXT).
pub fn extract_u64(word u64, mask u64) u64 {
	mut res := u64(0)
	mut dst_bit := u64(1)
	mut m := mask
	for m != 0 {
		lsb := m & (~m + 1)
		if (word & lsb) != 0 {
			res |= dst_bit
		}
		dst_bit <<= 1
		m &= m - 1
	}
	return res
}

// deposit_u64 scatters the lowest popcount(mask) bits of word into positions selected by mask (PDEP).
// Extra higher bits of word are deterministically ignored.
pub fn deposit_u64(word u64, mask u64) u64 {
	mut res := u64(0)
	mut src_bit := u64(1)
	mut m := mask
	for m != 0 {
		lsb := m & (~m + 1)
		if (word & src_bit) != 0 {
			res |= lsb
		}
		src_bit <<= 1
		m &= m - 1
	}
	return res
}

// extract_u32 packs bits of word selected by mask contiguously into the lowest bits.
pub fn extract_u32(word u32, mask u32) u32 {
	return u32(extract_u64(u64(word), u64(mask)))
}

// deposit_u32 scatters the lowest popcount(mask) bits of word into positions selected by mask.
pub fn deposit_u32(word u32, mask u32) u32 {
	return u32(deposit_u64(u64(word), u64(mask)))
}

// crc32c_init returns the standard initial Castagnoli CRC32C register (0xffffffff).
pub fn crc32c_init() u32 {
	return crc32c_init_value
}

fn crc32c_update_with_mask(crc u32, data []u8, mask u64) u32 {
	if data.len >= 8 && (mask & cpu.feature_bit(.sse42)) != 0 {
		return C.kernels_bits_simd_crc32c_sse42(crc, &u8(data.data), u64(data.len))
	}
	mut c := crc
	for b in data {
		c = (c >> 8) ^ crc32c_table[u8(c ^ u32(b))]
	}
	return c
}

// crc32c_update incrementally folds data into running CRC32C register crc.
pub fn crc32c_update(crc u32, data []u8) u32 {
	return crc32c_update_with_mask(crc, data, cpu.host_dispatch_mask())
}

// crc32c_finalize applies the standard final XOR (0xffffffff) to crc.
pub fn crc32c_finalize(crc u32) u32 {
	return crc ^ crc32c_init_value
}

// crc32c computes the standard Castagnoli CRC32C checksum over data.
pub fn crc32c(data []u8) u32 {
	return crc32c_finalize(crc32c_update(crc32c_init(), data))
}

fn check_u64_alias(out []u64, src []u64, policy memory.AliasPolicy) ! {
	if out.len == 0 {
		return
	}
	out_start := u64(out.data)
	out_end := out_start + u64(out.len) * 8
	src_start := u64(src.data)
	src_end := src_start + u64(src.len) * 8
	if out_start < src_end && src_start < out_end {
		if policy == .forbid_overlap || out_start != src_start {
			return errors.new_literal(err_overlap_denied, .conflict, 'overlap denied by alias policy')
		}
	}
}

fn bitwise_and_into_with_mask(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy, mask u64, allow_simd bool) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != a.len || a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_u64_alias(out, a, policy)!
	check_u64_alias(out, b, policy)!
	avx2_mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
	if out.len >= 4 && (mask & avx2_mask) == avx2_mask {
		C.kernels_bits_simd_and_avx2(&u64(out.data), &u64(a.data), &u64(b.data), u64(out.len))
		return
	}
	if out.len >= 4 && allow_simd {
		C.kernels_bits_simd_and_sse2(&u64(out.data), &u64(a.data), &u64(b.data), u64(out.len))
		return
	}
	for i := 0; i < out.len; i++ {
		out[i] = a[i] & b[i]
	}
}

// bitwise_and_into computes out[i] = a[i] & b[i] with explicit AliasPolicy and error atomicity.
pub fn bitwise_and_into(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy) ! {
	bitwise_and_into_with_mask(mut out, a, b, policy, cpu.host_dispatch_mask(), cpu.simd_compiled())!
}

fn bitwise_or_into_with_mask(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy, mask u64, allow_simd bool) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != a.len || a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_u64_alias(out, a, policy)!
	check_u64_alias(out, b, policy)!
	avx2_mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
	if out.len >= 4 && (mask & avx2_mask) == avx2_mask {
		C.kernels_bits_simd_or_avx2(&u64(out.data), &u64(a.data), &u64(b.data), u64(out.len))
		return
	}
	if out.len >= 4 && allow_simd {
		C.kernels_bits_simd_or_sse2(&u64(out.data), &u64(a.data), &u64(b.data), u64(out.len))
		return
	}
	for i := 0; i < out.len; i++ {
		out[i] = a[i] | b[i]
	}
}

// bitwise_or_into computes out[i] = a[i] | b[i] with explicit AliasPolicy and error atomicity.
pub fn bitwise_or_into(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy) ! {
	bitwise_or_into_with_mask(mut out, a, b, policy, cpu.host_dispatch_mask(), cpu.simd_compiled())!
}

fn bitwise_xor_into_with_mask(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy, mask u64, allow_simd bool) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != a.len || a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_u64_alias(out, a, policy)!
	check_u64_alias(out, b, policy)!
	avx2_mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
	if out.len >= 4 && (mask & avx2_mask) == avx2_mask {
		C.kernels_bits_simd_xor_avx2(&u64(out.data), &u64(a.data), &u64(b.data), u64(out.len))
		return
	}
	if out.len >= 4 && allow_simd {
		C.kernels_bits_simd_xor_sse2(&u64(out.data), &u64(a.data), &u64(b.data), u64(out.len))
		return
	}
	for i := 0; i < out.len; i++ {
		out[i] = a[i] ^ b[i]
	}
}

// bitwise_xor_into computes out[i] = a[i] ^ b[i] with explicit AliasPolicy and error atomicity.
pub fn bitwise_xor_into(mut out []u64, a []u64, b []u64, policy memory.AliasPolicy) ! {
	bitwise_xor_into_with_mask(mut out, a, b, policy, cpu.host_dispatch_mask(), cpu.simd_compiled())!
}

fn bitwise_not_into_with_mask(mut out []u64, a []u64, policy memory.AliasPolicy, mask u64, allow_simd bool) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != a.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_u64_alias(out, a, policy)!
	avx2_mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
	if out.len >= 4 && (mask & avx2_mask) == avx2_mask {
		C.kernels_bits_simd_not_avx2(&u64(out.data), &u64(a.data), u64(out.len))
		return
	}
	if out.len >= 4 && allow_simd {
		C.kernels_bits_simd_not_sse2(&u64(out.data), &u64(a.data), u64(out.len))
		return
	}
	for i := 0; i < out.len; i++ {
		out[i] = ~a[i]
	}
}

// bitwise_not_into computes out[i] = ~a[i] with explicit AliasPolicy and error atomicity.
pub fn bitwise_not_into(mut out []u64, a []u64, policy memory.AliasPolicy) ! {
	bitwise_not_into_with_mask(mut out, a, policy, cpu.host_dispatch_mask(), cpu.simd_compiled())!
}

// find_first_set_u64_slice returns the 0-based bit index of the lowest set bit across words, or none.
pub fn find_first_set_u64_slice(words []u64) ?u64 {
	for i, w in words {
		if w != 0 {
			return u64(i) * 64 + u64(mbits.trailing_zeros_64(w))
		}
	}
	return none
}

// decode_set_bits_into enumerates all set bit positions in words within [0, bit_len)
// in ascending order into dst using CTZ and clear-lowest-bit (w &= w - 1), returning
// the count of written indices (0 heap allocations).
// Bits at positions >= bit_len in the final partial word and any words beyond
// ceil(bit_len / 64) are strictly masked and ignored.
// On error (err_invalid_bit_len or err_buffer_too_small), dst is left unchanged.
pub fn decode_set_bits_into(mut dst []int, words []u64, bit_len int) !int {
	if bit_len < 0 {
		return errors.new_literal(err_invalid_bit_len, .invalid_input, 'negative bit length')
	}
	if bit_len == 0 {
		return 0
	}
	full_words := bit_len / 64
	rem_bits := bit_len % 64
	needed_words := full_words + if rem_bits > 0 { 1 } else { 0 }
	if words.len < needed_words {
		return errors.new_literal(err_invalid_bit_len, .invalid_input, 'word slice shorter than bit length')
	}
	tail_mask := if rem_bits > 0 { (u64(1) << u64(rem_bits)) - u64(1) } else { u64(0) }
	if dst.len < bit_len {
		mut total_set := if full_words > 0 {
			popcount_u64_slice(unsafe { words[0..full_words] })
		} else {
			u64(0)
		}
		if rem_bits > 0 {
			total_set += u64(mbits.ones_count_64(words[full_words] & tail_mask))
		}
		if total_set > u64(dst.len) {
			return errors.new_literal(err_buffer_too_small, .invalid_input, 'destination buffer too small for set bits')
		}
		if total_set == 0 {
			return 0
		}
	}

	mut out_idx := 0
	for wi := 0; wi < full_words; wi++ {
		mut w := words[wi]
		base := wi * 64
		for w != 0 {
			tz := mbits.trailing_zeros_64(w)
			dst[out_idx] = base + tz
			out_idx++
			w &= w - 1
		}
	}
	if rem_bits > 0 {
		mut w := words[full_words] & tail_mask
		base := full_words * 64
		for w != 0 {
			tz := mbits.trailing_zeros_64(w)
			dst[out_idx] = base + tz
			out_idx++
			w &= w - 1
		}
	}
	return out_idx
}
