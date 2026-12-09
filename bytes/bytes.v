// Module bytes provides lane-exact byte equality masks, zero-overread SWAR byte search,
// strict RFC 3629 UTF-8 validation, and overlap-policy-checked byte transforms.
// All operations perform 0 heap allocations.
module bytes

import base.errors
import memory

// Local stable error codes for module kernels.bytes (20300..20399).
pub const err_invalid_policy = 20301
pub const err_length_mismatch = 20302
pub const err_overlap_denied = 20303
pub const err_block_too_large = 20304
pub const err_invalid_utf8 = 20305

@[inline]
fn bswap64(w u64) u64 {
	return ((w & u64(0x00000000000000ff)) << 56) | ((w & u64(0x000000000000ff00)) << 40) | ((w & u64(0x0000000000ff0000)) << 24) | ((w & u64(0x00000000ff000000)) << 8) | ((w & u64(0x000000ff00000000)) >> 8) | ((w & u64(0x0000ff0000000000)) >> 24) | ((w & u64(0x00ff000000000000)) >> 40) | ((w & u64(0xff00000000000000)) >> 56)
}

@[inline]
fn load_u64_le(ptr &u8) u64 {
	mut w := u64(0)
	unsafe {
		vmemcpy(&w, ptr, 8)
	}
	$if !little_endian {
		return bswap64(w)
	}
	return w
}

@[inline]
fn store_u64_le(ptr &u8, val u64) {
	mut w := val
	$if !little_endian {
		w = bswap64(val)
	}
	unsafe {
		vmemcpy(ptr, &w, 8)
	}
}

@[inline]
fn equal_mask_word(w u64, broadcast u64) u8 {
	v := w ^ broadcast
	eq := ~((v & u64(0x7f7f7f7f7f7f7f7f)) + u64(0x7f7f7f7f7f7f7f7f)) & ~v & u64(0x8080808080808080)
	return u8(((eq >> 7) * u64(0x0102040810204080)) >> 56)
}

// equal_mask_8 returns an 8-bit mask where bit i is 1 iff block[i] == target.
pub fn equal_mask_8(block [8]u8, target u8) u8 {
	broadcast := u64(target) * u64(0x0101010101010101)
	w := load_u64_le(unsafe { &u8(&block[0]) })
	return equal_mask_word(w, broadcast)
}

// equal_mask_16 returns a 16-bit mask where bit i is 1 iff block[i] == target.
pub fn equal_mask_16(block [16]u8, target u8) u16 {
	broadcast := u64(target) * u64(0x0101010101010101)
	lo := u16(equal_mask_word(load_u64_le(unsafe { &u8(&block[0]) }), broadcast))
	hi := u16(equal_mask_word(load_u64_le(unsafe { &u8(&block[8]) }), broadcast))
	return lo | (hi << 8)
}

// equal_mask_32 returns a 32-bit mask where bit i is 1 iff block[i] == target.
pub fn equal_mask_32(block [32]u8, target u8) u32 {
	broadcast := u64(target) * u64(0x0101010101010101)
	b0 := u32(equal_mask_word(load_u64_le(unsafe { &u8(&block[0]) }), broadcast))
	b1 := u32(equal_mask_word(load_u64_le(unsafe { &u8(&block[8]) }), broadcast))
	b2 := u32(equal_mask_word(load_u64_le(unsafe { &u8(&block[16]) }), broadcast))
	b3 := u32(equal_mask_word(load_u64_le(unsafe { &u8(&block[24]) }), broadcast))
	return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

// equal_mask_slice returns a bitmask for up to 64 bytes where bit i is 1 iff block[i] == target.
// Rejects block.len > 64 with err_block_too_large.
pub fn equal_mask_slice(block []u8, target u8) !u64 {
	if block.len > 64 {
		return errors.new_literal(err_block_too_large, .invalid_input, 'block length exceeds 64 bytes')
	}
	broadcast := u64(target) * u64(0x0101010101010101)
	mut mask := u64(0)
	mut i := 0
	for block.len - i >= 8 {
		m := equal_mask_word(load_u64_le(unsafe { &u8(block.data) + i }), broadcast)
		mask |= u64(m) << u64(i)
		i += 8
	}
	for i < block.len {
		if block[i] == target {
			mask |= u64(1) << u64(i)
		}
		i++
	}
	return mask
}

// find returns the first index of target in buf using zero-overread SWAR search, or none.
pub fn find(buf []u8, target u8) ?int {
	broadcast := u64(target) * u64(0x0101010101010101)
	mut i := 0
	for buf.len - i >= 8 {
		w := load_u64_le(unsafe { &u8(buf.data) + i })
		v := w ^ broadcast
		if ((v - u64(0x0101010101010101)) & ~v & u64(0x8080808080808080)) != 0 {
			for j := 0; j < 8; j++ {
				if buf[i + j] == target {
					return i + j
				}
			}
		}
		i += 8
	}
	for i < buf.len {
		if buf[i] == target {
			return i
		}
		i++
	}
	return none
}

// find_any returns the lowest index in buf matching any byte in needles, or none.
pub fn find_any(buf []u8, needles []u8) ?int {
	if needles.len == 0 || buf.len == 0 {
		return none
	}
	mut table := [4]u64{}
	for b in needles {
		table[b >> 6] |= u64(1) << u64(b & 63)
	}
	for i, b in buf {
		if (table[b >> 6] & (u64(1) << u64(b & 63))) != 0 {
			return i
		}
	}
	return none
}

// count_byte returns the exact number of occurrences of target in buf.
pub fn count_byte(buf []u8, target u8) int {
	broadcast := u64(target) * u64(0x0101010101010101)
	mut count := 0
	mut i := 0
	for buf.len - i >= 8 {
		v := load_u64_le(unsafe { &u8(buf.data) + i }) ^ broadcast
		eq := ~((v & u64(0x7f7f7f7f7f7f7f7f)) + u64(0x7f7f7f7f7f7f7f7f)) & ~v & u64(0x8080808080808080)
		count += int(((eq >> 7) * u64(0x0101010101010101)) >> 56)
		i += 8
	}
	for i < buf.len {
		if buf[i] == target {
			count++
		}
		i++
	}
	return count
}

// equal_bytes reports exact byte-for-byte equality between a and b.
pub fn equal_bytes(a []u8, b []u8) bool {
	if a.len != b.len {
		return false
	}
	mut i := 0
	for a.len - i >= 8 {
		if load_u64_le(unsafe { &u8(a.data) + i }) != load_u64_le(unsafe { &u8(b.data) + i }) {
			return false
		}
		i += 8
	}
	for i < a.len {
		if a[i] != b[i] {
			return false
		}
		i++
	}
	return true
}

// is_ascii reports whether every byte in buf is <= 0x7f.
pub fn is_ascii(buf []u8) bool {
	mut i := 0
	for buf.len - i >= 8 {
		if (load_u64_le(unsafe { &u8(buf.data) + i }) & u64(0x8080808080808080)) != 0 {
			return false
		}
		i += 8
	}
	for i < buf.len {
		if buf[i] > 0x7f {
			return false
		}
		i++
	}
	return true
}

// validate_utf8 checks that buf is strictly valid RFC 3629 UTF-8.
pub fn validate_utf8(buf []u8) ! {
	if _ := first_invalid_utf8_offset(buf) {
		return errors.new_literal(err_invalid_utf8, .invalid_input, 'invalid utf-8 sequence')
	}
}

// first_invalid_utf8_offset returns the 0-based byte offset of the first invalid UTF-8 byte sequence, or none.
pub fn first_invalid_utf8_offset(buf []u8) ?int {
	mut i := 0
	for i < buf.len {
		for buf.len - i >= 8
			&& (load_u64_le(unsafe { &u8(buf.data) + i }) & u64(0x8080808080808080)) == 0 {
			i += 8
		}
		if i >= buf.len {
			break
		}
		b0 := buf[i]
		if b0 <= 0x7f {
			i++
			continue
		}
		if b0 >= 0xc2 && b0 <= 0xdf {
			if buf.len - i < 2 {
				return i
			}
			b1 := buf[i + 1]
			if b1 < 0x80 || b1 > 0xbf {
				return i
			}
			i += 2
			continue
		}
		if b0 >= 0xe0 && b0 <= 0xef {
			if buf.len - i < 3 {
				return i
			}
			b1 := buf[i + 1]
			b2 := buf[i + 2]
			if b0 == 0xe0 {
				if b1 < 0xa0 || b1 > 0xbf {
					return i
				}
			} else if b0 == 0xed {
				if b1 < 0x80 || b1 > 0x9f {
					return i
				}
			} else {
				if b1 < 0x80 || b1 > 0xbf {
					return i
				}
			}
			if b2 < 0x80 || b2 > 0xbf {
				return i
			}
			i += 3
			continue
		}
		if b0 >= 0xf0 && b0 <= 0xf4 {
			if buf.len - i < 4 {
				return i
			}
			b1 := buf[i + 1]
			b2 := buf[i + 2]
			b3 := buf[i + 3]
			if b0 == 0xf0 {
				if b1 < 0x90 || b1 > 0xbf {
					return i
				}
			} else if b0 == 0xf4 {
				if b1 < 0x80 || b1 > 0x8f {
					return i
				}
			} else {
				if b1 < 0x80 || b1 > 0xbf {
					return i
				}
			}
			if b2 < 0x80 || b2 > 0xbf || b3 < 0x80 || b3 > 0xbf {
				return i
			}
			i += 4
			continue
		}
		return i
	}
	return none
}

fn check_u8_alias(out []u8, src []u8, policy memory.AliasPolicy) ! {
	if out.len == 0 {
		return
	}
	out_start := u64(out.data)
	out_end := out_start + u64(out.len)
	src_start := u64(src.data)
	src_end := src_start + u64(src.len)
	if out_start < src_end && src_start < out_end {
		if policy == .forbid_overlap || out_start != src_start {
			return errors.new_literal(err_overlap_denied, .conflict, 'overlap denied by alias policy')
		}
	}
}

// xor_into computes out[i] = a[i] ^ b[i] with explicit memory.AliasPolicy and error atomicity.
pub fn xor_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != a.len || a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_u8_alias(out, a, policy)!
	check_u8_alias(out, b, policy)!
	mut i := 0
	for out.len - i >= 8 {
		va := load_u64_le(unsafe { &u8(a.data) + i })
		vb := load_u64_le(unsafe { &u8(b.data) + i })
		store_u64_le(unsafe { &u8(out.data) + i }, va ^ vb)
		i += 8
	}
	for i < out.len {
		out[i] = a[i] ^ b[i]
		i++
	}
}

// and_into computes out[i] = a[i] & b[i] with explicit memory.AliasPolicy and error atomicity.
pub fn and_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != a.len || a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_u8_alias(out, a, policy)!
	check_u8_alias(out, b, policy)!
	mut i := 0
	for out.len - i >= 8 {
		va := load_u64_le(unsafe { &u8(a.data) + i })
		vb := load_u64_le(unsafe { &u8(b.data) + i })
		store_u64_le(unsafe { &u8(out.data) + i }, va & vb)
		i += 8
	}
	for i < out.len {
		out[i] = a[i] & b[i]
		i++
	}
}

// or_into computes out[i] = a[i] | b[i] with explicit memory.AliasPolicy and error atomicity.
pub fn or_into(mut out []u8, a []u8, b []u8, policy memory.AliasPolicy) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if out.len != a.len || a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	check_u8_alias(out, a, policy)!
	check_u8_alias(out, b, policy)!
	mut i := 0
	for out.len - i >= 8 {
		va := load_u64_le(unsafe { &u8(a.data) + i })
		vb := load_u64_le(unsafe { &u8(b.data) + i })
		store_u64_le(unsafe { &u8(out.data) + i }, va | vb)
		i += 8
	}
	for i < out.len {
		out[i] = a[i] | b[i]
		i++
	}
}
