module bytes

import base.errors
import memory

fn test_equal_mask_lanes() ! {
	b8 := [u8(0), 1, 0, 1, 1, 0, 2, 0]!
	assert equal_mask_8(b8, 0) == u8(165)
	assert equal_mask_8(b8, 1) == u8(26)
	assert equal_mask_8(b8, 2) == u8(64)
	assert equal_mask_8(b8, 9) == u8(0)

	b16 := [u8(0), 1, 0, 1, 1, 0, 2, 0, 0, 1, 0, 1, 1, 0, 2, 0]!
	assert equal_mask_16(b16, 0) == u16(165) | (u16(165) << 8)

	mut b32 := [32]u8{}
	b32[0] = 0x42
	b32[17] = 0x42
	b32[31] = 0x42
	assert equal_mask_32(b32, 0x42) == (u32(1) | (u32(1) << 17) | (u32(1) << 31))

	s := [u8(0), 1, 0, 1, 1, 0, 2, 0, 0, 9]
	defer {
		unsafe {
			s.free()
		}
	}
	m := equal_mask_slice(s, 0)!
	assert m == (u64(165) | (u64(1) << 8))

	too_big := []u8{len: 65}
	defer {
		unsafe {
			too_big.free()
		}
	}
	if _ := equal_mask_slice(too_big, 0) {
		assert false
	} else {
		assert errors.code_of(err) == err_block_too_large
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_swar_find_count_equal_ascii() {
	empty := []u8{}
	defer {
		unsafe {
			empty.free()
		}
	}
	assert find(empty, `a`) == none
	assert count_byte(empty, `a`) == 0
	assert is_ascii(empty)
	assert equal_bytes(empty, empty)

	buf := [u8(`0`), `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`, `a`, `b`, `c`, `d`, `e`, `f`,
		`Z`]
	defer {
		unsafe {
			buf.free()
		}
	}
	if idx := find(buf, `Z`) {
		assert idx == 16
	} else {
		assert false
	}
	assert find(buf, `X`) == none
	assert count_byte(buf, `Z`) == 1
	assert is_ascii(buf)

	needles := [u8(`f`), `2`]
	defer {
		unsafe {
			needles.free()
		}
	}
	if idx := find_any(buf, needles) {
		assert idx == 2
	} else {
		assert false
	}
	assert find_any(buf, empty) == none

	mut buf2 := buf.clone()
	defer {
		unsafe {
			buf2.free()
		}
	}
	assert equal_bytes(buf, buf2)
	buf2[16] = `Q`
	assert !equal_bytes(buf, buf2)
}

fn test_utf8_validation_cases() ! {
	// Valid ASCII + 2-byte + 3-byte + 4-byte
	valid := [u8(`A`), 0xc3, 0xa9, 0xe2, 0x82, 0xac, 0xf0, 0x9f, 0x98, 0x80]
	defer {
		unsafe {
			valid.free()
		}
	}
	validate_utf8(valid)!
	assert first_invalid_utf8_offset(valid) == none

	// Overlong after ASCII prefix
	overlong := [u8(65), 66, 67, 192, 175]
	defer {
		unsafe {
			overlong.free()
		}
	}
	if off := first_invalid_utf8_offset(overlong) {
		assert off == 3
	} else {
		assert false
	}
	if _ := validate_utf8(overlong) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_utf8
		errors.destroy_error(err)
	}

	// UTF-16 surrogate after ASCII prefix
	surrogate := [u8(97), 98, 237, 160, 128]
	defer {
		unsafe {
			surrogate.free()
		}
	}
	if off := first_invalid_utf8_offset(surrogate) {
		assert off == 2
	} else {
		assert false
	}

	// > U+10FFFF
	above_max := [u8(0xf4), 0x90, 0x80, 0x80]
	defer {
		unsafe {
			above_max.free()
		}
	}
	if off := first_invalid_utf8_offset(above_max) {
		assert off == 0
	} else {
		assert false
	}

	// Truncated 3-byte sequence after 8-byte ASCII fast-skip
	trunc := [u8(`a`), `b`, `c`, `d`, `e`, `f`, `g`, `h`, 0xe2, 0x82]
	defer {
		unsafe {
			trunc.free()
		}
	}
	if off := first_invalid_utf8_offset(trunc) {
		assert off == 8
	} else {
		assert false
	}
}

fn test_byte_transforms_and_aliasing() ! {
	mut a := [u8(15), 240, 170, 85]
	b := [u8(255), 15, 170, 255]
	mut out := []u8{len: 4}
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
		}
	}

	and_into(mut out, a, b, .forbid_overlap)!
	assert out[0] == 15 && out[1] == 0 && out[2] == 170 && out[3] == 85

	or_into(mut out, a, b, .forbid_overlap)!
	assert out[0] == 255 && out[1] == 255 && out[2] == 170 && out[3] == 255

	xor_into(mut a, a, b, .allow_overlap)!
	assert a[0] == 240 && a[1] == 255 && a[2] == 0 && a[3] == 170

	mut buf := [u8(1), 2, 3, 4, 5, 6]
	defer {
		unsafe {
			buf.free()
		}
	}
	if _ := xor_into(mut buf, buf, buf, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert buf[0] == 1 && buf[5] == 6

	mut stag := unsafe { buf[0..5] }
	if _ := xor_into(mut stag, buf[1..6], buf[0..5], .allow_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert buf[0] == 1 && buf[5] == 6

	if _ := xor_into(mut out, a, b, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := xor_into(mut out, a, buf, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	_ = memory.AliasPolicy.forbid_overlap
}

fn test_utf8_rfc3629_boundaries_and_nil_empty_slices() ! {
	// Invalid overlong 2-byte: C1 BF
	c1_bf := [u8(0xc1), 0xbf]
	defer {
		unsafe {
			c1_bf.free()
		}
	}
	assert first_invalid_utf8_offset(c1_bf) == ?int(0)
	if _ := validate_utf8(c1_bf) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_utf8
		errors.destroy_error(err)
	}

	// Valid 2-byte lower bound: C2 80 (U+0080)
	c2_80 := [u8(0xc2), 0x80]
	defer {
		unsafe {
			c2_80.free()
		}
	}
	assert first_invalid_utf8_offset(c2_80) == none
	validate_utf8(c2_80)!

	// Invalid overlong 3-byte: E0 9F BF
	e0_9f_bf := [u8(0xe0), 0x9f, 0xbf]
	defer {
		unsafe {
			e0_9f_bf.free()
		}
	}
	assert first_invalid_utf8_offset(e0_9f_bf) == ?int(0)

	// Valid 3-byte lower bound: E0 A0 80 (U+0800)
	e0_a0_80 := [u8(0xe0), 0xa0, 0x80]
	defer {
		unsafe {
			e0_a0_80.free()
		}
	}
	assert first_invalid_utf8_offset(e0_a0_80) == none
	validate_utf8(e0_a0_80)!

	// Valid pre-surrogate: ED 9F BF (U+D7FF)
	ed_9f_bf := [u8(0xed), 0x9f, 0xbf]
	defer {
		unsafe {
			ed_9f_bf.free()
		}
	}
	assert first_invalid_utf8_offset(ed_9f_bf) == none
	validate_utf8(ed_9f_bf)!

	// Invalid surrogate start: ED A0 80 (U+D800)
	ed_a0_80 := [u8(0xed), 0xa0, 0x80]
	defer {
		unsafe {
			ed_a0_80.free()
		}
	}
	assert first_invalid_utf8_offset(ed_a0_80) == ?int(0)

	// Invalid overlong 4-byte: F0 8F BF BF
	f0_8f_bf_bf := [u8(0xf0), 0x8f, 0xbf, 0xbf]
	defer {
		unsafe {
			f0_8f_bf_bf.free()
		}
	}
	assert first_invalid_utf8_offset(f0_8f_bf_bf) == ?int(0)

	// Valid 4-byte lower bound: F0 90 80 80 (U+10000)
	f0_90_80_80 := [u8(0xf0), 0x90, 0x80, 0x80]
	defer {
		unsafe {
			f0_90_80_80.free()
		}
	}
	assert first_invalid_utf8_offset(f0_90_80_80) == none
	validate_utf8(f0_90_80_80)!

	// Valid Unicode max: F4 8F BF BF (U+10FFFF)
	f4_8f_bf_bf := [u8(0xf4), 0x8f, 0xbf, 0xbf]
	defer {
		unsafe {
			f4_8f_bf_bf.free()
		}
	}
	assert first_invalid_utf8_offset(f4_8f_bf_bf) == none
	validate_utf8(f4_8f_bf_bf)!

	// Invalid above Unicode max: F4 90 80 80
	f4_90_80_80 := [u8(0xf4), 0x90, 0x80, 0x80]
	defer {
		unsafe {
			f4_90_80_80.free()
		}
	}
	assert first_invalid_utf8_offset(f4_90_80_80) == ?int(0)

	// Clean nil-backed empty slices
	empty := []u8{}
	mut empty_out := []u8{}
	assert find(empty, `a`) == none
	assert find_any(empty, empty) == none
	assert count_byte(empty, `a`) == 0
	assert equal_bytes(empty, empty)
	assert is_ascii(empty)
	assert first_invalid_utf8_offset(empty) == none
	validate_utf8(empty)!
	assert equal_mask_slice(empty, 0)! == 0
	xor_into(mut empty_out, empty, empty, .forbid_overlap)!
	and_into(mut empty_out, empty, empty, .forbid_overlap)!
	or_into(mut empty_out, empty, empty, .forbid_overlap)!
}
