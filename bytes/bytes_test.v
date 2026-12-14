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
	assert find_subslice(empty, empty) == ?int(0)
}

fn test_find_subslice_two_way_cases() {
	empty := []u8{}
	hay := 'hello\x00world hello\x00world'.bytes()
	n_world := 'world'.bytes()
	n_nul := '\x00w'.bytes()
	n_absent := 'xyz'.bytes()
	n_long := 'hello\x00world hello\x00world!'.bytes()
	n_one := 'w'.bytes()
	defer {
		unsafe {
			hay.free()
			n_world.free()
			n_nul.free()
			n_absent.free()
			n_long.free()
			n_one.free()
		}
	}

	assert find_subslice(empty, empty) == ?int(0)
	assert find_subslice(hay, empty) == ?int(0)
	assert find_subslice(empty, n_one) == none
	assert find_subslice(hay, n_long) == none
	assert find_subslice(hay, hay) == ?int(0)
	assert find_subslice(hay, n_one) == ?int(6)
	assert find_subslice(hay, n_world) == ?int(6)
	assert find_subslice(hay, n_nul) == ?int(5)
	assert find_subslice(hay, n_absent) == none

	// Periodic and tricky critical-factorization needles (including 'cbbc' and 'aaab').
	h_cbbc := 'xbbcbbc'.bytes()
	n_cbbc := 'cbbc'.bytes()
	defer {
		unsafe {
			h_cbbc.free()
			n_cbbc.free()
		}
	}
	assert find_subslice(h_cbbc, n_cbbc) == ?int(3)

	// Adversarial periodic prefix flooding short-needle prefilter into Two-Way fallback:
	// needle is a*12 + 'b' + a*11 (prefilter probes b0='a' at 0 and b1='b' at off1=12).
	// Placing two blocks of (a*12 + b*12) at the start produces 24 false pair hits before
	// offset 36 (16th hit at offset 27 < 16*24=384), forcing the Two-Way fallback path.
	mut adv_hay := []u8{len: 2048, init: u8(`a`)}
	mut adv_ndl := []u8{len: 24, init: u8(`a`)}
	defer {
		unsafe {
			adv_hay.free()
			adv_ndl.free()
		}
	}
	for k := 12; k < 24; k++ {
		adv_hay[k] = u8(`b`)
	}
	for k := 36; k < 48; k++ {
		adv_hay[k] = u8(`b`)
	}
	adv_ndl[12] = u8(`b`)
	assert find_subslice(adv_hay, adv_ndl) == none
	adv_hay[2000 + 12] = u8(`b`)
	assert find_subslice(adv_hay, adv_ndl) == ?int(2000)

	// Alternating periodic needle ("ab"*12) with many false pair matches ("ab"*11 + "ac").
	mut alt_ndl := []u8{len: 24}
	mut alt_hay := []u8{len: 1024}
	defer {
		unsafe {
			alt_ndl.free()
			alt_hay.free()
		}
	}
	for i := 0; i < 24; i++ {
		alt_ndl[i] = if (i & 1) == 0 { u8(`a`) } else { u8(`b`) }
	}
	for blk := 0; blk < 40; blk++ {
		base := blk * 24
		for i := 0; i < 22; i++ {
			alt_hay[base + i] = if (i & 1) == 0 { u8(`a`) } else { u8(`b`) }
		}
		alt_hay[base + 22] = u8(`a`)
		alt_hay[base + 23] = u8(`c`)
	}
	for i := 960; i < 1024; i++ {
		alt_hay[i] = u8(`x`)
	}
	assert find_subslice(alt_hay, alt_ndl) == none
	for i := 0; i < 24; i++ {
		alt_hay[980 + i] = alt_ndl[i]
	}
	assert find_subslice(alt_hay, alt_ndl) == ?int(980)

	// Long needle (> 32 bytes) periodic and non-periodic.
	mut long_hay := []u8{len: 300}
	mut long_ndl := []u8{len: 48}
	defer {
		unsafe {
			long_hay.free()
			long_ndl.free()
		}
	}
	for i := 0; i < 300; i++ {
		long_hay[i] = u8(`a` + (i % 3))
	}
	for i := 0; i < 48; i++ {
		long_ndl[i] = u8(`a` + ((i + 1) % 3))
	}
	assert find_subslice(long_hay, long_ndl) == ?int(1)
	long_ndl[47] = u8(`z`)
	assert find_subslice(long_hay, long_ndl) == none
	long_hay[250 + 47] = u8(`z`)
	assert find_subslice(long_hay, long_ndl) == ?int(250)
}
