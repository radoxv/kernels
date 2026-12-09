module bytes

fn oracle_find(buf []u8, target u8) ?int {
	for i, b in buf {
		if b == target {
			return i
		}
	}
	return none
}

fn oracle_first_invalid_utf8(buf []u8) ?int {
	mut i := 0
	for i < buf.len {
		b0 := buf[i]
		if b0 <= 0x7f {
			i++
			continue
		}
		mut seq_len := 0
		mut min_cp := u32(0)
		mut cp := u32(0)
		if (b0 & 0xe0) == 0xc0 {
			seq_len = 2
			min_cp = 0x80
			cp = u32(b0 & 0x1f)
		} else if (b0 & 0xf0) == 0xe0 {
			seq_len = 3
			min_cp = 0x800
			cp = u32(b0 & 0x0f)
		} else if (b0 & 0xf8) == 0xf0 {
			seq_len = 4
			min_cp = 0x10000
			cp = u32(b0 & 0x07)
		} else {
			return i
		}
		if i + seq_len > buf.len {
			return i
		}
		for k := 1; k < seq_len; k++ {
			bk := buf[i + k]
			if (bk & 0xc0) != 0x80 {
				return i
			}
			cp = (cp << 6) | u32(bk & 0x3f)
		}
		if cp < min_cp || (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff {
			return i
		}
		i += seq_len
	}
	return none
}

fn check_exact_cap_find(n int) {
	mut exact := []u8{len: n}
	defer {
		unsafe {
			exact.free()
		}
	}
	for i := 0; i < n; i++ {
		exact[i] = u8((i * 13 + 7) & 0x7f)
	}
	if n > 0 {
		exact[n - 1] = 0xfe
		if idx := find(exact, 0xfe) {
			assert idx == n - 1
		} else {
			assert false
		}
	}
	assert find(exact, 0xff) == none
}

fn test_law_zero_overread_find_lengths_and_offsets() {
	// Nil-backed empty slice
	nil_empty := []u8{}
	assert find(nil_empty, 0) == none

	mut buf := []u8{len: 137}
	defer {
		unsafe {
			buf.free()
		}
	}
	for i := 0; i < buf.len; i++ {
		buf[i] = u8((i * 31 + 5) & 0xff)
	}
	for start in 0 .. 8 {
		for n in 0 .. 130 {
			sub := unsafe { buf[start..start + n] }
			assert find(sub, 0x42) == oracle_find(sub, 0x42)
			assert find(sub, 0x00) == oracle_find(sub, 0x00)
		}
	}
	for n in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
		check_exact_cap_find(n)
	}
}

fn test_law_utf8_matches_codepoint_decoder_oracle() {
	// Test valid and invalid byte sequences with varying ASCII prefix lengths
	mut buf := []u8{len: 32}
	defer {
		unsafe {
			buf.free()
		}
	}
	for prefix in 0 .. 17 {
		for i := 0; i < prefix; i++ {
			buf[i] = u8(`a` + (i % 26))
		}
		// 1) Overlong 2-byte: 0xC1 0x81
		buf[prefix] = 0xc1
		buf[prefix + 1] = 0x81
		assert first_invalid_utf8_offset(buf[0..prefix + 2]) == oracle_first_invalid_utf8(buf[0..prefix + 2])
		// 2) Valid 3-byte: U+20AC (0xE2 0x82 0xAC)
		buf[prefix] = 0xe2
		buf[prefix + 1] = 0x82
		buf[prefix + 2] = 0xac
		assert first_invalid_utf8_offset(buf[0..prefix + 3]) == oracle_first_invalid_utf8(buf[0..prefix + 3])
		// 3) Surrogate U+D800 (0xED 0xA0 0x80)
		buf[prefix] = 0xed
		buf[prefix + 1] = 0xa0
		buf[prefix + 2] = 0x80
		assert first_invalid_utf8_offset(buf[0..prefix + 3]) == oracle_first_invalid_utf8(buf[0..prefix + 3])
		// 4) Valid 4-byte: U+10FFFF (0xF4 0x8F 0xBF 0xBF)
		buf[prefix] = 0xf4
		buf[prefix + 1] = 0x8f
		buf[prefix + 2] = 0xbf
		buf[prefix + 3] = 0xbf
		assert first_invalid_utf8_offset(buf[0..prefix + 4]) == oracle_first_invalid_utf8(buf[0..prefix + 4])
		// 5) Out-of-range 4-byte: 0xF4 0x90 0x80 0x80
		buf[prefix] = 0xf4
		buf[prefix + 1] = 0x90
		buf[prefix + 2] = 0x80
		buf[prefix + 3] = 0x80
		assert first_invalid_utf8_offset(buf[0..prefix + 4]) == oracle_first_invalid_utf8(buf[0..prefix + 4])
	}
}

fn test_law_xor_into_involution_unaligned_lengths() ! {
	mut a := []u8{len: 37}
	mut b := []u8{len: 37}
	mut out := []u8{len: 37}
	mut rt := []u8{len: 37}
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
			rt.free()
		}
	}
	for i := 0; i < 37; i++ {
		a[i] = u8(i * 7 + 3)
		b[i] = u8(i * 11 + 5)
	}
	xor_into(mut out, a, b, .forbid_overlap)!
	xor_into(mut rt, out, b, .forbid_overlap)!
	assert equal_bytes(rt, a)
}
