module bytes

import kernels.cpu

fn test_simd_find_tiers_and_lanes() {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	empty := []u8{}
	for t := 0; t < 3; t++ {
		assert find_with_mask(empty, u8(0x42), tier_masks[t], tier_allow[t]) == none
	}

	// Lengths 0..257 with absent and present targets.
	mut buf := []u8{len: 257}
	defer {
		unsafe { buf.free() }
	}
	for i := 0; i < buf.len; i++ {
		buf[i] = u8((i % 250) + 1)
	}
	targets := [u8(0), u8(1), u8(16), u8(32), u8(250)]!
	for n := 0; n <= 257; n++ {
		sub := unsafe { buf[..n] }
		for target in targets {
			oracle := find_with_mask(sub, target, 0, false)
			for t := 0; t < 3; t++ {
				assert find_with_mask(sub, target, tier_masks[t], tier_allow[t]) == oracle
			}
		}
	}

	// Specific lane positions: 0, 15, 16, 31 (bit 31 movemask sign bit!), 32, last, absent.
	mut lanes := []u8{len: 70, init: u8(`a`)}
	defer {
		unsafe { lanes.free() }
	}
	lane_positions := [0, 15, 16, 31, 32, 69]!
	for pos in lane_positions {
		lanes[pos] = u8(`Z`)
		for t := 0; t < 3; t++ {
			res := find_with_mask(lanes, u8(`Z`), tier_masks[t], tier_allow[t]) or { -1 }
			assert res == pos
		}
		lanes[pos] = u8(`a`)
	}
	for t := 0; t < 3; t++ {
		assert find_with_mask(lanes, u8(`Z`), tier_masks[t], tier_allow[t]) == none
	}

	// Unaligned sub-slice offsets 0..31 on exact-cap allocation.
	for off := 0; off < 32; off++ {
		mut exact := []u8{len: off + 65, init: u8(`x`)}
		exact[off + 64] = u8(`!`)
		sub := unsafe { exact[off..off + 65] }
		for t := 0; t < 3; t++ {
			res := find_with_mask(sub, u8(`!`), tier_masks[t], tier_allow[t]) or { -1 }
			assert res == 64
		}
		unsafe { exact.free() }
	}
}

fn test_simd_count_byte_tiers_and_overflow_boundaries() {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	empty := []u8{}
	for t := 0; t < 3; t++ {
		assert count_byte_with_mask(empty, u8(`a`), tier_masks[t], tier_allow[t]) == 0
	}

	mut buf := []u8{len: 257}
	defer {
		unsafe { buf.free() }
	}
	for i := 0; i < buf.len; i++ {
		buf[i] = u8(i & 7)
	}
	for n := 0; n <= 257; n++ {
		sub := unsafe { buf[..n] }
		oracle := count_byte_with_mask(sub, u8(3), 0, false)
		for t := 0; t < 3; t++ {
			assert count_byte_with_mask(sub, u8(3), tier_masks[t], tier_allow[t]) == oracle
		}
	}

	// 255-vector accumulator boundaries: 254*32, 255*32, 256*32, 511*32, 512*32.
	chunk_lens := [254 * 32, 255 * 32, 256 * 32, 511 * 32, 512 * 32]!
	for n in chunk_lens {
		mut all_match := []u8{len: n, init: u8(0x5a)}
		for t := 0; t < 3; t++ {
			assert count_byte_with_mask(all_match, u8(0x5a), tier_masks[t], tier_allow[t]) == n
			assert count_byte_with_mask(all_match, u8(0x5b), tier_masks[t], tier_allow[t]) == 0
		}
		unsafe { all_match.free() }
	}
}

fn test_simd_is_ascii_and_equal_bytes_tiers() {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	empty := []u8{}
	for t := 0; t < 3; t++ {
		assert is_ascii_with_mask(empty, tier_masks[t], tier_allow[t])
		assert equal_bytes_with_mask(empty, empty, tier_masks[t], tier_allow[t])
	}

	mut a := []u8{len: 257, init: u8(`A`)}
	mut b := []u8{len: 257, init: u8(`A`)}
	defer {
		unsafe {
			a.free()
			b.free()
		}
	}
	for n := 0; n <= 257; n++ {
		sa := unsafe { a[..n] }
		sb := unsafe { b[..n] }
		for t := 0; t < 3; t++ {
			assert is_ascii_with_mask(sa, tier_masks[t], tier_allow[t])
			assert equal_bytes_with_mask(sa, sb, tier_masks[t], tier_allow[t])
		}
	}

	// Non-ASCII byte at every position 0..70.
	mut ascii := []u8{len: 70, init: u8(`z`)}
	defer {
		unsafe { ascii.free() }
	}
	for pos := 0; pos < 70; pos++ {
		ascii[pos] = u8(0x80)
		for t := 0; t < 3; t++ {
			assert !is_ascii_with_mask(ascii, tier_masks[t], tier_allow[t])
		}
		ascii[pos] = u8(`z`)
	}

	// Mismatch at every position 0..70.
	mut cmp_a := []u8{len: 70, init: u8(`k`)}
	mut cmp_b := []u8{len: 70, init: u8(`k`)}
	defer {
		unsafe {
			cmp_a.free()
			cmp_b.free()
		}
	}
	for pos := 0; pos < 70; pos++ {
		cmp_b[pos] = u8(`m`)
		for t := 0; t < 3; t++ {
			assert !equal_bytes_with_mask(cmp_a, cmp_b, tier_masks[t], tier_allow[t])
		}
		cmp_b[pos] = u8(`k`)
	}
}

fn test_simd_utf8_straddling_boundaries() {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	// Valid and invalid 2/3/4-byte UTF-8 sequences after ASCII prefixes of len 14..35
	// (straddling 16B and 32B SIMD boundaries).
	for prefix_len := 14; prefix_len <= 35; prefix_len++ {
		// Valid 4-byte sequence (U+1F600: f0 9f 98 80) + trailing ASCII.
		mut valid := []u8{len: prefix_len + 20, init: u8(`a`)}
		valid[prefix_len] = u8(0xf0)
		valid[prefix_len + 1] = u8(0x9f)
		valid[prefix_len + 2] = u8(0x98)
		valid[prefix_len + 3] = u8(0x80)
		for t := 0; t < 3; t++ {
			assert first_invalid_utf8_offset_with_mask(valid, tier_masks[t], tier_allow[t]) == none
		}
		unsafe { valid.free() }

		// Invalid 2-byte overlong (c1 80).
		mut inv2 := []u8{len: prefix_len + 10, init: u8(`a`)}
		inv2[prefix_len] = u8(0xc1)
		inv2[prefix_len + 1] = u8(0x80)
		for t := 0; t < 3; t++ {
			off := first_invalid_utf8_offset_with_mask(inv2, tier_masks[t], tier_allow[t]) or { -1 }
			assert off == prefix_len
		}
		unsafe { inv2.free() }

		// Invalid 3-byte surrogate (ed a0 80).
		mut inv3 := []u8{len: prefix_len + 10, init: u8(`a`)}
		inv3[prefix_len] = u8(0xed)
		inv3[prefix_len + 1] = u8(0xa0)
		inv3[prefix_len + 2] = u8(0x80)
		for t := 0; t < 3; t++ {
			off := first_invalid_utf8_offset_with_mask(inv3, tier_masks[t], tier_allow[t]) or { -1 }
			assert off == prefix_len
		}
		unsafe { inv3.free() }

		// Invalid 4-byte bad continuation at byte +3 (f0 9f 98 7f).
		mut inv4 := []u8{len: prefix_len + 10, init: u8(`a`)}
		inv4[prefix_len] = u8(0xf0)
		inv4[prefix_len + 1] = u8(0x9f)
		inv4[prefix_len + 2] = u8(0x98)
		inv4[prefix_len + 3] = u8(0x7f)
		for t := 0; t < 3; t++ {
			off := first_invalid_utf8_offset_with_mask(inv4, tier_masks[t], tier_allow[t]) or { -1 }
			assert off == prefix_len
		}
		unsafe { inv4.free() }
	}
}

fn test_simd_bitwise_byte_into_tiers_and_aliasing() {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	mut empty_out := []u8{}
	empty_a := []u8{}
	empty_b := []u8{}
	for t := 0; t < 3; t++ {
		xor_into_with_mask(mut empty_out, empty_a, empty_b, .forbid_overlap, tier_masks[t],
			tier_allow[t]) or { assert false }
		and_into_with_mask(mut empty_out, empty_a, empty_b, .forbid_overlap, tier_masks[t],
			tier_allow[t]) or { assert false }
		or_into_with_mask(mut empty_out, empty_a, empty_b, .forbid_overlap, tier_masks[t],
			tier_allow[t]) or { assert false }
	}

	mut a := []u8{len: 257}
	mut b := []u8{len: 257}
	mut out := []u8{len: 257}
	mut exp := []u8{len: 257}
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
			exp.free()
		}
	}
	for i := 0; i < 257; i++ {
		a[i] = u8((i * 53 + 11) & 0xff)
		b[i] = u8((i * 97 + 23) & 0xff)
	}

	for n := 0; n <= 257; n++ {
		sa := unsafe { a[..n] }
		sb := unsafe { b[..n] }
		mut sout := unsafe { out[..n] }
		mut sexp := unsafe { exp[..n] }
		for t := 0; t < 3; t++ {
			xor_into_with_mask(mut sexp, sa, sb, .forbid_overlap, 0, false) or { assert false }
			xor_into_with_mask(mut sout, sa, sb, .forbid_overlap, tier_masks[t], tier_allow[t]) or {
				assert false
			}
			assert sout == sexp

			and_into_with_mask(mut sexp, sa, sb, .forbid_overlap, 0, false) or { assert false }
			and_into_with_mask(mut sout, sa, sb, .forbid_overlap, tier_masks[t], tier_allow[t]) or {
				assert false
			}
			assert sout == sexp

			or_into_with_mask(mut sexp, sa, sb, .forbid_overlap, 0, false) or { assert false }
			or_into_with_mask(mut sout, sa, sb, .forbid_overlap, tier_masks[t], tier_allow[t]) or {
				assert false
			}
			assert sout == sexp
		}
	}

	// Exact-start in-place aliasing: out == a, out == b, out == a == b.
	alias_lens := [0, 1, 15, 16, 17, 31, 32, 33, 70]!
	mut alias_a_buf := []u8{len: 70}
	mut alias_b_buf := []u8{len: 70}
	mut alias_ref_buf := []u8{len: 70}
	defer {
		unsafe {
			alias_a_buf.free()
			alias_b_buf.free()
			alias_ref_buf.free()
		}
	}
	for n in alias_lens {
		for t := 0; t < 3; t++ {
			mut buf_a := unsafe { alias_a_buf[..n] }
			mut buf_b := unsafe { alias_b_buf[..n] }
			mut ref := unsafe { alias_ref_buf[..n] }
			if n > 0 {
				unsafe {
					vmemcpy(buf_a.data, a.data, n)
					vmemcpy(buf_b.data, b.data, n)
				}
			}

			xor_into_with_mask(mut ref, buf_a, buf_b, .forbid_overlap, 0, false) or { assert false }
			xor_into_with_mask(mut buf_a, buf_a, buf_b, .allow_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert buf_a == ref

			if n > 0 {
				unsafe { vmemcpy(buf_a.data, a.data, n) }
			}
			and_into_with_mask(mut ref, buf_a, buf_b, .forbid_overlap, 0, false) or { assert false }
			and_into_with_mask(mut buf_b, buf_a, buf_b, .allow_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert buf_b == ref

			or_into_with_mask(mut ref, buf_a, buf_a, .forbid_overlap, 0, false) or { assert false }
			or_into_with_mask(mut buf_a, buf_a, buf_a, .allow_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert buf_a == ref
		}
	}
}
