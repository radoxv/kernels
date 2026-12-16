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
	sse42_mask := host_mask & cpu.feature_bit(.sse42)
	// Exercise all 4 tiers: scalar, SSE2, SSE4.2 Keiser-Lemire, AVX2 Keiser-Lemire.
	tier_masks := [u64(0), u64(0), sse42_mask, host_mask]!
	tier_allow := [false, simd_ok, simd_ok, simd_ok]!

	// Valid and invalid 2/3/4-byte UTF-8 sequences after ASCII prefixes of len 0..70
	// (straddling 16B SSE4.2 and 32B AVX2 block boundaries and every lane offset).
	for prefix_len := 0; prefix_len <= 70; prefix_len++ {
		// Valid 4-byte sequence (U+1F600: f0 9f 98 80) + trailing ASCII.
		mut valid := []u8{len: prefix_len + 40, init: u8(`a`)}
		valid[prefix_len] = u8(0xf0)
		valid[prefix_len + 1] = u8(0x9f)
		valid[prefix_len + 2] = u8(0x98)
		valid[prefix_len + 3] = u8(0x80)
		for t := 0; t < 4; t++ {
			assert first_invalid_utf8_offset_with_mask(valid, tier_masks[t], tier_allow[t]) == none
		}
		unsafe { valid.free() }

		// Invalid 2-byte overlong (c1 80).
		mut inv2 := []u8{len: prefix_len + 36, init: u8(`a`)}
		inv2[prefix_len] = u8(0xc1)
		inv2[prefix_len + 1] = u8(0x80)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(inv2, tier_masks[t], tier_allow[t]) or { -1 }
			assert off == prefix_len
		}
		unsafe { inv2.free() }

		// Invalid 3-byte overlong (e0 9f bf).
		mut inv3_ol := []u8{len: prefix_len + 36, init: u8(`a`)}
		inv3_ol[prefix_len] = u8(0xe0)
		inv3_ol[prefix_len + 1] = u8(0x9f)
		inv3_ol[prefix_len + 2] = u8(0xbf)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(inv3_ol, tier_masks[t], tier_allow[t]) or {
				-1
			}
			assert off == prefix_len
		}
		unsafe { inv3_ol.free() }

		// Invalid 3-byte surrogate (ed a0 80).
		mut inv3 := []u8{len: prefix_len + 36, init: u8(`a`)}
		inv3[prefix_len] = u8(0xed)
		inv3[prefix_len + 1] = u8(0xa0)
		inv3[prefix_len + 2] = u8(0x80)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(inv3, tier_masks[t], tier_allow[t]) or { -1 }
			assert off == prefix_len
		}
		unsafe { inv3.free() }

		// Invalid 4-byte bad continuation at byte +3 (f0 9f 98 7f).
		mut inv4 := []u8{len: prefix_len + 36, init: u8(`a`)}
		inv4[prefix_len] = u8(0xf0)
		inv4[prefix_len + 1] = u8(0x9f)
		inv4[prefix_len + 2] = u8(0x98)
		inv4[prefix_len + 3] = u8(0x7f)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(inv4, tier_masks[t], tier_allow[t]) or { -1 }
			assert off == prefix_len
		}
		unsafe { inv4.free() }

		// Invalid > U+10FFFF (f4 90 80 80) and f5 80 80 80.
		mut inv_hi := []u8{len: prefix_len + 36, init: u8(`a`)}
		inv_hi[prefix_len] = u8(0xf4)
		inv_hi[prefix_len + 1] = u8(0x90)
		inv_hi[prefix_len + 2] = u8(0x80)
		inv_hi[prefix_len + 3] = u8(0x80)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(inv_hi, tier_masks[t], tier_allow[t]) or {
				-1
			}
			assert off == prefix_len
		}
		inv_hi[prefix_len] = u8(0xf5)
		inv_hi[prefix_len + 1] = u8(0x80)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(inv_hi, tier_masks[t], tier_allow[t]) or {
				-1
			}
			assert off == prefix_len
		}
		unsafe { inv_hi.free() }

		// Truncated 2/3/4-byte sequence right at end of buffer (exact multiples of 16 and 32 included).
		mut trunc := []u8{len: prefix_len + 1, init: u8(`a`)}
		trunc[prefix_len] = u8(0xc2)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(trunc, tier_masks[t], tier_allow[t]) or {
				-1
			}
			assert off == prefix_len
		}
		unsafe { trunc.free() }

		mut trunc3 := []u8{len: prefix_len + 2, init: u8(`a`)}
		trunc3[prefix_len] = u8(0xe2)
		trunc3[prefix_len + 1] = u8(0x82)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(trunc3, tier_masks[t], tier_allow[t]) or {
				-1
			}
			assert off == prefix_len
		}
		unsafe { trunc3.free() }

		mut trunc4 := []u8{len: prefix_len + 3, init: u8(`a`)}
		trunc4[prefix_len] = u8(0xf0)
		trunc4[prefix_len + 1] = u8(0x9f)
		trunc4[prefix_len + 2] = u8(0x98)
		for t := 0; t < 4; t++ {
			off := first_invalid_utf8_offset_with_mask(trunc4, tier_masks[t], tier_allow[t]) or {
				-1
			}
			assert off == prefix_len
		}
		unsafe { trunc4.free() }
	}

	// Dense pure-multibyte streams (Latin 2B, CJK 3B, Emoji 4B) across multiple 32B blocks,
	// with valid end and single-byte corruption at every position.
	mut multi := []u8{len: 132}
	defer {
		unsafe { multi.free() }
	}
	for i := 0; i < 44; i++ {
		multi[i * 3] = u8(0xe2)
		multi[i * 3 + 1] = u8(0x82)
		multi[i * 3 + 2] = u8(0xac)
	}
	for t := 0; t < 4; t++ {
		assert first_invalid_utf8_offset_with_mask(multi, tier_masks[t], tier_allow[t]) == none
	}
	for pos := 0; pos < 132; pos++ {
		saved := multi[pos]
		multi[pos] = u8(0xff)
		oracle := first_invalid_utf8_offset_with_mask(multi, 0, false)
		for t := 0; t < 4; t++ {
			assert first_invalid_utf8_offset_with_mask(multi, tier_masks[t], tier_allow[t]) == oracle
		}
		multi[pos] = saved
	}

	// Exhaustive 256x256 (b0, b1) pair check truly crossing SIMD vector boundaries:
	// leading valid 2-byte codepoint (0xc2 0xa2) prevents leading ASCII skip so AVX2 (32B)
	// and SSE4.2 (16B) Keiser-Lemire start at offset 0 and cross block boundaries at 15..16,
	// 31..32, and 63..64.
	mut pair_buf := []u8{len: 96, init: u8(`a`)}
	defer {
		unsafe { pair_buf.free() }
	}
	pair_buf[0] = u8(0xc2)
	pair_buf[1] = u8(0xa2)
	for b0 := 0; b0 < 256; b0++ {
		pair_buf[31] = u8(b0)
		for b1 := 0; b1 < 256; b1++ {
			pair_buf[32] = u8(b1)
			oracle := first_invalid_utf8_offset_with_mask(pair_buf, 0, false)
			for t := 0; t < 4; t++ {
				assert first_invalid_utf8_offset_with_mask(pair_buf, tier_masks[t], tier_allow[t]) == oracle
			}
		}
	}
	pair_buf[31] = u8(`a`)
	pair_buf[32] = u8(`a`)
	// Also verify 15..16 (SSE4.2 lane boundary) and 63..64 (second AVX2 boundary) crossings.
	cross_offsets := [15, 63]!
	sample_bytes := [u8(0x00), 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xc1, 0xc2, 0xe0,
		0xed, 0xf0, 0xf4, 0xf5, 0xff]!
	for cross in cross_offsets {
		for b0 in sample_bytes {
			pair_buf[cross] = b0
			for b1 in sample_bytes {
				pair_buf[cross + 1] = b1
				oracle := first_invalid_utf8_offset_with_mask(pair_buf, 0, false)
				for t := 0; t < 4; t++ {
					assert first_invalid_utf8_offset_with_mask(pair_buf, tier_masks[t],
						tier_allow[t]) == oracle
				}
			}
		}
		pair_buf[cross] = u8(`a`)
		pair_buf[cross + 1] = u8(`a`)
	}
}

fn test_simd_find_subslice_tiers_and_zero_overread() {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	// Exact-cap buffers across offsets 0..31 to catch any SIMD overread under ASan.
	ndl_short := [u8(`K`), `E`, `R`, `N`, `E`, `L`]
	ndl_same := [u8(`a`), `b`, `a`, `b`, `a`]
	defer {
		unsafe {
			ndl_short.free()
			ndl_same.free()
		}
	}
	for off := 0; off < 32; off++ {
		mut exact := []u8{len: off + 80, init: u8(`x`)}
		for k := 0; k < ndl_short.len; k++ {
			exact[off + 74 + k] = ndl_short[k]
		}
		sub := unsafe { exact[off..off + 80] }
		for t := 0; t < 3; t++ {
			assert find_subslice_with_mask(sub, ndl_short, tier_masks[t], tier_allow[t]) == ?int(74)
			assert find_subslice_with_mask(sub, ndl_same, tier_masks[t], tier_allow[t]) == none
		}
		unsafe { exact.free() }
	}

	// Verify tier parity on needle lengths 0..40 placed at every position of a 100B haystack.
	mut hay := []u8{len: 100}
	mut ndl := []u8{len: 40}
	defer {
		unsafe {
			hay.free()
			ndl.free()
		}
	}
	for i := 0; i < 100; i++ {
		hay[i] = u8((i * 19 + 3) & 0x0f)
	}
	for m in [0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 40] {
		for start in [0, 1, 15, 16, 31, 32, 60] {
			if start + m > hay.len {
				continue
			}
			for k := 0; k < m; k++ {
				ndl[k] = hay[start + k]
			}
			sn := unsafe { ndl[0..m] }
			oracle := find_subslice_with_mask(hay, sn, 0, false)
			for t := 0; t < 3; t++ {
				assert find_subslice_with_mask(hay, sn, tier_masks[t], tier_allow[t]) == oracle
			}
		}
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

fn test_simd_is_ascii_null_ptr_fail_closed() {
	if !cpu.simd_compiled() {
		return
	}
	host_mask := cpu.host_dispatch_mask()
	avx2_mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
	// Empty (len == 0) with nil pointer is trivially ASCII; non-zero len with nil pointer must fail closed (0).
	assert C.kernels_bytes_simd_is_ascii_sse2(unsafe { nil }, 0) == 1
	assert C.kernels_bytes_simd_is_ascii_sse2(unsafe { nil }, 5) == 0
	assert C.kernels_bytes_simd_is_ascii_sse2(unsafe { nil }, 32) == 0
	if (host_mask & avx2_mask) == avx2_mask {
		assert C.kernels_bytes_simd_is_ascii_avx2(unsafe { nil }, 0) == 1
		assert C.kernels_bytes_simd_is_ascii_avx2(unsafe { nil }, 5) == 0
		assert C.kernels_bytes_simd_is_ascii_avx2(unsafe { nil }, 64) == 0
	}
}
