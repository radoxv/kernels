module bits

import kernels.cpu

fn test_simd_popcount_bytes_tiers_and_boundaries() {
	host_mask := cpu.host_dispatch_mask()
	popcnt_mask := cpu.feature_bit(.popcnt) & host_mask
	masks := [u64(0), popcnt_mask, host_mask]!

	empty := []u8{}
	for m in masks {
		assert popcount_bytes_with_mask(empty, m) == 0
	}

	// Lengths 0..257 with deterministic pattern.
	mut buf := []u8{len: 257}
	defer {
		unsafe { buf.free() }
	}
	for i := 0; i < buf.len; i++ {
		buf[i] = u8((i * 73 + 19) & 0xff)
	}
	for n := 0; n <= 257; n++ {
		sub := unsafe { buf[..n] }
		oracle := popcount_bytes_with_mask(sub, 0)
		for m in masks {
			assert popcount_bytes_with_mask(sub, m) == oracle
		}
	}

	// Exact accumulator chunk boundaries for AVX2 31-vector (992B) chunks.
	chunk_lens := [30 * 32, 31 * 32, 32 * 32, 62 * 32, 63 * 32, 64 * 32, 64 * 32 + 17]!
	for n in chunk_lens {
		mut ones := []u8{len: n, init: u8(0xff)}
		expected := u64(n) * 8
		for m in masks {
			assert popcount_bytes_with_mask(ones, m) == expected
		}
		unsafe { ones.free() }
	}

	// Unaligned sub-slice offsets 0..31 on exact-cap allocation (ASan red-zone check).
	for off := 0; off < 32; off++ {
		mut exact := []u8{len: off + 67}
		for i := 0; i < exact.len; i++ {
			exact[i] = u8((i * 37 + 5) & 0xff)
		}
		sub := unsafe { exact[off..off + 67] }
		oracle := popcount_bytes_with_mask(sub, 0)
		for m in masks {
			assert popcount_bytes_with_mask(sub, m) == oracle
		}
		unsafe { exact.free() }
	}
}

fn test_simd_popcount_u64_slice_tiers_and_boundaries() {
	host_mask := cpu.host_dispatch_mask()
	popcnt_mask := cpu.feature_bit(.popcnt) & host_mask
	masks := [u64(0), popcnt_mask, host_mask]!

	empty := []u64{}
	for m in masks {
		assert popcount_u64_slice_with_mask(empty, m) == 0
	}

	mut words := []u64{len: 260}
	defer {
		unsafe { words.free() }
	}
	for i := 0; i < words.len; i++ {
		words[i] = u64(i) * u64(0x9e3779b97f4a7c15) ^ u64(0xa5a5a5a55a5a5a5a)
	}
	for n := 0; n <= 257; n++ {
		sub := unsafe { words[..n] }
		oracle := popcount_u64_slice_with_mask(sub, 0)
		for m in masks {
			assert popcount_u64_slice_with_mask(sub, m) == oracle
		}
	}

	// All-ones u64 chunks across 120..260 words (crosses 31*32 bytes = 124 u64 words).
	mut all_ones := []u64{len: 260, init: max_u64}
	defer {
		unsafe { all_ones.free() }
	}
	for n := 120; n <= 260; n++ {
		sub := unsafe { all_ones[..n] }
		expected := u64(n) * 64
		for m in masks {
			assert popcount_u64_slice_with_mask(sub, m) == expected
		}
	}
}

fn test_simd_crc32c_tiers_and_streaming() {
	host_mask := cpu.host_dispatch_mask()
	sse42_mask := cpu.feature_bit(.sse42) & host_mask
	masks := [u64(0), sse42_mask, host_mask]!

	empty := []u8{}
	for m in masks {
		assert crc32c_update_with_mask(crc32c_init(), empty, m) == crc32c_init()
	}

	// RFC 3720 test vector.
	check_vec := [u8(`1`), `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`]
	defer {
		unsafe { check_vec.free() }
	}
	for m in masks {
		assert crc32c_finalize(crc32c_update_with_mask(crc32c_init(), check_vec, m)) == u32(0xe3069283)
	}

	// Streaming splits across offsets 0..70 and lengths 0..257.
	mut data := []u8{len: 257}
	defer {
		unsafe { data.free() }
	}
	for i := 0; i < data.len; i++ {
		data[i] = u8((i * 131 + 7) & 0xff)
	}
	for n := 0; n <= 257; n++ {
		sub := unsafe { data[..n] }
		oracle := crc32c_finalize(crc32c_update_with_mask(crc32c_init(), sub, 0))
		for m in masks {
			assert crc32c_finalize(crc32c_update_with_mask(crc32c_init(), sub, m)) == oracle
		}
	}

	full_sub := unsafe { data[..70] }
	single_shot := crc32c_finalize(crc32c_update_with_mask(crc32c_init(), full_sub, 0))
	for split := 0; split <= 70; split++ {
		for m in masks {
			c1 := crc32c_update_with_mask(crc32c_init(), unsafe { full_sub[..split] }, m)
			c2 := crc32c_update_with_mask(c1, unsafe { full_sub[split..] }, m)
			assert crc32c_finalize(c2) == single_shot
		}
	}

	// Unaligned sub-slice offsets 0..31.
	for off := 0; off < 32; off++ {
		mut exact := []u8{len: off + 41}
		for i := 0; i < exact.len; i++ {
			exact[i] = u8((i * 29 + 3) & 0xff)
		}
		sub := unsafe { exact[off..off + 41] }
		oracle := crc32c_update_with_mask(crc32c_init(), sub, 0)
		for m in masks {
			assert crc32c_update_with_mask(crc32c_init(), sub, m) == oracle
		}
		unsafe { exact.free() }
	}
}

fn test_simd_bitwise_into_tiers_and_aliasing() {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	// Nil-backed empty slices.
	mut empty_out := []u64{}
	empty_a := []u64{}
	empty_b := []u64{}
	for t := 0; t < 3; t++ {
		bitwise_and_into_with_mask(mut empty_out, empty_a, empty_b, .forbid_overlap,
			tier_masks[t], tier_allow[t]) or { assert false }
		bitwise_or_into_with_mask(mut empty_out, empty_a, empty_b, .forbid_overlap,
			tier_masks[t], tier_allow[t]) or { assert false }
		bitwise_xor_into_with_mask(mut empty_out, empty_a, empty_b, .forbid_overlap,
			tier_masks[t], tier_allow[t]) or { assert false }
		bitwise_not_into_with_mask(mut empty_out, empty_a, .forbid_overlap, tier_masks[t],
			tier_allow[t]) or { assert false }
	}

	mut a := []u64{len: 257}
	mut b := []u64{len: 257}
	mut out := []u64{len: 257}
	mut exp := []u64{len: 257}
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
			exp.free()
		}
	}
	for i := 0; i < 257; i++ {
		a[i] = u64(i) * u64(0x123456789abcdef1)
		b[i] = u64(i) * u64(0xfedcba9876543211) ^ u64(0x5555555555555555)
	}

	for n := 0; n <= 257; n++ {
		sa := unsafe { a[..n] }
		sb := unsafe { b[..n] }
		mut sout := unsafe { out[..n] }
		mut sexp := unsafe { exp[..n] }

		for t := 0; t < 3; t++ {
			bitwise_and_into_with_mask(mut sexp, sa, sb, .forbid_overlap, 0, false) or {
				assert false
			}
			bitwise_and_into_with_mask(mut sout, sa, sb, .forbid_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert sout == sexp

			bitwise_or_into_with_mask(mut sexp, sa, sb, .forbid_overlap, 0, false) or {
				assert false
			}
			bitwise_or_into_with_mask(mut sout, sa, sb, .forbid_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert sout == sexp

			bitwise_xor_into_with_mask(mut sexp, sa, sb, .forbid_overlap, 0, false) or {
				assert false
			}
			bitwise_xor_into_with_mask(mut sout, sa, sb, .forbid_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert sout == sexp

			bitwise_not_into_with_mask(mut sexp, sa, .forbid_overlap, 0, false) or {
				assert false
			}
			bitwise_not_into_with_mask(mut sout, sa, .forbid_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert sout == sexp
		}
	}

	// Exact-start in-place aliasing: out == a, out == b, out == a == b.
	alias_lens := [0, 1, 3, 4, 5, 15, 16, 17, 33]!
	mut alias_a_buf := []u64{len: 33}
	mut alias_b_buf := []u64{len: 33}
	mut alias_ref_buf := []u64{len: 33}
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
					vmemcpy(buf_a.data, a.data, n * 8)
					vmemcpy(buf_b.data, b.data, n * 8)
				}
			}

			// out == a
			bitwise_xor_into_with_mask(mut ref, buf_a, buf_b, .forbid_overlap, 0, false) or {
				assert false
			}
			bitwise_xor_into_with_mask(mut buf_a, buf_a, buf_b, .allow_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert buf_a == ref

			// out == b
			if n > 0 {
				unsafe { vmemcpy(buf_a.data, a.data, n * 8) }
			}
			bitwise_and_into_with_mask(mut ref, buf_a, buf_b, .forbid_overlap, 0, false) or {
				assert false
			}
			bitwise_and_into_with_mask(mut buf_b, buf_a, buf_b, .allow_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert buf_b == ref

			// out == a == b
			bitwise_or_into_with_mask(mut ref, buf_a, buf_a, .forbid_overlap, 0, false) or {
				assert false
			}
			bitwise_or_into_with_mask(mut buf_a, buf_a, buf_a, .allow_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert buf_a == ref

			// not out == a
			bitwise_not_into_with_mask(mut ref, buf_a, .forbid_overlap, 0, false) or {
				assert false
			}
			bitwise_not_into_with_mask(mut buf_a, buf_a, .allow_overlap, tier_masks[t],
				tier_allow[t]) or { assert false }
			assert buf_a == ref
		}
	}
}
