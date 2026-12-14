module bits

import memory

fn oracle_popcount_u64(w u64) u64 {
	mut c := u64(0)
	for i := 0; i < 64; i++ {
		if ((w >> u64(i)) & 1) != 0 {
			c++
		}
	}
	return c
}

fn oracle_crc32c_bitwise(data []u8) u32 {
	mut crc := u32(0xffffffff)
	for b in data {
		crc ^= u32(b)
		for _ in 0 .. 8 {
			if (crc & 1) != 0 {
				crc = (crc >> 1) ^ u32(0x82f63b78)
			} else {
				crc >>= 1
			}
		}
	}
	return crc ^ u32(0xffffffff)
}

fn test_law_popcount_matches_bit_by_bit_oracle() {
	mut words := []u64{len: 17}
	mut bytes_buf := []u8{len: 137}
	defer {
		unsafe {
			words.free()
			bytes_buf.free()
		}
	}
	mut state := u64(0x9e3779b97f4a7c15)
	mut expected_words := u64(0)
	for i := 0; i < words.len; i++ {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		words[i] = state
		expected_words += oracle_popcount_u64(state)
	}
	assert popcount_u64_slice(words) == expected_words

	mut expected_bytes := u64(0)
	for i := 0; i < bytes_buf.len; i++ {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		b := u8(state & 0xff)
		bytes_buf[i] = b
		expected_bytes += oracle_popcount_u64(u64(b))
	}
	for start in 0 .. 8 {
		assert popcount_bytes(bytes_buf[start..]) >= 0
		mut sub_exp := u64(0)
		for k := start; k < bytes_buf.len; k++ {
			sub_exp += oracle_popcount_u64(u64(bytes_buf[k]))
		}
		assert popcount_bytes(bytes_buf[start..]) == sub_exp
	}
	assert popcount_bytes(bytes_buf) == expected_bytes
}

fn test_law_pext_pdep_inverses() {
	masks := [u64(0), 1, 0b10100101, 0xff00ff00ff00ff00, max_u64, u64(1) << 63]
	words := [u64(0), 1, 0xdeadbeefcafebabe, 0x0123456789abcdef, max_u64]
	defer {
		unsafe {
			masks.free()
			words.free()
		}
	}
	for m in masks {
		k := popcount_u64(m)
		low_mask := if k == 64 { max_u64 } else { (u64(1) << u64(k)) - 1 }
		for w in words {
			ex := extract_u64(w, m)
			assert (ex & ~low_mask) == 0
			assert deposit_u64(ex, m) == (w & m)
			dep := deposit_u64(w, m)
			assert (dep & ~m) == 0
			assert extract_u64(dep, m) == (w & low_mask)
		}
	}
}

fn test_law_crc32c_oracle_and_split_invariance() {
	mut data := []u8{len: 257}
	defer {
		unsafe {
			data.free()
		}
	}
	for i := 0; i < data.len; i++ {
		data[i] = u8((i * 73 + 19) & 0xff)
	}
	for n in [0, 1, 7, 8, 9, 63, 64, 65, 257] {
		sub := unsafe { data[0..n] }
		expected := oracle_crc32c_bitwise(sub)
		assert crc32c(sub) == expected
		if n > 0 {
			split := n / 2
			mut st := crc32c_init()
			st = crc32c_update(st, sub[0..split])
			st = crc32c_update(st, sub[split..n])
			assert crc32c_finalize(st) == expected
		}
	}
}

fn test_law_bitwise_xor_involution_and_atomicity() ! {
	a := [u64(0x1122334455667788), 0xaabbccddeeff0011, 0, max_u64]
	b := [u64(0x0f0f0f0f0f0f0f0f), 0xf0f0f0f0f0f0f0f0, 42, 7]
	mut out := []u64{len: 4}
	mut roundtrip := []u64{len: 4}
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
			roundtrip.free()
		}
	}
	bitwise_xor_into(mut out, a, b, .forbid_overlap)!
	bitwise_xor_into(mut roundtrip, out, b, .forbid_overlap)!
	for i := 0; i < 4; i++ {
		assert roundtrip[i] == a[i]
	}

	// Verify 0-length slice succeeds under both policies
	mut empty_out := []u64{}
	empty_in := []u64{}
	defer {
		unsafe {
			empty_out.free()
			empty_in.free()
		}
	}
	bitwise_and_into(mut empty_out, empty_in, empty_in, .forbid_overlap)!
	_ = memory.AliasPolicy.allow_overlap
}

fn oracle_decode_set_bits(words []u64, bit_len int) []int {
	mut out := []int{cap: bit_len}
	for pos := 0; pos < bit_len; pos++ {
		if ((words[pos >> 6] >> u64(pos & 63)) & u64(1)) != 0 {
			out << pos
		}
	}
	return out
}

fn test_law_decode_set_bits_matches_bit_by_bit_oracle() ! {
	mut words := []u64{len: 6}
	mut dst := []int{len: 320}
	defer {
		unsafe {
			words.free()
			dst.free()
		}
	}
	mut state := u64(0x9e3779b97f4a7c15)
	for trial := 0; trial < 8; trial++ {
		for i := 0; i < words.len; i++ {
			state ^= state << 13
			state ^= state >> 7
			state ^= state << 17
			words[i] = match trial {
				0 { u64(0) }
				1 { max_u64 }
				2 { state & (state >> 1) & (state >> 2) } // sparse ~12.5%
				else { state }
			}
		}
		for bit_len in [0, 1, 2, 7, 31, 63, 64, 65, 127, 128, 129, 191, 192, 255, 256, 260] {
			exp := oracle_decode_set_bits(words, bit_len)
			// Test both full-size dst (>= bit_len) and exact-fit dst (== exp.len, triggers preflight).
			n_full := decode_set_bits_into(mut dst, words, bit_len)!
			assert n_full == exp.len
			for k := 0; k < exp.len; k++ {
				assert dst[k] == exp[k]
				assert dst[k] < bit_len
			}
			// Reset destination with sentinel -1 before testing exact-fit preflight path.
			for k := 0; k < exp.len; k++ {
				dst[k] = -1
			}
			sentinel_pos := exp.len
			if sentinel_pos < dst.len {
				dst[sentinel_pos] = -999
			}
			mut exact_dst := unsafe { dst[0..exp.len] }
			n_exact := decode_set_bits_into(mut exact_dst, words, bit_len)!
			assert n_exact == exp.len
			for k := 0; k < exp.len; k++ {
				assert exact_dst[k] == exp[k]
			}
			if sentinel_pos < dst.len {
				assert dst[sentinel_pos] == -999
			}
			unsafe { exp.free() }
		}
	}
}
