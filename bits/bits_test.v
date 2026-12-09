module bits

import base.errors

fn test_popcount_basics() {
	assert popcount_u64(0) == 0
	assert popcount_u64(max_u64) == 64
	assert popcount_u32(0) == 0
	assert popcount_u32(max_u32) == 32

	empty_u64 := []u64{}
	defer {
		unsafe {
			empty_u64.free()
		}
	}
	assert popcount_u64_slice(empty_u64) == 0

	words := [u64(0), 1, 15, 255]
	defer {
		unsafe {
			words.free()
		}
	}
	assert popcount_u64_slice(words) == 13

	b := [u8(0xff), 0x00, 0x0f, 0x01, 0x80, 0x55, 0xaa, 0x03, 0x07, 0x01]
	defer {
		unsafe {
			b.free()
		}
	}
	assert popcount_bytes(b) == 8 + 0 + 4 + 1 + 1 + 4 + 4 + 2 + 3 + 1
}

fn test_pext_pdep_vectors() {
	assert extract_u64(219, 165) == 9
	assert deposit_u64(58, 165) == 132
	assert extract_u64(max_u64, 0) == 0
	assert deposit_u64(max_u64, 0) == 0
	assert extract_u32(0b11011011, 0b10100101) == 0b1001
	assert deposit_u32(0b111010, 0b10100101) == 132
}

fn test_crc32c_check_vector_and_streaming() {
	vec := [u8(`1`), `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`]
	defer {
		unsafe {
			vec.free()
		}
	}
	assert crc32c(vec) == u32(0xe3069283)

	empty := []u8{}
	defer {
		unsafe {
			empty.free()
		}
	}
	assert crc32c(empty) == u32(0)

	mut st := crc32c_init()
	st = crc32c_update(st, vec[0..5])
	st = crc32c_update(st, vec[5..9])
	assert crc32c_finalize(st) == u32(0xe3069283)
}

fn test_find_first_set() {
	empty := []u64{}
	defer {
		unsafe {
			empty.free()
		}
	}
	assert find_first_set_u64_slice(empty) == none

	zeros := [u64(0), 0, 0]
	defer {
		unsafe {
			zeros.free()
		}
	}
	assert find_first_set_u64_slice(zeros) == none

	words := [u64(0), 8, 1]
	defer {
		unsafe {
			words.free()
		}
	}
	if idx := find_first_set_u64_slice(words) {
		assert idx == 67
	} else {
		assert false
	}
}

fn test_bitwise_into_and_aliasing() ! {
	a := [u64(0x0f0f), 0xff00, 0xaaaa, 0x5555]
	b := [u64(0x00ff), 0x0ff0, 0x5555, 0x0000]
	mut out := []u64{len: 4}
	defer {
		unsafe {
			a.free()
			b.free()
			out.free()
		}
	}

	bitwise_and_into(mut out, a, b, .forbid_overlap)!
	assert out[0] == 0x000f && out[1] == 0x0f00 && out[2] == 0x0000 && out[3] == 0x0000

	bitwise_or_into(mut out, a, b, .forbid_overlap)!
	assert out[0] == 0x0fff && out[1] == 0xfff0 && out[2] == 0xffff && out[3] == 0x5555

	bitwise_not_into(mut out, a, .forbid_overlap)!
	assert out[0] == ~u64(0x0f0f)

	// In-place identical start allowed under .allow_overlap
	mut inplace := [u64(10), 20, 30, 40]
	defer {
		unsafe {
			inplace.free()
		}
	}
	bitwise_xor_into(mut inplace, inplace, a, .allow_overlap)!
	assert inplace[0] == (10 ^ 0x0f0f)

	// Forbid overlap rejects in-place atomically
	mut buf := [u64(10), 20, 30, 40]
	defer {
		unsafe {
			buf.free()
		}
	}
	if _ := bitwise_xor_into(mut buf, buf, a, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
	assert buf[0] == 10 && buf[1] == 20 && buf[2] == 30 && buf[3] == 40

	// Staggered overlap rejected under .allow_overlap atomically
	mut stag := unsafe { buf[0..3] }
	if _ := bitwise_xor_into(mut stag, buf[1..4], a[0..3], .allow_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert buf[0] == 10 && buf[1] == 20 && buf[2] == 30 && buf[3] == 40

	// Unset policy and length mismatch
	if _ := bitwise_xor_into(mut out, a, b, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	mut short_out := [u64(99), 88]
	defer {
		unsafe {
			short_out.free()
		}
	}
	if _ := bitwise_xor_into(mut short_out, a, b, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	assert short_out[0] == 99 && short_out[1] == 88
}
