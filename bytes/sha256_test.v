module bytes

fn hex_nibble(ch u8) u8 {
	if ch >= `0` && ch <= `9` {
		return ch - `0`
	}
	return ch - `a` + 10
}

fn parse_hex32(hex string) [32]u8 {
	assert hex.len == 64
	mut out := [32]u8{}
	for i := 0; i < 32; i++ {
		out[i] = (hex_nibble(hex[i * 2]) << 4) | hex_nibble(hex[i * 2 + 1])
	}
	return out
}

fn sha256_digest_eq(a [32]u8, b [32]u8) bool {
	for i := 0; i < 32; i++ {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

fn test_sha256_nist_fips_180_4_vectors() {
	empty := []u8{}
	assert sha256_digest_eq(sha256(empty), parse_hex32('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'))

	abc := [u8(`a`), `b`, `c`]
	defer {
		unsafe { abc.free() }
	}
	assert sha256_digest_eq(sha256(abc), parse_hex32('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'))

	// Exact 448-bit (56-byte) two-block padding boundary vector from NIST FIPS 180-4.
	nist448_str := 'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'
	nist448 := nist448_str.bytes()
	defer {
		unsafe { nist448.free() }
	}
	assert nist448.len == 56
	assert sha256_digest_eq(sha256(nist448), parse_hex32('248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1'))

	// 896-bit (112-byte) multi-block NIST vector.
	nist896_str := 'abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu'
	nist896 := nist896_str.bytes()
	defer {
		unsafe { nist896.free() }
	}
	assert nist896.len == 112
	assert sha256_digest_eq(sha256(nist896), parse_hex32('cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1'))

	// 1,000,000 repetitions of 'a' (streamed in 1000-byte chunks to avoid huge test allocs).
	mut chunk := []u8{len: 1000, init: u8(`a`)}
	defer {
		unsafe { chunk.free() }
	}
	mut h := new_sha256()
	for _ in 0 .. 1000 {
		h.update(chunk)
	}
	assert sha256_digest_eq(h.finalize(), parse_hex32('cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0'))
}

fn test_sha256_block_boundaries_and_streaming_splits() {
	mut data := []u8{len: 128}
	defer {
		unsafe { data.free() }
	}
	for i := 0; i < 128; i++ {
		data[i] = u8((i * 37 + 11) & 0xff)
	}

	// Independent reference digests around 448-bit (56B) and 512-bit (64B) block edges.
	assert sha256_digest_eq(sha256(unsafe { data[0..55] }), parse_hex32('2900465fcb533e05a158fd2b3be0e5e3b03740d83060aa3580e0d98a96bf2384'))
	assert sha256_digest_eq(sha256(unsafe { data[0..56] }), parse_hex32('31454ff48ef36af2f08fd511bdc37d9d5855ac23e992e5ff5445cb6b7674a674'))
	assert sha256_digest_eq(sha256(unsafe { data[0..57] }), parse_hex32('bcc0a5d3791b985b7550e04ca660a6c63a589ba1edd2283c8e110e5b515df124'))
	assert sha256_digest_eq(sha256(unsafe { data[0..63] }), parse_hex32('5f6401b96532c36de4e65beec0409b69b1d181864c8009b7a04f43e5d56350d1'))
	assert sha256_digest_eq(sha256(unsafe { data[0..64] }), parse_hex32('94eb5de4943613fd048dc93393ab06877405faa39c11f53e9386083339833e7e'))
	assert sha256_digest_eq(sha256(unsafe { data[0..65] }), parse_hex32('fc518669b6eb4b4dd91827ecacef86689c725bd5bab888fd3b26dbb196eec954'))
	expected128 := parse_hex32('0aedd4856f8eba0963627336ad5144a9a7dbe12498e6066f0165fc97d8ddee4c')
	assert sha256_digest_eq(sha256(data), expected128)

	// Streaming split invariance across every 2-part split 0..128.
	for split := 0; split <= 128; split++ {
		mut h := new_sha256()
		h.update(unsafe { data[0..split] })
		// Snapshot finalize() mid-stream must not corrupt subsequent updates.
		mid := h.finalize()
		assert sha256_digest_eq(mid, sha256(unsafe { data[0..split] }))
		h.update(unsafe { data[split..128] })
		full := h.finalize()
		assert sha256_digest_eq(full, expected128)
		// Repeated finalize() is idempotent.
		assert sha256_digest_eq(h.finalize(), expected128)
	}

	// Byte-by-byte streaming + reset reuse + zero-value Sha256Hasher{} safety.
	mut byte_hasher := Sha256Hasher{}
	assert sha256_digest_eq(byte_hasher.finalize(), parse_hex32('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'))
	for i := 0; i < 128; i++ {
		byte_hasher.update(unsafe { data[i..i + 1] })
	}
	assert sha256_digest_eq(byte_hasher.finalize(), expected128)
	byte_hasher.reset()
	byte_hasher.update(unsafe { data[0..56] })
	assert sha256_digest_eq(byte_hasher.finalize(), parse_hex32('31454ff48ef36af2f08fd511bdc37d9d5855ac23e992e5ff5445cb6b7674a674'))
}

// LSan probe specifically targeting [32]u8 value returns and Sha256Hasher stack usage
// under V 0.5.3 -gc none (vlang/v#33697).
fn sha256_probe_helper(src []u8) [32]u8 {
	mut h := new_sha256()
	h.update(src)
	return h.finalize()
}

fn test_sha256_gc_none_lsan_fixed_array_probe() {
	mut buf := []u8{len: 73}
	defer {
		unsafe { buf.free() }
	}
	for i := 0; i < 73; i++ {
		buf[i] = u8(i)
	}
	mut acc := u8(0)
	for _ in 0 .. 200 {
		d1 := sha256(buf)
		d2 := sha256_probe_helper(buf)
		assert sha256_digest_eq(d1, d2)
		acc ^= d1[0] ^ d2[31]
	}
	_ = acc
}
