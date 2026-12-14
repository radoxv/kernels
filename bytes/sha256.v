// Pure-V FIPS 180-4 SHA-256 implementation with 0 heap allocations (-gc none safe).
module bytes

const sha256_iv = [
	u32(0x6a09e667),
	u32(0xbb67ae85),
	u32(0x3c6ef372),
	u32(0xa54ff53a),
	u32(0x510e527f),
	u32(0x9b05688c),
	u32(0x1f83d9ab),
	u32(0x5be0cd19),
]!

const sha256_k = [
	u32(0x428a2f98),
	u32(0x71374491),
	u32(0xb5c0fbcf),
	u32(0xe9b5dba5),
	u32(0x3956c25b),
	u32(0x59f111f1),
	u32(0x923f82a4),
	u32(0xab1c5ed5),
	u32(0xd807aa98),
	u32(0x12835b01),
	u32(0x243185be),
	u32(0x550c7dc3),
	u32(0x72be5d74),
	u32(0x80deb1fe),
	u32(0x9bdc06a7),
	u32(0xc19bf174),
	u32(0xe49b69c1),
	u32(0xefbe4786),
	u32(0x0fc19dc6),
	u32(0x240ca1cc),
	u32(0x2de92c6f),
	u32(0x4a7484aa),
	u32(0x5cb0a9dc),
	u32(0x76f988da),
	u32(0x983e5152),
	u32(0xa831c66d),
	u32(0xb00327c8),
	u32(0xbf597fc7),
	u32(0xc6e00bf3),
	u32(0xd5a79147),
	u32(0x06ca6351),
	u32(0x14292967),
	u32(0x27b70a85),
	u32(0x2e1b2138),
	u32(0x4d2c6dfc),
	u32(0x53380d13),
	u32(0x650a7354),
	u32(0x766a0abb),
	u32(0x81c2c92e),
	u32(0x92722c85),
	u32(0xa2bfe8a1),
	u32(0xa81a664b),
	u32(0xc24b8b70),
	u32(0xc76c51a3),
	u32(0xd192e819),
	u32(0xd6990624),
	u32(0xf40e3585),
	u32(0x106aa070),
	u32(0x19a4c116),
	u32(0x1e376c08),
	u32(0x2748774c),
	u32(0x34b0bcb5),
	u32(0x391c0cb3),
	u32(0x4ed8aa4a),
	u32(0x5b9cca4f),
	u32(0x682e6ff3),
	u32(0x748f82ee),
	u32(0x78a5636f),
	u32(0x84c87814),
	u32(0x8cc70208),
	u32(0x90befffa),
	u32(0xa4506ceb),
	u32(0xbef9a3f7),
	u32(0xc67178f2),
]!

// Sha256Hasher is a zero-allocation infallible streaming FIPS 180-4 SHA-256 hasher.
// Construct with new_sha256(); as a deliberate infallible-hasher convenience, a zero-value
// Sha256Hasher{} is also a valid empty hasher (lazily initialized to the FIPS 180-4 IV).
// Calling finalize() snapshots state without mutating the hasher, allowing incremental
// checkpoint digests and repeated finalize() calls. Message bit length follows the
// FIPS 180-4 64-bit counter (exact for streams up to 2^61 - 1 bytes).
pub struct Sha256Hasher {
mut:
	state       [8]u32
	block       [64]u8
	block_len   int
	total_len   u64
	initialized bool
}

@[inline]
fn sha256_rotr32(x u32, n u32) u32 {
	return (x >> n) | (x << (u32(32) - n))
}

@[inline]
fn load_u32_be(ptr &u8) u32 {
	unsafe {
		return (u32(ptr[0]) << 24) | (u32(ptr[1]) << 16) | (u32(ptr[2]) << 8) | u32(ptr[3])
	}
}

@[inline]
fn store_u32_be(mut dst [32]u8, offset int, v u32) {
	dst[offset] = u8(v >> 24)
	dst[offset + 1] = u8(v >> 16)
	dst[offset + 2] = u8(v >> 8)
	dst[offset + 3] = u8(v)
}

fn sha256_compress(mut state [8]u32, block_ptr &u8) {
	mut w := [64]u32{}
	for i := 0; i < 16; i++ {
		w[i] = load_u32_be(unsafe { block_ptr + i * 4 })
	}
	for i := 16; i < 64; i++ {
		w15 := w[i - 15]
		w2 := w[i - 2]
		s0 := sha256_rotr32(w15, 7) ^ sha256_rotr32(w15, 18) ^ (w15 >> 3)
		s1 := sha256_rotr32(w2, 17) ^ sha256_rotr32(w2, 19) ^ (w2 >> 10)
		w[i] = w[i - 16] + s0 + w[i - 7] + s1
	}

	mut a := state[0]
	mut b := state[1]
	mut c := state[2]
	mut d := state[3]
	mut e := state[4]
	mut f := state[5]
	mut g := state[6]
	mut hh := state[7]

	for i := 0; i < 64; i++ {
		ep1 := sha256_rotr32(e, 6) ^ sha256_rotr32(e, 11) ^ sha256_rotr32(e, 25)
		ch := (e & f) ^ ((~e) & g)
		temp1 := hh + ep1 + ch + sha256_k[i] + w[i]
		ep0 := sha256_rotr32(a, 2) ^ sha256_rotr32(a, 13) ^ sha256_rotr32(a, 22)
		maj := (a & b) ^ (a & c) ^ (b & c)
		temp2 := ep0 + maj

		hh = g
		g = f
		f = e
		e = d + temp1
		d = c
		c = b
		b = a
		a = temp1 + temp2
	}

	state[0] += a
	state[1] += b
	state[2] += c
	state[3] += d
	state[4] += e
	state[5] += f
	state[6] += g
	state[7] += hh
}

fn sha256_compress_fixed(mut state [8]u32, blk [64]u8) {
	mut w := [64]u32{}
	for i := 0; i < 16; i++ {
		off := i * 4
		w[i] = (u32(blk[off]) << 24) | (u32(blk[off + 1]) << 16) | (u32(blk[off + 2]) << 8) | u32(blk[off + 3])
	}
	for i := 16; i < 64; i++ {
		w15 := w[i - 15]
		w2 := w[i - 2]
		s0 := sha256_rotr32(w15, 7) ^ sha256_rotr32(w15, 18) ^ (w15 >> 3)
		s1 := sha256_rotr32(w2, 17) ^ sha256_rotr32(w2, 19) ^ (w2 >> 10)
		w[i] = w[i - 16] + s0 + w[i - 7] + s1
	}

	mut a := state[0]
	mut b := state[1]
	mut c := state[2]
	mut d := state[3]
	mut e := state[4]
	mut f := state[5]
	mut g := state[6]
	mut hh := state[7]

	for i := 0; i < 64; i++ {
		ep1 := sha256_rotr32(e, 6) ^ sha256_rotr32(e, 11) ^ sha256_rotr32(e, 25)
		ch := (e & f) ^ ((~e) & g)
		temp1 := hh + ep1 + ch + sha256_k[i] + w[i]
		ep0 := sha256_rotr32(a, 2) ^ sha256_rotr32(a, 13) ^ sha256_rotr32(a, 22)
		maj := (a & b) ^ (a & c) ^ (b & c)
		temp2 := ep0 + maj

		hh = g
		g = f
		f = e
		e = d + temp1
		d = c
		c = b
		b = a
		a = temp1 + temp2
	}

	state[0] += a
	state[1] += b
	state[2] += c
	state[3] += d
	state[4] += e
	state[5] += f
	state[6] += g
	state[7] += hh
}

// new_sha256 creates an initialized streaming FIPS 180-4 SHA-256 hasher (0 heap allocations).
pub fn new_sha256() Sha256Hasher {
	return Sha256Hasher{
		state:       sha256_iv
		initialized: true
	}
}

// reset re-initializes the hasher to the empty FIPS 180-4 initial state.
pub fn (mut h Sha256Hasher) reset() {
	h.state = sha256_iv
	h.block = [64]u8{}
	h.block_len = 0
	h.total_len = 0
	h.initialized = true
}

// update absorbs data into the running SHA-256 state with 0 heap allocations.
pub fn (mut h Sha256Hasher) update(data []u8) {
	if !h.initialized {
		h.reset()
	}
	if data.len == 0 {
		return
	}
	h.total_len += u64(data.len)
	mut offset := 0
	if h.block_len > 0 {
		space := 64 - h.block_len
		take := if data.len < space { data.len } else { space }
		for i := 0; i < take; i++ {
			h.block[h.block_len + i] = data[i]
		}
		h.block_len += take
		offset += take
		if h.block_len == 64 {
			sha256_compress_fixed(mut h.state, h.block)
			h.block_len = 0
		}
	}
	for data.len - offset >= 64 {
		sha256_compress(mut h.state, unsafe { &u8(data.data) + offset })
		offset += 64
	}
	rem := data.len - offset
	if rem > 0 {
		for i := 0; i < rem; i++ {
			h.block[i] = data[offset + i]
		}
		h.block_len = rem
	}
}

// finalize computes and returns the 32-byte FIPS 180-4 SHA-256 digest without
// mutating the hasher state (0 heap allocations).
pub fn (h Sha256Hasher) finalize() [32]u8 {
	mut state := [8]u32{}
	if h.initialized {
		state = h.state
	} else {
		state = sha256_iv
	}
	mut pad := [64]u8{}
	blen := if h.initialized { h.block_len } else { 0 }
	total := if h.initialized { h.total_len } else { u64(0) }
	for i := 0; i < blen; i++ {
		pad[i] = h.block[i]
	}
	pad[blen] = 0x80
	if blen >= 56 {
		sha256_compress_fixed(mut state, pad)
		pad = [64]u8{}
	}
	bit_len := total << 3
	pad[56] = u8(bit_len >> 56)
	pad[57] = u8(bit_len >> 48)
	pad[58] = u8(bit_len >> 40)
	pad[59] = u8(bit_len >> 32)
	pad[60] = u8(bit_len >> 24)
	pad[61] = u8(bit_len >> 16)
	pad[62] = u8(bit_len >> 8)
	pad[63] = u8(bit_len)
	sha256_compress_fixed(mut state, pad)

	mut out := [32]u8{}
	for i := 0; i < 8; i++ {
		store_u32_be(mut out, i * 4, state[i])
	}
	return out
}

// sha256 computes the single-shot FIPS 180-4 SHA-256 digest of data (0 heap allocations).
pub fn sha256(data []u8) [32]u8 {
	mut h := new_sha256()
	h.update(data)
	return h.finalize()
}
