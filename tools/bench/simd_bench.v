module main

import base.errors
import kernels
import kernels.arith
import kernels.bits
import kernels.bytes as kbytes
import kernels.cpu
import kernels.edit
import kernels.stats
import math
import math.bits as mbits
import time

const byte_len = 65536
const word_len = 8192
const f64_len = 8192
const target_ns = i64(25_000_000)

fn require(cond bool, msg string) {
	if !cond {
		eprintln('BENCH VERIFICATION FAILED: ${msg}')
		exit(1)
	}
}

fn build_crc32c_table() [256]u32 {
	mut table := [256]u32{}
	for i := 0; i < 256; i++ {
		mut crc := u32(i)
		for _ in 0 .. 8 {
			if (crc & 1) != 0 {
				crc = (crc >> 1) ^ u32(0x82f63b78)
			} else {
				crc >>= 1
			}
		}
		table[i] = crc
	}
	return table
}

@[inline]
fn bswap64(w u64) u64 {
	return ((w & u64(0x00000000000000ff)) << 56) | ((w & u64(0x000000000000ff00)) << 40) | ((w & u64(0x0000000000ff0000)) << 24) | ((w & u64(0x00000000ff000000)) << 8) | ((w & u64(0x000000ff00000000)) >> 8) | ((w & u64(0x0000ff0000000000)) >> 24) | ((w & u64(0x00ff000000000000)) >> 40) | ((w & u64(0xff00000000000000)) >> 56)
}

@[inline]
fn load_u64_le(ptr &u8) u64 {
	mut w := u64(0)
	unsafe {
		vmemcpy(&w, ptr, 8)
	}
	$if !little_endian {
		return bswap64(w)
	}
	return w
}

@[inline]
fn store_u64_le(ptr &u8, val u64) {
	mut w := val
	$if !little_endian {
		w = bswap64(val)
	}
	unsafe {
		vmemcpy(ptr, &w, 8)
	}
}

@[noinline]
fn ref_crc32c(data []u8, table [256]u32) u32 {
	mut c := u32(0xffffffff)
	for b in data {
		c = (c >> 8) ^ table[u8(c ^ u32(b))]
	}
	return c ^ u32(0xffffffff)
}

@[noinline]
fn ref_popcount_bytes(data []u8) u64 {
	mut total := u64(0)
	mut i := 0
	for data.len - i >= 8 {
		mut w := u64(0)
		unsafe {
			vmemcpy(&w, &u8(data.data) + i, 8)
		}
		total += u64(mbits.ones_count_64(w))
		i += 8
	}
	for i < data.len {
		total += u64(mbits.ones_count_8(data[i]))
		i++
	}
	return total
}

@[noinline]
fn ref_popcount_u64_slice(words []u64) u64 {
	mut total := u64(0)
	for w in words {
		total += u64(mbits.ones_count_64(w))
	}
	return total
}

@[noinline]
fn ref_bitwise_xor_into(mut out []u64, a []u64, b []u64) {
	for i := 0; i < out.len; i++ {
		out[i] = a[i] ^ b[i]
	}
}

@[noinline]
fn ref_bytes_find(buf []u8, target u8) ?int {
	broadcast := u64(target) * u64(0x0101010101010101)
	mut i := 0
	for buf.len - i >= 8 {
		w := load_u64_le(unsafe { &u8(buf.data) + i })
		v := w ^ broadcast
		if ((v - u64(0x0101010101010101)) & ~v & u64(0x8080808080808080)) != 0 {
			for j := 0; j < 8; j++ {
				if buf[i + j] == target {
					return i + j
				}
			}
		}
		i += 8
	}
	for i < buf.len {
		if buf[i] == target {
			return i
		}
		i++
	}
	return none
}

@[noinline]
fn ref_bytes_count(buf []u8, target u8) int {
	broadcast := u64(target) * u64(0x0101010101010101)
	mut count := 0
	mut i := 0
	for buf.len - i >= 8 {
		v := load_u64_le(unsafe { &u8(buf.data) + i }) ^ broadcast
		eq := ~((v & u64(0x7f7f7f7f7f7f7f7f)) + u64(0x7f7f7f7f7f7f7f7f)) & ~v & u64(0x8080808080808080)
		count += int(((eq >> 7) * u64(0x0101010101010101)) >> 56)
		i += 8
	}
	for i < buf.len {
		if buf[i] == target {
			count++
		}
		i++
	}
	return count
}

@[noinline]
fn ref_bytes_is_ascii(buf []u8) bool {
	mut i := 0
	for buf.len - i >= 8 {
		if (load_u64_le(unsafe { &u8(buf.data) + i }) & u64(0x8080808080808080)) != 0 {
			return false
		}
		i += 8
	}
	for i < buf.len {
		if buf[i] > 0x7f {
			return false
		}
		i++
	}
	return true
}

@[noinline]
fn ref_validate_utf8(buf []u8) bool {
	mut i := 0
	for i < buf.len {
		for buf.len - i >= 8
			&& (load_u64_le(unsafe { &u8(buf.data) + i }) & u64(0x8080808080808080)) == 0 {
			i += 8
		}
		if i >= buf.len {
			break
		}
		b0 := buf[i]
		if b0 <= 0x7f {
			i++
			continue
		}
		if b0 >= 0xc2 && b0 <= 0xdf {
			if buf.len - i < 2 {
				return false
			}
			b1 := buf[i + 1]
			if b1 < 0x80 || b1 > 0xbf {
				return false
			}
			i += 2
			continue
		}
		if b0 >= 0xe0 && b0 <= 0xef {
			if buf.len - i < 3 {
				return false
			}
			b1 := buf[i + 1]
			b2 := buf[i + 2]
			if b0 == 0xe0 {
				if b1 < 0xa0 || b1 > 0xbf {
					return false
				}
			} else if b0 == 0xed {
				if b1 < 0x80 || b1 > 0x9f {
					return false
				}
			} else {
				if b1 < 0x80 || b1 > 0xbf {
					return false
				}
			}
			if b2 < 0x80 || b2 > 0xbf {
				return false
			}
			i += 3
			continue
		}
		if b0 >= 0xf0 && b0 <= 0xf4 {
			if buf.len - i < 4 {
				return false
			}
			b1 := buf[i + 1]
			b2 := buf[i + 2]
			b3 := buf[i + 3]
			if b0 == 0xf0 {
				if b1 < 0x90 || b1 > 0xbf {
					return false
				}
			} else if b0 == 0xf4 {
				if b1 < 0x80 || b1 > 0x8f {
					return false
				}
			} else {
				if b1 < 0x80 || b1 > 0xbf {
					return false
				}
			}
			if b2 < 0x80 || b2 > 0xbf || b3 < 0x80 || b3 > 0xbf {
				return false
			}
			i += 4
			continue
		}
		return false
	}
	return true
}

@[noinline]
fn ref_bytes_xor_into(mut out []u8, a []u8, b []u8) {
	mut i := 0
	for out.len - i >= 8 {
		va := load_u64_le(unsafe { &u8(a.data) + i })
		vb := load_u64_le(unsafe { &u8(b.data) + i })
		store_u64_le(unsafe { &u8(out.data) + i }, va ^ vb)
		i += 8
	}
	for i < out.len {
		out[i] = a[i] ^ b[i]
		i++
	}
}

@[noinline]
fn ref_sum_f64_approx(values []f64) f64 {
	mut a0 := 0.0
	mut a1 := 0.0
	mut a2 := 0.0
	mut a3 := 0.0
	mut i := 0
	for values.len - i >= 4 {
		a0 += values[i]
		a1 += values[i + 1]
		a2 += values[i + 2]
		a3 += values[i + 3]
		i += 4
	}
	mut tail := 0.0
	for i < values.len {
		tail += values[i]
		i++
	}
	return ((a0 + a1) + (a2 + a3)) + tail
}

@[noinline]
fn ref_dot_strict_f64(a []f64, b []f64) f64 {
	mut acc := 0.0
	for i := 0; i < a.len; i++ {
		acc = math.fma(a[i], b[i], acc)
	}
	return acc
}

@[noinline]
fn ref_dot_approx_f64(a []f64, b []f64) f64 {
	mut a0 := 0.0
	mut a1 := 0.0
	mut a2 := 0.0
	mut a3 := 0.0
	mut i := 0
	for a.len - i >= 4 {
		a0 = math.fma(a[i], b[i], a0)
		a1 = math.fma(a[i + 1], b[i + 1], a1)
		a2 = math.fma(a[i + 2], b[i + 2], a2)
		a3 = math.fma(a[i + 3], b[i + 3], a3)
		i += 4
	}
	mut tail := 0.0
	for i < a.len {
		tail = math.fma(a[i], b[i], tail)
		i++
	}
	return ((a0 + a1) + (a2 + a3)) + tail
}

@[noinline]
fn ref_add_into_f64(mut out []f64, a []f64, b []f64) {
	for i := 0; i < out.len; i++ {
		out[i] = a[i] + b[i]
	}
}

@[noinline]
fn mul_f64_unfused(a f64, b f64) f64 {
	return a * b
}

@[noinline]
fn ref_axpy_strict(mut y []f64, a f64, x []f64) {
	for i := 0; i < y.len; i++ {
		y[i] = math.fma(a, x[i], y[i])
	}
}

@[noinline]
fn ref_axpy_approx(mut y []f64, a f64, x []f64) {
	for i := 0; i < y.len; i++ {
		y[i] = mul_f64_unfused(a, x[i]) + y[i]
	}
}

fn median3(a i64, b i64, c i64) i64 {
	if a <= b {
		if b <= c {
			return b
		}
		return if a <= c { c } else { a }
	}
	if a <= c {
		return a
	}
	return if b <= c { c } else { b }
}

fn calibrate_iters(elapsed_ns i64, sample_iters int, max_iters int) int {
	if elapsed_ns <= 0 {
		return max_iters & ~1
	}
	scaled := (i64(sample_iters) * target_ns) / elapsed_ns
	mut res := int(scaled)
	if scaled < 64 {
		res = 64
	} else if scaled > i64(max_iters) {
		res = max_iters
	}
	return (res + 1) & ~1
}

fn format_throughput(bytes_total u64, elapsed_ns i64) string {
	ns := if elapsed_ns > 0 { f64(elapsed_ns) } else { 1.0 }
	gb_s := f64(bytes_total) / ns
	if gb_s >= 1.0 {
		return '${gb_s:.2f} GB/s'
	}
	mb_s := gb_s * 1000.0
	return '${mb_s:.1f} MB/s'
}

fn print_row(name string, traffic_bytes_per_iter u64, iters int, ref_ns i64, simd_ns i64) {
	total_bytes := traffic_bytes_per_iter * u64(iters)
	ref_tp := format_throughput(total_bytes, ref_ns)
	simd_tp := format_throughput(total_bytes, simd_ns)
	speedup := if simd_ns > 0 { f64(ref_ns) / f64(simd_ns) } else { 0.0 }
	unsafe {
		C.printf(c'%-34.*s | %6d | %10.*s | %10.*s | %6.2fx\n', name.len, name.str,
			iters, ref_tp.len, ref_tp.str, simd_tp.len, simd_tp.str, speedup)
		ref_tp.free()
		simd_tp.free()
	}
}

fn run_benchmarks() ! {
	feat := cpu.features()
	crc_table := build_crc32c_table()
	hdr := 'Host arch: ${feat.arch()} | simd_compiled: ${cpu.simd_compiled()} | active_backend: ${kernels.active_backend(feat)} | dispatch_mask: 0x${cpu.host_dispatch_mask():04x}'
	println(hdr)
	unsafe { hdr.free() }
	println('Throughput uses effective memory traffic (read + write byte streams); median of 3 runs.')
	println('Kernel                             |  Iters |   Portable |       SIMD | Speedup')
	println('-----------------------------------+--------+------------+------------+--------')

	mut bytes_a := []u8{len: byte_len}
	mut bytes_b := []u8{len: byte_len}
	mut bytes_out_ref := []u8{len: byte_len}
	mut bytes_out_simd := []u8{len: byte_len}
	mut ascii_buf := []u8{len: byte_len}
	mut utf8_ascii_buf := []u8{len: byte_len}
	mut utf8_mixed_buf := []u8{len: byte_len}
	mut find_buf := []u8{len: byte_len}

	mut words_a := []u64{len: word_len}
	mut words_b := []u64{len: word_len}
	mut words_out_ref := []u64{len: word_len}
	mut words_out_simd := []u64{len: word_len}

	mut f64_a := []f64{len: f64_len}
	mut f64_b := []f64{len: f64_len}
	mut f64_out_ref := []f64{len: f64_len}
	mut f64_out_simd := []f64{len: f64_len}

	defer {
		unsafe {
			bytes_a.free()
			bytes_b.free()
			bytes_out_ref.free()
			bytes_out_simd.free()
			ascii_buf.free()
			utf8_ascii_buf.free()
			utf8_mixed_buf.free()
			find_buf.free()
			words_a.free()
			words_b.free()
			words_out_ref.free()
			words_out_simd.free()
			f64_a.free()
			f64_b.free()
			f64_out_ref.free()
			f64_out_simd.free()
		}
	}

	for i := 0; i < byte_len; i++ {
		bytes_a[i] = u8((i * 31 + 7) & 0xff)
		bytes_b[i] = u8((i * 17 + 3) & 0xff)
		ascii_buf[i] = u8(`a` + (i % 26))
		utf8_ascii_buf[i] = u8(`A` + (i % 26))
		find_buf[i] = u8(`x`)
	}
	// Valid multi-byte UTF-8 tail in ASCII-heavy buffer.
	utf8_ascii_buf[byte_len - 5] = 0xc3
	utf8_ascii_buf[byte_len - 4] = 0xa9
	utf8_ascii_buf[byte_len - 3] = 0xe2
	utf8_ascii_buf[byte_len - 2] = 0x82
	utf8_ascii_buf[byte_len - 1] = 0xac
	find_buf[byte_len - 7] = u8(`!`)

	// Populate mixed non-ASCII UTF-8 buffer: repeating 2-byte Latin (U+00E9) + 3-byte CJK (U+4E2D).
	mut pos := 0
	for pos + 5 <= byte_len {
		utf8_mixed_buf[pos] = 0xc3
		utf8_mixed_buf[pos + 1] = 0xa9
		utf8_mixed_buf[pos + 2] = 0xe4
		utf8_mixed_buf[pos + 3] = 0xb8
		utf8_mixed_buf[pos + 4] = 0xad
		pos += 5
	}
	for pos < byte_len {
		utf8_mixed_buf[pos] = u8(`a`)
		pos++
	}

	for i := 0; i < word_len; i++ {
		words_a[i] = u64(i) * u64(0x9e3779b97f4a7c15) ^ u64(0x5555555555555555)
		words_b[i] = u64(i) * u64(0xbf58476d1ce4e5b9) ^ u64(0x0f0f0f0f0f0f0f0f)
	}

	for i := 0; i < f64_len; i++ {
		f64_a[i] = f64((i % 17) + 1) * 0.25
		f64_b[i] = f64((i % 13) + 1) * 0.5
	}

	mut sink := u64(0)

	// 1. bits.crc32c (64 KiB, 1x read traffic)
	{
		orig0 := bytes_a[0]
		t_cal := time.new_stopwatch()
		for i in 0 .. 32 {
			bytes_a[0] = orig0 ^ u8(i & 1)
			sink += u64(ref_crc32c(bytes_a, crc_table))
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 32, 16384)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := u32(0)
		mut s_val := u32(0)
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for i in 0 .. iters {
				bytes_a[0] = orig0 ^ u8(i & 1)
				r_val = ref_crc32c(bytes_a, crc_table)
				sink += u64(r_val)
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for i in 0 .. iters {
				bytes_a[0] = orig0 ^ u8(i & 1)
				s_val = bits.crc32c(bytes_a)
				sink += u64(s_val)
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		bytes_a[0] = orig0
		require(r_val == s_val, 'bits.crc32c mismatch')
		print_row('bits.crc32c (64 KiB)', u64(byte_len), iters, median3(r_times[0], r_times[1],
			r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 2. bits.popcount_bytes (64 KiB, 1x read traffic)
	{
		orig0 := bytes_a[0]
		t_cal := time.new_stopwatch()
		for i in 0 .. 32 {
			bytes_a[0] = orig0 ^ u8(i & 1)
			sink += ref_popcount_bytes(bytes_a)
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 32, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := u64(0)
		mut s_val := u64(0)
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for i in 0 .. iters {
				bytes_a[0] = orig0 ^ u8(i & 1)
				r_val = ref_popcount_bytes(bytes_a)
				sink += r_val
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for i in 0 .. iters {
				bytes_a[0] = orig0 ^ u8(i & 1)
				s_val = bits.popcount_bytes(bytes_a)
				sink += s_val
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		bytes_a[0] = orig0
		require(r_val == s_val, 'bits.popcount_bytes mismatch')
		print_row('bits.popcount_bytes (64 KiB)', u64(byte_len), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 3. bits.popcount_u64_slice (8192 words, 1x read traffic)
	{
		orig0 := words_a[0]
		t_cal := time.new_stopwatch()
		for i in 0 .. 64 {
			words_a[0] = orig0 ^ u64(i & 1)
			sink += ref_popcount_u64_slice(words_a)
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := u64(0)
		mut s_val := u64(0)
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for i in 0 .. iters {
				words_a[0] = orig0 ^ u64(i & 1)
				r_val = ref_popcount_u64_slice(words_a)
				sink += r_val
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for i in 0 .. iters {
				words_a[0] = orig0 ^ u64(i & 1)
				s_val = bits.popcount_u64_slice(words_a)
				sink += s_val
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		words_a[0] = orig0
		require(r_val == s_val, 'bits.popcount_u64_slice mismatch')
		print_row('bits.popcount_u64_slice (8192w)', u64(word_len * 8), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 4. bits.bitwise_xor_into (8192 words, 3x traffic: 2 read + 1 write)
	{
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			ref_bitwise_xor_into(mut words_out_ref, words_a, words_b)
			sink ^= words_out_ref[0]
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				ref_bitwise_xor_into(mut words_out_ref, words_a, words_b)
				sink ^= words_out_ref[word_len - 1]
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				bits.bitwise_xor_into(mut words_out_simd, words_a, words_b, .forbid_overlap)!
				sink ^= words_out_simd[word_len - 1]
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(words_out_ref == words_out_simd, 'bits.bitwise_xor_into mismatch')
		print_row('bits.bitwise_xor_into (8192w)', u64(word_len * 24), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 5. bytes.find (64 KiB, match near end, 1x read traffic)
	{
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			if idx := ref_bytes_find(find_buf, u8(`!`)) {
				sink ^= u64(idx)
			}
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := -1
		mut s_val := -1
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				r_val = ref_bytes_find(find_buf, u8(`!`)) or { -1 }
				sink ^= u64(r_val)
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				s_val = kbytes.find(find_buf, u8(`!`)) or { -1 }
				sink ^= u64(s_val)
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(r_val == s_val && r_val == byte_len - 7, 'bytes.find mismatch')
		print_row('bytes.find (64 KiB, near end)', u64(byte_len), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 6. bytes.count_byte (64 KiB, 1x read traffic)
	{
		orig0 := ascii_buf[0]
		t_cal := time.new_stopwatch()
		for i in 0 .. 64 {
			ascii_buf[0] = orig0 ^ u8(i & 1)
			sink += u64(ref_bytes_count(ascii_buf, u8(`k`)))
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := 0
		mut s_val := 0
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for i in 0 .. iters {
				ascii_buf[0] = orig0 ^ u8(i & 1)
				r_val = ref_bytes_count(ascii_buf, u8(`k`))
				sink += u64(r_val)
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for i in 0 .. iters {
				ascii_buf[0] = orig0 ^ u8(i & 1)
				s_val = kbytes.count_byte(ascii_buf, u8(`k`))
				sink += u64(s_val)
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		ascii_buf[0] = orig0
		require(r_val == s_val, 'bytes.count_byte mismatch')
		print_row('bytes.count_byte (64 KiB)', u64(byte_len), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 7. bytes.is_ascii (64 KiB, 1x read traffic)
	{
		orig0 := ascii_buf[0]
		t_cal := time.new_stopwatch()
		for i in 0 .. 64 {
			ascii_buf[0] = orig0 ^ u8(i & 1)
			if ref_bytes_is_ascii(ascii_buf) {
				sink += 1
			}
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := false
		mut s_val := false
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for i in 0 .. iters {
				ascii_buf[0] = orig0 ^ u8(i & 1)
				r_val = ref_bytes_is_ascii(ascii_buf)
				if r_val {
					sink += 1
				}
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for i in 0 .. iters {
				ascii_buf[0] = orig0 ^ u8(i & 1)
				s_val = kbytes.is_ascii(ascii_buf)
				if s_val {
					sink += 1
				}
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		ascii_buf[0] = orig0
		require(r_val == s_val && r_val, 'bytes.is_ascii mismatch')
		print_row('bytes.is_ascii (64 KiB)', u64(byte_len), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 8a. bytes.validate_utf8 (64 KiB ASCII-heavy UTF-8, 1x read traffic)
	{
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			if ref_validate_utf8(utf8_ascii_buf) {
				sink ^= 1
			}
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := false
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				r_val = ref_validate_utf8(utf8_ascii_buf)
				if r_val {
					sink ^= 1
				}
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				kbytes.validate_utf8(utf8_ascii_buf)!
				sink ^= 1
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(r_val, 'bytes.validate_utf8 (ASCII) mismatch')
		print_row('bytes.validate_utf8 (ASCII 64K)', u64(byte_len), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 8b. bytes.validate_utf8 (64 KiB mixed non-ASCII UTF-8, 1x read traffic)
	{
		t_cal := time.new_stopwatch()
		for _ in 0 .. 32 {
			if ref_validate_utf8(utf8_mixed_buf) {
				sink ^= 1
			}
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 32, 16384)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := false
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				r_val = ref_validate_utf8(utf8_mixed_buf)
				if r_val {
					sink ^= 1
				}
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				kbytes.validate_utf8(utf8_mixed_buf)!
				sink ^= 1
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(r_val, 'bytes.validate_utf8 (mixed) mismatch')
		print_row('bytes.validate_utf8 (mixed 64K)', u64(byte_len), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 9. bytes.xor_into (64 KiB, 3x traffic: 2 read + 1 write)
	{
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			ref_bytes_xor_into(mut bytes_out_ref, bytes_a, bytes_b)
			sink ^= u64(bytes_out_ref[0])
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				ref_bytes_xor_into(mut bytes_out_ref, bytes_a, bytes_b)
				sink ^= u64(bytes_out_ref[byte_len - 1])
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				kbytes.xor_into(mut bytes_out_simd, bytes_a, bytes_b, .forbid_overlap)!
				sink ^= u64(bytes_out_simd[byte_len - 1])
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(bytes_out_ref == bytes_out_simd, 'bytes.xor_into mismatch')
		print_row('bytes.xor_into (64 KiB)', u64(byte_len * 3), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 10. kernels.sum_f64(.approx, .propagate) (8192 f64, 1x read traffic)
	{
		orig0 := f64_a[0]
		t_cal := time.new_stopwatch()
		for i in 0 .. 64 {
			f64_a[0] = orig0 + f64(i & 1) * 0.25
			sink += math.f64_bits(ref_sum_f64_approx(f64_a))
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := 0.0
		mut s_val := 0.0
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for i in 0 .. iters {
				f64_a[0] = orig0 + f64(i & 1) * 0.25
				r_val = ref_sum_f64_approx(f64_a)
				sink += math.f64_bits(r_val)
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for i in 0 .. iters {
				f64_a[0] = orig0 + f64(i & 1) * 0.25
				s_val = kernels.sum_f64(f64_a, .approx, .propagate)!
				sink += math.f64_bits(s_val)
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		f64_a[0] = orig0
		require(math.f64_bits(r_val) == math.f64_bits(s_val), 'kernels.sum_f64 (.approx) mismatch')
		print_row('kernels.sum_f64 (.approx, 8192)', u64(f64_len * 8), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 11. kernels.dot_f64(.strict, .propagate) (8192 f64, 2x read traffic)
	{
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			sink ^= math.f64_bits(ref_dot_strict_f64(f64_a, f64_b))
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := 0.0
		mut s_val := 0.0
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				r_val = ref_dot_strict_f64(f64_a, f64_b)
				sink ^= math.f64_bits(r_val)
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				s_val = kernels.dot_f64(f64_a, f64_b, .strict, .propagate)!
				sink ^= math.f64_bits(s_val)
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(math.f64_bits(r_val) == math.f64_bits(s_val), 'kernels.dot_f64 (.strict) mismatch')
		print_row('kernels.dot_f64 (.strict, 8192)', u64(f64_len * 16), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 12. kernels.dot_f64(.approx, .propagate) (8192 f64, 2x read traffic)
	{
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			sink ^= math.f64_bits(ref_dot_approx_f64(f64_a, f64_b))
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_val := 0.0
		mut s_val := 0.0
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				r_val = ref_dot_approx_f64(f64_a, f64_b)
				sink ^= math.f64_bits(r_val)
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				s_val = kernels.dot_f64(f64_a, f64_b, .approx, .propagate)!
				sink ^= math.f64_bits(s_val)
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(math.f64_bits(r_val) == math.f64_bits(s_val), 'kernels.dot_f64 (.approx) mismatch')
		print_row('kernels.dot_f64 (.approx, 8192)', u64(f64_len * 16), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 13. kernels.add_into_f64(.forbid_overlap, .propagate) (8192 f64, 3x traffic: 2 read + 1 write)
	{
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			ref_add_into_f64(mut f64_out_ref, f64_a, f64_b)
			sink ^= math.f64_bits(f64_out_ref[0])
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 32768)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				ref_add_into_f64(mut f64_out_ref, f64_a, f64_b)
				sink ^= math.f64_bits(f64_out_ref[f64_len - 1])
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				kernels.add_into_f64(mut f64_out_simd, f64_a, f64_b, .forbid_overlap,
					.propagate)!
				sink ^= math.f64_bits(f64_out_simd[f64_len - 1])
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		for i := 0; i < f64_len; i++ {
			require(math.f64_bits(f64_out_ref[i]) == math.f64_bits(f64_out_simd[i]), 'kernels.add_into_f64 mismatch')
		}
		print_row('kernels.add_into_f64 (8192)', u64(f64_len * 24), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 14. arith.axpy_into(.strict, .forbid_overlap, .propagate) (8192 f64, 3x traffic: 2 read + 1 write)
	{
		for i := 0; i < f64_len; i++ {
			f64_out_ref[i] = 1.0
			f64_out_simd[i] = 1.0
		}
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			ref_axpy_strict(mut f64_out_ref, 0.5, f64_a)
			sink ^= math.f64_bits(f64_out_ref[0])
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 16384)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		for r in 0 .. 3 {
			for i := 0; i < f64_len; i++ {
				f64_out_ref[i] = 1.0
				f64_out_simd[i] = 1.0
			}
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				ref_axpy_strict(mut f64_out_ref, 0.5, f64_a)
				sink ^= math.f64_bits(f64_out_ref[f64_len - 1])
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				arith.axpy_into(mut f64_out_simd, 0.5, f64_a, .strict, .forbid_overlap,
					.propagate)!
				sink ^= math.f64_bits(f64_out_simd[f64_len - 1])
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		for i := 0; i < f64_len; i++ {
			require(math.f64_bits(f64_out_ref[i]) == math.f64_bits(f64_out_simd[i]), 'arith.axpy_into (.strict) mismatch')
		}
		print_row('arith.axpy_into (.strict, 8192)', u64(f64_len * 24), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 15. arith.axpy_into(.approx, .forbid_overlap, .propagate) (8192 f64, 3x traffic: 2 read + 1 write)
	{
		for i := 0; i < f64_len; i++ {
			f64_out_ref[i] = 1.0
			f64_out_simd[i] = 1.0
		}
		t_cal := time.new_stopwatch()
		for _ in 0 .. 64 {
			ref_axpy_approx(mut f64_out_ref, 0.5, f64_a)
			sink ^= math.f64_bits(f64_out_ref[0])
		}
		iters := calibrate_iters(t_cal.elapsed().nanoseconds(), 64, 16384)

		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		for r in 0 .. 3 {
			for i := 0; i < f64_len; i++ {
				f64_out_ref[i] = 1.0
				f64_out_simd[i] = 1.0
			}
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				ref_axpy_approx(mut f64_out_ref, 0.5, f64_a)
				sink ^= math.f64_bits(f64_out_ref[f64_len - 1])
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				arith.axpy_into(mut f64_out_simd, 0.5, f64_a, .approx, .forbid_overlap,
					.propagate)!
				sink ^= math.f64_bits(f64_out_simd[f64_len - 1])
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		for i := 0; i < f64_len; i++ {
			require(math.f64_bits(f64_out_ref[i]) == math.f64_bits(f64_out_simd[i]), 'arith.axpy_into (.approx) mismatch')
		}
		print_row('arith.axpy_into (.approx, 8192)', u64(f64_len * 24), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 16. edit.block_myers_distance_u8_into (512B, 10% div) vs full DP
	{
		mut ea := []u8{len: 512}
		mut eb := []u8{len: 512}
		mut dp_s := []int{len: edit.distance_scratch_len(512, 512)!}
		mut bm_s := []u64{len: edit.block_myers_scratch_len(512, 512)!}
		defer {
			unsafe {
				ea.free()
				eb.free()
				dp_s.free()
				bm_s.free()
			}
		}
		for i := 0; i < 512; i++ {
			ea[i] = u8(`a` + ((i * 7 + 3) % 26))
			eb[i] = if i % 10 == 0 { u8(`A` + (i % 26)) } else { ea[i] }
		}
		iters := 64
		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_d := 0
		mut s_d := 0
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				r_d = edit.distance_u8_into(mut dp_s, ea, eb)!
				sink += u64(r_d)
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				s_d = edit.block_myers_distance_u8_into(mut bm_s, ea, eb)!
				sink += u64(s_d)
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(r_d == s_d, 'edit.block_myers_distance_u8_into mismatch')
		print_row('edit.block_myers (512B, 10%div)', u64(1024), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 17. edit.wfa_distance_u8_into (1024B, 1% div) vs full DP
	{
		mut ea := []u8{len: 1024}
		mut eb := []u8{len: 1024}
		mut dp_s := []int{len: edit.distance_scratch_len(1024, 1024)!}
		mut wf_s := []int{len: edit.wfa_distance_scratch_len(1024, 1024)!}
		defer {
			unsafe {
				ea.free()
				eb.free()
				dp_s.free()
				wf_s.free()
			}
		}
		for i := 0; i < 1024; i++ {
			ea[i] = u8(`a` + ((i * 11 + 5) % 26))
			eb[i] = if i % 100 == 17 { u8(`Z`) } else { ea[i] }
		}
		iters := 32
		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		mut r_d := 0
		mut s_d := 0
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				r_d = edit.distance_u8_into(mut dp_s, ea, eb)!
				sink += u64(r_d)
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				s_d = edit.wfa_distance_u8_into(mut wf_s, ea, eb)!
				sink += u64(s_d)
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		require(r_d == s_d, 'edit.wfa_distance_u8_into mismatch')
		print_row('edit.wfa_distance (1KB, 1%div)', u64(2048), iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 18 & 19. edit SIMD Batch Myers (64 heterogeneous pairs: shared compiled pattern & independent)
	{
		bn := 64
		mut pat_b := []u8{len: 48}
		for i := 0; i < 48; i++ {
			pat_b[i] = u8(`a` + ((i * 5 + 1) % 26))
		}
		pat := edit.compile_myers_u8(pat_b)!
		mut texts := [][]u8{len: bn}
		mut pats := [][]u8{len: bn}
		mut total_b := u64(0)
		for i := 0; i < bn; i++ {
			tlen := 16 + ((i * 37) % 112)
			plen := 16 + ((i * 29) % 49)
			mut tb := []u8{len: tlen}
			mut pb := []u8{len: plen}
			for j := 0; j < tlen; j++ {
				tb[j] = u8(`a` + ((i * 13 + j * 3) % 26))
			}
			for j := 0; j < plen; j++ {
				pb[j] = u8(`a` + ((i * 7 + j * 5) % 26))
			}
			texts[i] = tb
			pats[i] = pb
			total_b += u64(tlen + plen)
		}
		mut out_r := []int{len: bn}
		mut out_s := []int{len: bn}
		defer {
			for i := 0; i < bn; i++ {
				unsafe {
					texts[i].free()
					pats[i].free()
				}
			}
			texts.clear()
			pats.clear()
			unsafe {
				pat_b.free()
				texts.free()
				pats.free()
				out_r.free()
				out_s.free()
			}
		}
		iters := 256
		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				for i := 0; i < bn; i++ {
					out_r[i] = pat.distance(texts[i])!
				}
				sink += u64(out_r[0] + out_r[bn - 1])
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				pat.distance_batch_into(mut out_s, texts)!
				sink += u64(out_s[0] + out_s[bn - 1])
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		for i := 0; i < bn; i++ {
			require(out_r[i] == out_s[i], 'edit.myers_batch_shared mismatch')
		}
		print_row('edit.myers_batch_shared (64x)', total_b, iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))

		for r in 0 .. 3 {
			t0 := time.new_stopwatch()
			for _ in 0 .. iters {
				for i := 0; i < bn; i++ {
					out_r[i] = edit.myers_distance_u8(pats[i], texts[i])!
				}
				sink += u64(out_r[0] + out_r[bn - 1])
			}
			r_times[r] = t0.elapsed().nanoseconds()

			t1 := time.new_stopwatch()
			for _ in 0 .. iters {
				edit.myers_distance_u8_batch_into(mut out_s, pats, texts)!
				sink += u64(out_s[0] + out_s[bn - 1])
			}
			s_times[r] = t1.elapsed().nanoseconds()
		}
		for i := 0; i < bn; i++ {
			require(out_r[i] == out_s[i], 'edit.myers_batch_indep mismatch')
		}
		print_row('edit.myers_batch_indep (64x)', total_b, iters, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	// 20. stats.DDSketch vs stats.QuantileSketch (KLL) on heavy-tailed latency (20k samples)
	{
		n_lat := 20_000
		mut lat := []f64{len: n_lat}
		defer {
			unsafe { lat.free() }
		}
		mut st := u64(0x18181818deadbeef)
		for i := 0; i < n_lat; i++ {
			st = st * u64(6364136223846793005) + u64(1442695040888963407)
			u := f64(st >> 11) * (1.0 / f64(u64(1) << 53))
			lat[i] = 0.1 * math.pow(1.0 / (1.0 - u * 0.9999), 1.25)
		}
		mut r_times := [3]i64{}
		mut s_times := [3]i64{}
		for r in 0 .. 3 {
			mut kll := stats.new_quantile_sketch(stats.QuantileConfig{ k: 256, seed: 7 })!
			t0 := time.new_stopwatch()
			for x in lat {
				kll.observe(x)!
			}
			r_times[r] = t0.elapsed().nanoseconds()
			sink ^= math.f64_bits(kll.estimate(0.99)!)
			kll.destroy()

			mut dd := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             0.01
				gamma_zero:        1e-9
				max_bins:          2048
				collapse_policy:   .collapse_lowest
				non_finite_policy: .reject
			})!
			t1 := time.new_stopwatch()
			for x in lat {
				dd.add(x)!
			}
			s_times[r] = t1.elapsed().nanoseconds()
			sink ^= math.f64_bits(dd.quantile(0.99)!)
			dd.destroy()
		}
		print_row('stats.ddsketch vs KLL (20k)', u64(n_lat * 8), 1, median3(r_times[0],
			r_times[1], r_times[2]), median3(s_times[0], s_times[1], s_times[2]))
	}

	sink_line := 'sink=${sink}'
	println(sink_line)
	unsafe { sink_line.free() }
}

fn main() {
	run_benchmarks() or {
		errors.destroy_error(err)
		eprintln('simd_bench failed')
		exit(1)
	}
}
