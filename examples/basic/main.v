module main

import base.errors
import kernels
import kernels.arith
import kernels.bits
import kernels.bytes as kbytes
import kernels.cpu
import kernels.decimal
import kernels.edit
import kernels.numeric
import kernels.random
import kernels.stats
import kernels.units

fn run_demo() ! {
	features := cpu.features()
	backend := kernels.active_backend(features)
	_ = backend

	vec_a := [1.5, 2.0, -3.0]
	defer {
		unsafe { vec_a.free() }
	}
	vec_b := [4.0, -0.5, 2.0]
	defer {
		unsafe { vec_b.free() }
	}
	score := kernels.dot_f64(vec_a, vec_b, .strict, .reject)!
	if score != -1.0 {
		return error('unexpected dot product')
	}

	crc_input := [u8(`1`), `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`]
	defer {
		unsafe { crc_input.free() }
	}
	check_crc := bits.crc32c(crc_input)
	if check_crc != u32(0xe3069283) {
		return error('unexpected CRC32C')
	}

	scan_input := [u8(`h`), `e`, `l`, `l`, `o`, `-`, `k`, `e`, `r`, `n`, `e`, `l`, `s`]
	defer {
		unsafe { scan_input.free() }
	}
	idx := kbytes.find(scan_input, `k`) or { -1 }
	if idx != 6 {
		return error('unexpected byte index')
	}

	needle := [u8(`k`), `e`, `r`, `n`]
	defer {
		unsafe { needle.free() }
	}
	sub_idx := kbytes.find_subslice(scan_input, needle) or { -1 }
	if sub_idx != 6 {
		return error('unexpected subslice index')
	}

	digest := kbytes.sha256(scan_input)
	if digest.len != 32 {
		return error('unexpected SHA-256 digest length')
	}

	bit_words := [u64(0b10110)]
	mut bit_positions := []int{len: 8}
	defer {
		unsafe {
			bit_words.free()
			bit_positions.free()
		}
	}
	set_count := bits.decode_set_bits_into(mut bit_positions, bit_words, 5)!
	if set_count != 3 || bit_positions[0] != 1 || bit_positions[2] != 4 {
		return error('unexpected set-bit positions')
	}

	edit_a := [u8(`k`), `i`, `t`, `t`, `e`, `n`]
	edit_b := [u8(`s`), `i`, `t`, `t`, `i`, `n`, `g`]
	mut edit_scratch := []int{len: 8}
	defer {
		unsafe {
			edit_a.free()
			edit_b.free()
			edit_scratch.free()
		}
	}
	distance := edit.distance_u8_into(mut edit_scratch, edit_a, edit_b)!
	if distance != 3 {
		return error('unexpected edit distance')
	}
	within := edit.within_u8_into(mut edit_scratch, edit_a, edit_b, 2)!
	if within.within {
		return error('edit distance unexpectedly within threshold')
	}
	myers_pat := edit.compile_myers_u8(edit_a)!
	myers_distance := myers_pat.distance(edit_b)!
	if myers_distance != 3 {
		return error('unexpected Myers edit distance')
	}

	div := arith.new_fast_divider_u64(13)!
	q, r := div.div_mod(1000000007)!
	if q != 76923077 || r != 6 {
		return error('unexpected quotient or remainder')
	}

	mut rng := random.seeded(random.seed_from_u64(42), .xoshiro256ss_v1)!
	mut child := rng.split()!
	_ = child.next_u64()!

	sz := units.mib(4)!
	if sz.count() != 4 * 1024 * 1024 {
		return error('unexpected MiB byte count')
	}

	ctx := decimal.new_context(2, .half_even)!
	price := decimal.parse('12.50')!
	total := ctx.mul(price, decimal.from_i64(3))!
	mut fmt_buf := []u8{len: 32}
	defer {
		unsafe { fmt_buf.free() }
	}
	written := total.format_into(mut fmt_buf)!
	if written <= 0 {
		return error('decimal formatting wrote no bytes')
	}

	comp_vals := [1e16, 1.0, -1e16]
	defer {
		unsafe { comp_vals.free() }
	}
	comp := numeric.sum_compensated(comp_vals, .reject)!
	if comp != 1.0 {
		return error('unexpected compensated sum')
	}

	mut m := stats.new_moments(.reject)!
	m.add(2.0)!
	m.add(4.0)!
	if m.count() != 2 {
		return error('unexpected moments count')
	}
}

fn main() {
	run_demo() or {
		eprintln('kernels basic example failed')
		eprintln(err.msg())
		errors.destroy_error(err)
		exit(1)
	}
	println('kernels basic example ok')
}
