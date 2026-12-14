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
	assert score == -1.0

	crc_input := [u8(`1`), `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`]
	defer {
		unsafe { crc_input.free() }
	}
	check_crc := bits.crc32c(crc_input)
	assert check_crc == u32(0xe3069283)

	scan_input := [u8(`h`), `e`, `l`, `l`, `o`, `-`, `k`, `e`, `r`, `n`, `e`, `l`, `s`]
	defer {
		unsafe { scan_input.free() }
	}
	idx := kbytes.find(scan_input, `k`) or { -1 }
	assert idx == 6

	needle := [u8(`k`), `e`, `r`, `n`]
	defer {
		unsafe { needle.free() }
	}
	sub_idx := kbytes.find_subslice(scan_input, needle) or { -1 }
	assert sub_idx == 6

	digest := kbytes.sha256(scan_input)
	assert digest.len == 32

	bit_words := [u64(0b10110)]
	mut bit_positions := []int{len: 8}
	defer {
		unsafe {
			bit_words.free()
			bit_positions.free()
		}
	}
	set_count := bits.decode_set_bits_into(mut bit_positions, bit_words, 5)!
	assert set_count == 3 && bit_positions[0] == 1 && bit_positions[2] == 4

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
	assert edit.distance_u8_into(mut edit_scratch, edit_a, edit_b)! == 3
	within := edit.within_u8_into(mut edit_scratch, edit_a, edit_b, 2)!
	assert !within.within
	myers_pat := edit.compile_myers_u8(edit_a)!
	assert myers_pat.distance(edit_b)! == 3

	div := arith.new_fast_divider_u64(13)!
	q, r := div.div_mod(1000000007)!
	assert q == 76923077 && r == 6

	mut rng := random.seeded(random.seed_from_u64(42), .xoshiro256ss_v1)!
	mut child := rng.split()!
	_ = child.next_u64()!

	sz := units.mib(4)!
	assert sz.count() == 4 * 1024 * 1024

	ctx := decimal.new_context(2, .half_even)!
	price := decimal.parse('12.50')!
	total := ctx.mul(price, decimal.from_i64(3))!
	mut fmt_buf := []u8{len: 32}
	defer {
		unsafe { fmt_buf.free() }
	}
	written := total.format_into(mut fmt_buf)!
	assert written > 0

	comp_vals := [1e16, 1.0, -1e16]
	defer {
		unsafe { comp_vals.free() }
	}
	comp := numeric.sum_compensated(comp_vals, .reject)!
	assert comp == 1.0

	mut m := stats.new_moments(.reject)!
	m.add(2.0)!
	m.add(4.0)!
	assert m.count() == 2
}

fn main() {
	run_demo() or {
		errors.destroy_error(err)
		eprintln('kernels basic example failed')
		exit(1)
	}
	println('kernels basic example ok')
}
