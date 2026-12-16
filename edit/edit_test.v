module edit

import base.errors

fn test_distance_and_within_u8_basics() ! {
	mut scratch := []int{len: 64}
	defer {
		unsafe { scratch.free() }
	}
	empty := []u8{}
	abc := [u8(`a`), `b`, `c`]
	aba := [u8(`a`), `b`, `a`]
	a_one := [u8(`a`)]
	kitten := [u8(`k`), `i`, `t`, `t`, `e`, `n`]
	sitting := [u8(`s`), `i`, `t`, `t`, `i`, `n`, `g`]
	defer {
		unsafe {
			abc.free()
			aba.free()
			a_one.free()
			kitten.free()
			sitting.free()
		}
	}

	assert distance_u8_into(mut scratch, empty, empty)! == 0
	assert distance_u8_into(mut scratch, empty, abc)! == 3
	assert distance_u8_into(mut scratch, abc, empty)! == 3
	assert distance_u8_into(mut scratch, abc, abc)! == 0
	// Overlapping prefix+suffix ('aba' vs 'a'): prefix 'a' leaves 'ba' vs '' -> distance 2.
	assert distance_u8_into(mut scratch, aba, a_one)! == 2
	assert distance_u8_into(mut scratch, a_one, aba)! == 2
	assert distance_u8_into(mut scratch, kitten, sitting)! == 3

	// WithinOutcome k-1, k, k+1 boundaries (distance == 3).
	o2 := within_u8_into(mut scratch, kitten, sitting, 2)!
	assert !o2.within && o2.distance == 0
	o3 := within_u8_into(mut scratch, kitten, sitting, 3)!
	assert o3.within && o3.distance == 3
	o4 := within_u8_into(mut scratch, kitten, sitting, 4)!
	assert o4.within && o4.distance == 3
	omax := within_u8_into(mut scratch, kitten, sitting, max_int)!
	assert omax.within && omax.distance == 3

	// k = 0 exact match vs mismatch.
	o0_eq := within_u8_into(mut scratch, abc, abc, 0)!
	assert o0_eq.within && o0_eq.distance == 0
	o0_neq := within_u8_into(mut scratch, abc, aba, 0)!
	assert !o0_neq.within && o0_neq.distance == 0

	// Length-difference fast rejection.
	o_diff := within_u8_into(mut scratch, a_one, sitting, 5)!
	assert !o_diff.within && o_diff.distance == 0
}

fn test_distance_and_within_u32_and_errors_atomic() ! {
	a := [u32(0), 0x1f600, 0xdeadbeef, max_u32]
	b := [u32(0), 0x1f601, 0xdeadbeef, 42, max_u32]
	mut scratch := []int{len: distance_scratch_len(a.len, b.len)!}
	defer {
		unsafe {
			a.free()
			b.free()
			scratch.free()
		}
	}
	assert distance_u32_into(mut scratch, a, b)! == 2
	w1 := within_u32_into(mut scratch, a, b, 1)!
	assert !w1.within && w1.distance == 0
	w2 := within_u32_into(mut scratch, a, b, 2)!
	assert w2.within && w2.distance == 2

	// Negative max_dist rejected without touching scratch.
	mut guard := [777, 888]
	defer {
		unsafe { guard.free() }
	}
	if _ := within_u32_into(mut guard, a, b, -1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	assert guard[0] == 777 && guard[1] == 888

	// Undersized scratch rejected atomically (err_scratch_too_small).
	x := [u8(`a`), `b`, `c`, `d`]
	y := [u8(`w`), `x`, `y`, `z`]
	defer {
		unsafe {
			x.free()
			y.free()
		}
	}
	if _ := distance_u8_into(mut guard, x, y) {
		assert false
	} else {
		assert errors.code_of(err) == err_scratch_too_small
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	assert guard[0] == 777 && guard[1] == 888

	if _ := within_u8_into(mut guard, x, y, 3) {
		assert false
	} else {
		assert errors.code_of(err) == err_scratch_too_small
		errors.destroy_error(err)
	}
	assert guard[0] == 777 && guard[1] == 888

	// Scratch helper boundary errors.
	if _ := distance_scratch_len(-1, 5) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	if _ := within_scratch_len(5, 5, -1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	assert within_scratch_len(1000, 1000, 2)! == 3
	assert within_scratch_len(5, 100, 2)! == 0
	if _ := distance_scratch_len(max_int, max_int) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := within_scratch_len(max_int, max_int, max_int) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
}

fn test_myers_u8_and_u32_boundaries_and_reuse() ! {
	// Lengths 0, 1, 2, 63, 64 valid; 65 rejected with err_pattern_too_long.
	empty8 := []u8{}
	p0 := compile_myers_u8(empty8)!
	assert p0.is_valid() && p0.len() == 0
	t5 := [u8(`h`), `e`, `l`, `l`, `o`]
	defer {
		unsafe { t5.free() }
	}
	assert p0.distance(t5)! == 5
	assert p0.distance(empty8)! == 0

	// Length 64 specifically exercises high_bit = u64(1) << 63 (bit 63!).
	mut p64_bytes := []u8{len: 64}
	mut t64_bytes := []u8{len: 64}
	defer {
		unsafe {
			p64_bytes.free()
			t64_bytes.free()
		}
	}
	for i := 0; i < 64; i++ {
		p64_bytes[i] = u8(`a` + (i % 26))
		t64_bytes[i] = p64_bytes[i]
	}
	t64_bytes[63] = u8(`Z`) // change specifically at bit 63!
	pat64 := compile_myers_u8(p64_bytes)!
	assert pat64.len() == 64
	assert pat64.distance(p64_bytes)! == 0
	assert pat64.distance(t64_bytes)! == 1
	w64_no := pat64.within(t64_bytes, 0)!
	assert !w64_no.within && w64_no.distance == 0
	w64_yes := pat64.within(t64_bytes, 1)!
	assert w64_yes.within && w64_yes.distance == 1

	// Compiled pattern reused across different texts with shared prefixes/suffixes.
	mut t64_del_last := []u8{len: 63}
	defer {
		unsafe { t64_del_last.free() }
	}
	for i := 0; i < 63; i++ {
		t64_del_last[i] = p64_bytes[i]
	}
	assert pat64.distance(t64_del_last)! == 1

	// Length 65 rejected.
	p65_bytes := []u8{len: 65, init: u8(`a`)}
	defer {
		unsafe { p65_bytes.free() }
	}
	if _ := compile_myers_u8(p65_bytes) {
		assert false
	} else {
		assert errors.code_of(err) == err_pattern_too_long
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}
	if _ := myers_distance_u8(p65_bytes, p64_bytes) {
		assert false
	} else {
		assert errors.code_of(err) == err_pattern_too_long
		errors.destroy_error(err)
	}

	// Uninitialized zero value fails closed.
	uninit8 := MyersPatternU8{}
	assert !uninit8.is_valid()
	if _ := uninit8.distance(t5) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	// u32 Myers with 64 distinct full-range symbols (0, max_u32, Unicode, hash stress).
	mut p64_u32 := []u32{len: 64}
	mut t64_u32 := []u32{len: 64}
	defer {
		unsafe {
			p64_u32.free()
			t64_u32.free()
		}
	}
	for i := 0; i < 64; i++ {
		sym := if i == 0 {
			u32(0)
		} else if i == 63 {
			max_u32
		} else {
			u32(i * 128 + 7)
		}
		p64_u32[i] = sym
		t64_u32[i] = sym
	}
	t64_u32[0] = u32(999999)
	t64_u32[63] = u32(888888)
	pat32 := compile_myers_u32(p64_u32)!
	assert pat32.distance(p64_u32)! == 0
	assert pat32.distance(t64_u32)! == 2
	assert myers_distance_u32(p64_u32, t64_u32)! == 2

	p65_u32 := []u32{len: 65}
	defer {
		unsafe { p65_u32.free() }
	}
	if _ := compile_myers_u32(p65_u32) {
		assert false
	} else {
		assert errors.code_of(err) == err_pattern_too_long
		errors.destroy_error(err)
	}
	uninit32 := MyersPatternU32{}
	assert !uninit32.is_valid()
	if _ := uninit32.within(t64_u32, 2) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
}

fn test_block_myers_wfa_and_hirschberg_unit_and_errors_atomic() ! {
	// Word boundaries: 63, 64, 65, 127, 128, 129, 192, 256.
	boundaries := [63, 64, 65, 127, 128, 129, 192, 256]!
	max_bm := block_myers_scratch_len(260, 260)!
	max_wfa := wfa_distance_scratch_len(260, 260)!
	max_hs := hirschberg_scratch_len(260, 260)!
	max_ho := hirschberg_output_len(260, 260)!
	mut bm_s := []u64{len: max_bm}
	mut wfa_s := []int{len: max_wfa}
	mut h_s := []int{len: max_hs}
	mut h_o := []EditOp{len: max_ho}
	mut dp_s := []int{len: 265}
	mut a_buf := []u8{len: 256}
	mut b_buf := []u8{len: 256}
	defer {
		unsafe {
			bm_s.free()
			wfa_s.free()
			h_s.free()
			h_o.free()
			dp_s.free()
			a_buf.free()
			b_buf.free()
		}
	}

	for m in boundaries {
		for i := 0; i < m; i++ {
			a_buf[i] = u8(`a` + (i % 26))
			b_buf[i] = a_buf[i]
		}
		// Mutate first, middle/word-boundary, and last byte.
		b_buf[0] = u8(`Z`)
		mid := if m > 64 { 63 } else { m / 2 }
		b_buf[mid] = u8(`Y`)
		b_buf[m - 1] = u8(`X`)
		a := unsafe { a_buf[0..m] }
		b := unsafe { b_buf[0..m] }
		exp := distance_u8_into(mut dp_s, a, b)!
		assert exp == 3
		assert block_myers_distance_u8_into(mut bm_s, a, b)! == exp
		assert wfa_distance_u8_into(mut wfa_s, a, b)! == exp
		bm_no := block_myers_within_u8_into(mut bm_s, a, b, 2)!
		assert !bm_no.within && bm_no.distance == 0
		bm_yes := block_myers_within_u8_into(mut bm_s, a, b, 3)!
		assert bm_yes.within && bm_yes.distance == 3
		wf_no := wfa_within_u8_into(mut wfa_s, a, b, 2)!
		assert !wf_no.within && wf_no.distance == 0
		wf_yes := wfa_within_u8_into(mut wfa_s, a, b, 3)!
		assert wf_yes.within && wf_yes.distance == 3
		hr := hirschberg_script_u8_into(mut h_o, mut h_s, a, b)!
		assert hr.distance == 3
		assert hr.op_count == m
	}

	// Atomic error handling on Block Myers, WFA, and Hirschberg.
	mut guard64 := [u64(111), 222]
	mut guard_i := [777, 888]
	mut guard_op := [EditOp{
		kind:  .delete
		a_idx: 9
		b_idx: 8
	}]
	x := [u8(`a`), `b`, `c`, `d`]
	y := [u8(`w`), `x`, `y`, `z`]
	defer {
		unsafe {
			guard64.free()
			guard_i.free()
			guard_op.free()
			x.free()
			y.free()
		}
	}

	if _ := block_myers_distance_u8_into(mut guard64, x, y) {
		assert false
	} else {
		assert errors.code_of(err) == err_scratch_too_small
		errors.destroy_error(err)
	}
	assert guard64[0] == 111 && guard64[1] == 222

	if _ := block_myers_within_u8_into(mut guard64, x, y, -1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	assert guard64[0] == 111 && guard64[1] == 222

	if _ := wfa_distance_u8_into(mut guard_i, x, y) {
		assert false
	} else {
		assert errors.code_of(err) == err_scratch_too_small
		errors.destroy_error(err)
	}
	assert guard_i[0] == 777 && guard_i[1] == 888

	if _ := wfa_within_u8_into(mut guard_i, x, y, -1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	assert guard_i[0] == 777 && guard_i[1] == 888

	// Verify BOTH dst and scratch remain untouched on err_scratch_too_small AND err_output_too_small.
	for i := 0; i < h_o.len; i++ {
		h_o[i] = EditOp{
			kind:  .substitute
			a_idx: 42
			b_idx: 43
		}
	}
	if _ := hirschberg_script_u8_into(mut h_o, mut guard_i, x, y) {
		assert false
	} else {
		assert errors.code_of(err) == err_scratch_too_small
		errors.destroy_error(err)
	}
	assert guard_i[0] == 777 && guard_i[1] == 888
	assert h_o[0].kind == .substitute && h_o[0].a_idx == 42 && h_o[0].b_idx == 43

	for i := 0; i < h_s.len; i++ {
		h_s[i] = 31337
	}
	if _ := hirschberg_script_u8_into(mut guard_op, mut h_s, x, y) {
		assert false
	} else {
		assert errors.code_of(err) == err_output_too_small
		errors.destroy_error(err)
	}
	assert guard_op[0].kind == .delete && guard_op[0].a_idx == 9 && guard_op[0].b_idx == 8
	for i := 0; i < h_s.len; i++ {
		assert h_s[i] == 31337
	}

	// Overflow guards on sizing helpers (including PEQ byte-size boundary).
	if _ := block_myers_scratch_len(-1, 10) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	peq_byte_overflow_len := (max_int / block_myers_peq_bytes_per_block + 1) * 64
	if _ := block_myers_scratch_len(peq_byte_overflow_len, peq_byte_overflow_len) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if _ := block_myers_scratch_len(max_int, max_int) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if _ := wfa_distance_scratch_len(max_int, max_int) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if _ := hirschberg_scratch_len(max_int, max_int) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if _ := hirschberg_output_len(max_int, 1) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
}

fn test_edit_boundary_sizes_and_max_k_all_engines() ! {
	// WFA scratch sizing must be globally monotone across odd/even parity and asymmetric lengths.
	mono_lens := [0, 1, 2, 10, 16, 63, 64, 65, 100]!
	mono_ks := [0, 1, 2, 5, 63, 64, 65, max_int]!
	for a2 in mono_lens {
		for b2 in mono_lens {
			d2 := wfa_distance_scratch_len(a2, b2)!
			for a1 in mono_lens {
				if a1 > a2 {
					continue
				}
				for b1 in mono_lens {
					if b1 > b2 {
						continue
					}
					assert wfa_distance_scratch_len(a1, b1)! <= d2
					for k in mono_ks {
						assert wfa_within_scratch_len(a1, b1, k)! <= wfa_within_scratch_len(a2,
							b2, k)!
					}
				}
			}
		}
	}

	// Compute all fallible scratch/output lengths before allocating any slice (-gc none error safety).
	dp_len := distance_scratch_len(65, 65)!
	wfa_len := wfa_distance_scratch_len(65, 65)!
	bm_len := block_myers_scratch_len(65, 65)!
	h_slen := hirschberg_scratch_len(65, 65)!
	h_olen := hirschberg_output_len(65, 65)!

	sizes := [0, 1, 63, 64, 65]!
	ks := [0, 1, 2, 3, 4, 63, 64, 65, max_int]!
	mut dp_s := []int{len: dp_len}
	mut wfa_s := []int{len: wfa_len}
	mut bm_s := []u64{len: bm_len}
	mut h_s := []int{len: h_slen}
	mut h_o := []EditOp{len: h_olen}
	mut a_buf := []u8{len: 65}
	mut b_buf := []u8{len: 65}
	mut a32_buf := []u32{len: 65}
	mut b32_buf := []u32{len: 65}
	defer {
		unsafe {
			dp_s.free()
			wfa_s.free()
			bm_s.free()
			h_s.free()
			h_o.free()
			a_buf.free()
			b_buf.free()
			a32_buf.free()
			b32_buf.free()
		}
	}

	for mode in [0, 1]! {
		for la in sizes {
			for lb in sizes {
				for i := 0; i < la; i++ {
					a_buf[i] = u8(`a` + (i % 7))
					a32_buf[i] = u32(a_buf[i]) + u32(0x1000)
				}
				if mode == 0 {
					// Low-divergence with boundary edits at 0, 63, 64.
					for i := 0; i < lb; i++ {
						b_buf[i] = u8(`a` + (i % 7))
						b32_buf[i] = u32(b_buf[i]) + u32(0x1000)
					}
					if lb > 0 {
						b_buf[0] = u8(`X`)
						b32_buf[0] = u32(`X`)
					}
					if lb >= 64 {
						b_buf[63] = u8(`Y`)
						b32_buf[63] = u32(`Y`)
					}
					if lb >= 65 {
						b_buf[64] = u8(`Z`)
						b32_buf[64] = u32(`Z`)
					}
				} else {
					// High-divergence disjoint alphabet exercising large k thresholds (63, 64, 65, max_int).
					for i := 0; i < lb; i++ {
						b_buf[i] = u8(`n` + (i % 7))
						b32_buf[i] = u32(b_buf[i]) + u32(0x2000)
					}
				}
				sa := unsafe { a_buf[0..la] }
				sb := unsafe { b_buf[0..lb] }
				sa32 := unsafe { a32_buf[0..la] }
				sb32 := unsafe { b32_buf[0..lb] }

				exp := distance_u8_into(mut dp_s, sa, sb)!
				assert distance_u32_into(mut dp_s, sa32, sb32)! == exp
				assert wfa_distance_u8_into(mut wfa_s, sa, sb)! == exp
				assert block_myers_distance_u8_into(mut bm_s, sa, sb)! == exp
				hr := hirschberg_script_u8_into(mut h_o, mut h_s, sa, sb)!
				assert hr.distance == exp
				if la <= 64 {
					assert myers_distance_u8(sa, sb)! == exp
					assert myers_distance_u32(sa32, sb32)! == exp
				}

				for k in ks {
					want_in := exp <= k
					want_d := if want_in { exp } else { 0 }
					w_dp := within_u8_into(mut dp_s, sa, sb, k)!
					assert w_dp.within == want_in && w_dp.distance == want_d
					w_dp32 := within_u32_into(mut dp_s, sa32, sb32, k)!
					assert w_dp32.within == want_in && w_dp32.distance == want_d
					w_wf := wfa_within_u8_into(mut wfa_s, sa, sb, k)!
					assert w_wf.within == want_in && w_wf.distance == want_d
					w_bm := block_myers_within_u8_into(mut bm_s, sa, sb, k)!
					assert w_bm.within == want_in && w_bm.distance == want_d
					if la <= 64 {
						w_my := myers_within_u8(sa, sb, k)!
						assert w_my.within == want_in && w_my.distance == want_d
					}
				}
			}
		}
	}
}
