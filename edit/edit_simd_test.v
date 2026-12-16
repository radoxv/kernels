module edit

import base.errors
import kernels.cpu

fn simd_test_lcg(s u64) u64 {
	return s * u64(6364136223846793005) + u64(1442695040888963407)
}

// Independent full 2-row Wagner-Fischer DP oracle (no Myers bit-vectors, no trimming).
fn simd_oracle_dp_u8(a []u8, b []u8) int {
	m := a.len
	n := b.len
	if m == 0 {
		return n
	}
	if n == 0 {
		return m
	}
	mut prev := []int{len: n + 1}
	mut curr := []int{len: n + 1}
	defer {
		unsafe {
			prev.free()
			curr.free()
		}
	}
	for j := 0; j <= n; j++ {
		prev[j] = j
	}
	for i := 1; i <= m; i++ {
		curr[0] = i
		for j := 1; j <= n; j++ {
			cost := if a[i - 1] == b[j - 1] { 0 } else { 1 }
			mut best := prev[j - 1] + cost
			if prev[j] + 1 < best {
				best = prev[j] + 1
			}
			if curr[j - 1] + 1 < best {
				best = curr[j - 1] + 1
			}
			curr[j] = best
		}
		for j := 0; j <= n; j++ {
			prev[j] = curr[j]
		}
	}
	return prev[n]
}

fn check_shared_batch_case(plen int, bs int, tier_masks [3]u64, tier_allow [3]bool, rng_in u64) !u64 {
	mut rng := rng_in
	mut pbuf := []u8{len: plen}
	mut texts := [][]u8{len: bs}
	mut oracle_d := []int{len: bs}
	mut got_d := []int{len: bs}
	mut oracle_w := []WithinOutcome{len: bs}
	mut got_w := []WithinOutcome{len: bs}
	defer {
		for i := 0; i < bs; i++ {
			unsafe { texts[i].free() }
		}
		texts.clear()
		unsafe {
			pbuf.free()
			texts.free()
			oracle_d.free()
			got_d.free()
			oracle_w.free()
			got_w.free()
		}
	}
	for i := 0; i < plen; i++ {
		rng = simd_test_lcg(rng)
		pbuf[i] = u8(`a` + int((rng >> 32) % 8))
	}
	pat := compile_myers_u8(pbuf)!
	for i := 0; i < bs; i++ {
		tlen := if i % 7 == 0 {
			0
		} else if i % 5 == 0 {
			plen
		} else {
			1 + ((i * 23 + plen) % 109)
		}
		mut tb := []u8{len: tlen}
		for j := 0; j < tlen; j++ {
			rng = simd_test_lcg(rng)
			tb[j] = u8(`a` + int((rng >> 32) % 8))
		}
		texts[i] = tb
	}

	for i := 0; i < bs; i++ {
		d := simd_oracle_dp_u8(pbuf, texts[i])
		oracle_d[i] = d
		oracle_w[i] = if d <= 10 {
			WithinOutcome{
				within:   true
				distance: d
			}
		} else {
			WithinOutcome{
				within:   false
				distance: 0
			}
		}
		assert oracle_d[i] == pat.distance(texts[i])!
		assert oracle_w[i] == pat.within(texts[i], 10)!
	}

	for t := 0; t < 3; t++ {
		for i := 0; i < bs; i++ {
			got_d[i] = -999
			got_w[i] = WithinOutcome{
				within:   true
				distance: -999
			}
		}
		pat.distance_batch_with_mask(mut got_d, texts, tier_masks[t], tier_allow[t])!
		pat.within_batch_with_mask(mut got_w, texts, 10, tier_masks[t], tier_allow[t])!
		for i := 0; i < bs; i++ {
			assert got_d[i] == oracle_d[i]
			assert got_w[i] == oracle_w[i]
		}
	}
	return rng
}

fn check_indep_batch_case(bs int, tier_masks [3]u64, tier_allow [3]bool, rng_in u64) !u64 {
	mut rng := rng_in
	mut pats := [][]u8{len: bs}
	mut texts := [][]u8{len: bs}
	mut oracle_d := []int{len: bs}
	mut got_d := []int{len: bs}
	mut oracle_w := []WithinOutcome{len: bs}
	mut got_w := []WithinOutcome{len: bs}
	defer {
		for i := 0; i < bs; i++ {
			unsafe {
				pats[i].free()
				texts[i].free()
			}
		}
		pats.clear()
		texts.clear()
		unsafe {
			pats.free()
			texts.free()
			oracle_d.free()
			got_d.free()
			oracle_w.free()
			got_w.free()
		}
	}
	for i := 0; i < bs; i++ {
		plen := if i % 9 == 0 {
			0
		} else if i % 6 == 0 {
			64
		} else {
			1 + ((i * 17) % 64)
		}
		tlen := if i % 8 == 0 {
			0
		} else if i % 5 == 0 {
			plen
		} else {
			1 + ((i * 31) % 113)
		}
		mut pb := []u8{len: plen}
		mut tb := []u8{len: tlen}
		for j := 0; j < plen; j++ {
			rng = simd_test_lcg(rng)
			pb[j] = u8(`a` + int((rng >> 32) % 6))
		}
		for j := 0; j < tlen; j++ {
			rng = simd_test_lcg(rng)
			tb[j] = u8(`a` + int((rng >> 32) % 6))
		}
		if i % 3 == 0 && plen >= 4 && tlen >= 4 {
			tb[0] = pb[0]
			tb[1] = pb[1]
			tb[tlen - 1] = pb[plen - 1]
		}
		pats[i] = pb
		texts[i] = tb
	}

	for i := 0; i < bs; i++ {
		d := simd_oracle_dp_u8(pats[i], texts[i])
		oracle_d[i] = d
		oracle_w[i] = if d <= 14 {
			WithinOutcome{
				within:   true
				distance: d
			}
		} else {
			WithinOutcome{
				within:   false
				distance: 0
			}
		}
		assert oracle_d[i] == myers_distance_u8(pats[i], texts[i])!
		assert oracle_w[i] == myers_within_u8(pats[i], texts[i], 14)!
	}

	for t := 0; t < 3; t++ {
		for i := 0; i < bs; i++ {
			got_d[i] = -999
			got_w[i] = WithinOutcome{
				within:   true
				distance: -999
			}
		}
		pairs_distance_batch_with_mask(mut got_d, pats, texts, tier_masks[t], tier_allow[t])!
		pairs_within_batch_with_mask(mut got_w, pats, texts, 14, tier_masks[t], tier_allow[t])!
		for i := 0; i < bs; i++ {
			assert got_d[i] == oracle_d[i]
			assert got_w[i] == oracle_w[i]
		}
	}
	return rng
}

fn test_simd_myers_shared_pattern_tiers_bit_exact() ! {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	// Exercise pattern lengths 0, 1, 17, 63, and 64 (bit 63!).
	pat_lens := [0, 1, 17, 63, 64]!
	batch_sizes := [0, 1, 2, 3, 4, 5, 7, 8, 9, 19, 65]!
	mut rng := u64(0x51a0ed1700001234)

	for plen in pat_lens {
		for bs in batch_sizes {
			rng = check_shared_batch_case(plen, bs, tier_masks, tier_allow, rng)!
		}
	}
}

fn test_simd_myers_independent_pairs_tiers_bit_exact() ! {
	host_mask := cpu.host_dispatch_mask()
	simd_ok := cpu.simd_compiled()
	tier_masks := [u64(0), u64(0), host_mask]!
	tier_allow := [false, simd_ok, simd_ok]!

	batch_sizes := [0, 1, 2, 3, 4, 5, 7, 8, 9, 33]!
	mut rng := u64(0x9988776655443322)

	for bs in batch_sizes {
		rng = check_indep_batch_case(bs, tier_masks, tier_allow, rng)!
	}
}

fn test_simd_myers_batch_errors_atomic() ! {
	p_bytes := [u8(`a`), `b`, `c`]
	t0 := [u8(`a`), `b`, `c`]
	t1 := [u8(`a`), `x`, `c`]
	p65 := []u8{len: 65, init: u8(`z`)}
	mut texts2 := [][]u8{len: 2}
	texts2[0] = t0
	texts2[1] = t1
	mut pats_bad := [][]u8{len: 2}
	pats_bad[0] = p_bytes
	pats_bad[1] = p65
	mut pats1 := [][]u8{len: 1}
	pats1[0] = p_bytes
	mut guard := [777, 888]
	mut guard_w := [WithinOutcome{
		within:   true
		distance: 99
	}, WithinOutcome{
		within:   true
		distance: 88
	}]
	mut small_out := [555]
	defer {
		unsafe {
			p_bytes.free()
			t0.free()
			t1.free()
			p65.free()
			texts2.free()
			pats_bad.free()
			pats1.free()
			guard.free()
			guard_w.free()
			small_out.free()
		}
	}

	uninit := MyersPatternU8{}
	if _ := uninit.distance_batch_into(mut guard, texts2) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	assert guard[0] == 777 && guard[1] == 888

	pat := compile_myers_u8(p_bytes)!
	if _ := pat.distance_batch_into(mut small_out, texts2) {
		assert false
	} else {
		assert errors.code_of(err) == err_output_too_small
		errors.destroy_error(err)
	}
	assert small_out[0] == 555

	if _ := pat.within_batch_into(mut guard_w, texts2, -1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_limit
		errors.destroy_error(err)
	}
	assert guard_w[0].distance == 99 && guard_w[1].distance == 88

	if _ := myers_distance_u8_batch_into(mut guard, pats1, texts2) {
		assert false
	} else {
		assert errors.code_of(err) == err_length_mismatch
		errors.destroy_error(err)
	}
	assert guard[0] == 777 && guard[1] == 888

	// Second pattern is 65 bytes: preflight rejects before touching guard[0]!
	if _ := myers_distance_u8_batch_into(mut guard, pats_bad, texts2) {
		assert false
	} else {
		assert errors.code_of(err) == err_pattern_too_long
		errors.destroy_error(err)
	}
	assert guard[0] == 777 && guard[1] == 888

	if _ := myers_within_u8_batch_into(mut guard_w, pats_bad, texts2, 5) {
		assert false
	} else {
		assert errors.code_of(err) == err_pattern_too_long
		errors.destroy_error(err)
	}
	assert guard_w[0].distance == 99 && guard_w[1].distance == 88
}
