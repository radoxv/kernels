// Multi-word Block Myers bit-vector Levenshtein distance (m > 64) with proved
// active-band pruning for threshold-bounded queries over caller-supplied []u64 scratch.
// Zero heap allocations on hot path (-gc none safe).
module edit

import base.errors

const block_myers_words_per_block = 259
const block_myers_peq_bytes_per_block = 256 * int(sizeof(u64))
const block_myers_bit63 = u64(1) << 63

@[inline]
fn myers_block_step(eq u64, pv_in u64, mv_in u64, hp_in u64, hn_in u64, high_bit u64) (u64, u64, u64, u64, int) {
	xv := eq | mv_in
	// Injecting hn_in (carry-in from bit 63 of the previous block's Mh) into bit 0
	// of eq_h propagates the exact Myers D0 addition carry across word boundaries.
	eq_h := eq | hn_in
	xh := (((eq_h & pv_in) + pv_in) ^ pv_in) | eq_h
	mut ph := mv_in | ~(xh | pv_in)
	mut mh := pv_in & xh

	mut delta := 0
	if (ph & high_bit) != 0 {
		delta = 1
	} else if (mh & high_bit) != 0 {
		delta = -1
	}

	hp_out := ph >> 63
	hn_out := mh >> 63

	ph = (ph << 1) | hp_in
	mh = (mh << 1) | hn_in

	pv_out := mh | ~(xv | ph)
	mv_out := ph & xv
	return pv_out, mv_out, hp_out, hn_out, delta
}

// block_myers_scratch_len returns the required []u64 scratch length for
// block_myers_distance_u8_into and block_myers_within_u8_into on inputs of lengths a_len and b_len.
pub fn block_myers_scratch_len(a_len int, b_len int) !int {
	if a_len < 0 || b_len < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative input length')
	}
	min_len := if a_len < b_len { a_len } else { b_len }
	if min_len == 0 {
		return 0
	}
	blocks := (min_len - 1) / 64 + 1
	// Guard both element count (blocks * 259) and vmemset byte count (blocks * 256 * sizeof(u64)).
	if blocks > max_int / block_myers_words_per_block
		|| blocks > max_int / block_myers_peq_bytes_per_block {
		return errors.new_literal(err_overflow, .invalid_input, 'block myers scratch overflow')
	}
	return blocks * block_myers_words_per_block
}

@[inline]
fn block_band_exceeds_limit(sc_above int, sc_last int, w int, k_eff int) bool {
	// Proved Lipschitz-1 lower bound: every row r in block of width w satisfies
	// 2 * D[r, col] >= sc_above + sc_last - w. Strict > 2 * k_eff iff
	// (sc_above + sc_last - w - 1) / 2 >= k_eff, computed in u64 without signed overflow.
	sum := u64(sc_above) + u64(sc_last)
	wu := u64(w)
	return sum > wu && ((sum - wu - u64(1)) >> 1) >= u64(k_eff)
}

fn block_myers_full_u8(mut scratch []u64, short []u8, long []u8) int {
	sm := short.len
	ln := long.len
	blocks := (sm - 1) / 64 + 1
	last_bits := ((sm - 1) & 63) + 1
	last_high_bit := u64(1) << u64(last_bits - 1)

	peq_off := 3 * blocks
	peq_words := 256 * blocks
	unsafe {
		vmemset(&scratch[peq_off], 0, peq_words * int(sizeof(u64)))
	}
	for i := 0; i < sm; i++ {
		scratch[peq_off + int(short[i]) * blocks + (i >> 6)] |= u64(1) << u64(i & 63)
	}

	for b := 0; b < blocks; b++ {
		scratch[b] = ~u64(0)
		scratch[blocks + b] = u64(0)
	}
	mut score := sm

	for j := 0; j < ln; j++ {
		base := peq_off + int(long[j]) * blocks
		mut hp := u64(1)
		mut hn := u64(0)
		for b := 0; b < blocks - 1; b++ {
			pv_o, mv_o, hp_o, hn_o, _ := myers_block_step(scratch[base + b], scratch[b],
				scratch[blocks + b], hp, hn, block_myers_bit63)
			scratch[b] = pv_o
			scratch[blocks + b] = mv_o
			hp = hp_o
			hn = hn_o
		}
		last_b := blocks - 1
		pv_l, mv_l, _, _, delta := myers_block_step(scratch[base + last_b], scratch[last_b],
			scratch[blocks + last_b], hp, hn, last_high_bit)
		scratch[last_b] = pv_l
		scratch[blocks + last_b] = mv_l
		score += delta
	}
	return score
}

// block_myers_banded_u8 evaluates exact unit-cost Levenshtein within k_eff (1 <= k_eff <= long.len)
// using active-band pruning [first_block..last_block] backed by the Lipschitz-1 lower bound:
// for any block b of width w with top boundary sc_above and bottom boundary sc_last,
// every row r in block b satisfies 2 * D[r, col] >= sc_above + sc_last - w.
fn block_myers_banded_u8(mut scratch []u64, short []u8, long []u8, k_eff int) WithinOutcome {
	sm := short.len
	ln := long.len
	blocks := (sm - 1) / 64 + 1
	last_bits := ((sm - 1) & 63) + 1
	last_high_bit := u64(1) << u64(last_bits - 1)

	peq_off := 3 * blocks
	peq_words := 256 * blocks
	unsafe {
		vmemset(&scratch[peq_off], 0, peq_words * int(sizeof(u64)))
	}
	for i := 0; i < sm; i++ {
		scratch[peq_off + int(short[i]) * blocks + (i >> 6)] |= u64(1) << u64(i & 63)
	}

	mut first_block := 0
	mut last_block := (k_eff - 1) / 64
	if last_block >= blocks {
		last_block = blocks - 1
	}
	for b := 0; b <= last_block; b++ {
		scratch[b] = ~u64(0)
		scratch[blocks + b] = u64(0)
		end_row := if b == blocks - 1 { sm } else { (b + 1) * 64 }
		scratch[2 * blocks + b] = u64(end_row)
	}

	mut top_score := 0

	for j := 0; j < ln; j++ {
		top_score++
		base := peq_off + int(long[j]) * blocks
		mut hp := u64(1)
		mut hn := u64(0)
		prev_last_score := int(scratch[2 * blocks + last_block])

		for b := first_block; b <= last_block; b++ {
			hb := if b == blocks - 1 { last_high_bit } else { block_myers_bit63 }
			pv_o, mv_o, hp_o, hn_o, delta := myers_block_step(scratch[base + b], scratch[b],
				scratch[blocks + b], hp, hn, hb)
			scratch[b] = pv_o
			scratch[blocks + b] = mv_o
			scratch[2 * blocks + b] = u64(int(scratch[2 * blocks + b]) + delta)
			hp = hp_o
			hn = hn_o
		}

		// Activate next block when previous bottom score <= k_eff (exact boundary condition).
		if prev_last_score <= k_eff && last_block + 1 < blocks {
			last_block++
			b_new := last_block
			w_new := if b_new == blocks - 1 { last_bits } else { 64 }
			hb_new := if b_new == blocks - 1 { last_high_bit } else { block_myers_bit63 }
			pv_n, mv_n, _, _, delta_n := myers_block_step(scratch[base + b_new], ~u64(0),
				u64(0), hp, hn, hb_new)
			scratch[b_new] = pv_n
			scratch[blocks + b_new] = mv_n
			scratch[2 * blocks + b_new] = u64(prev_last_score + w_new + delta_n)
		}

		// Shrink bottom of active band while all rows in last_block are proved > k_eff.
		for last_block >= first_block {
			w_last := if last_block == blocks - 1 { last_bits } else { 64 }
			sc_last := int(scratch[2 * blocks + last_block])
			sc_above := if last_block == first_block {
				top_score
			} else {
				int(scratch[2 * blocks + last_block - 1])
			}
			if block_band_exceeds_limit(sc_above, sc_last, w_last, k_eff) {
				last_block--
			} else {
				break
			}
		}
		if last_block < first_block {
			return WithinOutcome{
				within:   false
				distance: 0
			}
		}

		// Shrink top of active band once top_score > k_eff and all rows in first_block are proved > k_eff.
		for first_block <= last_block && top_score > k_eff {
			w_first := if first_block == blocks - 1 { last_bits } else { 64 }
			sc_first := int(scratch[2 * blocks + first_block])
			if block_band_exceeds_limit(top_score, sc_first, w_first, k_eff) {
				top_score = sc_first
				first_block++
			} else {
				break
			}
		}
		if first_block > last_block {
			return WithinOutcome{
				within:   false
				distance: 0
			}
		}

		rem := ln - 1 - j
		if last_block == blocks - 1 {
			sc_end := int(scratch[2 * blocks + blocks - 1])
			if sc_end > k_eff && sc_end - k_eff > rem {
				return WithinOutcome{
					within:   false
					distance: 0
				}
			}
		} else {
			r_end := (last_block + 1) * 64
			if sm - r_end > rem && (sm - r_end) - rem > k_eff {
				return WithinOutcome{
					within:   false
					distance: 0
				}
			}
		}
	}

	if last_block < blocks - 1 {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	final_score := int(scratch[2 * blocks + blocks - 1])
	if final_score <= k_eff {
		return WithinOutcome{
			within:   true
			distance: final_score
		}
	}
	return WithinOutcome{
		within:   false
		distance: 0
	}
}

// block_myers_distance_u8_into computes the exact unit-cost Levenshtein distance for arbitrary
// lengths (including > 64 symbols) using affix trimming and multi-word Block Myers over
// caller-provided []u64 scratch (0 heap allocations). On error, scratch is left unchanged.
pub fn block_myers_distance_u8_into(mut scratch []u64, a []u8, b []u8) !int {
	p, tm, tn := trim_affixes_u8(a, b)
	if tm == 0 {
		return tn
	}
	if tn == 0 {
		return tm
	}
	sm := if tm < tn { tm } else { tn }
	req := block_myers_scratch_len(sm, sm)!
	if scratch.len < req {
		return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
	}
	ta := unsafe { a[p..p + tm] }
	tb := unsafe { b[p..p + tn] }
	if tm <= tn {
		return block_myers_full_u8(mut scratch, ta, tb)
	}
	return block_myers_full_u8(mut scratch, tb, ta)
}

// block_myers_within_u8_into determines whether the exact unit-cost Levenshtein distance
// between a and b is at most max_dist using affix trimming and active-band multi-word
// Block Myers over caller-provided []u64 scratch (0 heap allocations).
// Exceeding max_dist returns WithinOutcome{ within: false, distance: 0 }, not an error.
// On error, scratch is left completely unchanged.
pub fn block_myers_within_u8_into(mut scratch []u64, a []u8, b []u8, max_dist int) !WithinOutcome {
	if max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative max_dist')
	}
	if abs_diff_int(a.len, b.len) > max_dist {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	p, tm, tn := trim_affixes_u8(a, b)
	if tm == 0 {
		if tn <= max_dist {
			return WithinOutcome{
				within:   true
				distance: tn
			}
		}
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	if tn == 0 {
		if tm <= max_dist {
			return WithinOutcome{
				within:   true
				distance: tm
			}
		}
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	if max_dist == 0 {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	sm := if tm < tn { tm } else { tn }
	ln := if tm > tn { tm } else { tn }
	req := block_myers_scratch_len(sm, ln)!
	if scratch.len < req {
		return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
	}
	k_eff := if max_dist > ln { ln } else { max_dist }
	ta := unsafe { a[p..p + tm] }
	tb := unsafe { b[p..p + tn] }
	if tm <= tn {
		return block_myers_banded_u8(mut scratch, ta, tb, k_eff)
	}
	return block_myers_banded_u8(mut scratch, tb, ta, k_eff)
}
