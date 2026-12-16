// Exact unit-cost Wavefront Alignment (WFA / Ukkonen-Myers greedy diagonal) with
// diamond-pruned O(k) caller-provided scratch buffer and 8-byte SWAR match extension.
// Zero heap allocations (-gc none safe); error-atomic on undersized scratch.
module edit

import base.errors

@[inline]
fn wfa_core_scratch_req(sm int, ln int, k_eff int) int {
	delta := ln - sm
	half := (k_eff - delta) / 2
	return delta + 2 * half + 1
}

// wfa_within_scratch_len returns the globally monotone maximum scratch slice length (in ints)
// required by wfa_within_u8_into for inputs up to lengths a_len and b_len with threshold up to max_dist.
pub fn wfa_within_scratch_len(a_len int, b_len int, max_dist int) !int {
	if a_len < 0 || b_len < 0 || max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative length or max_dist')
	}
	if a_len == 0 || b_len == 0 || max_dist == 0 {
		return 0
	}
	ln := if a_len > b_len { a_len } else { b_len }
	if ln == max_int {
		return errors.new_literal(err_overflow, .invalid_input, 'wfa scratch overflow')
	}
	k_eff := if max_dist > ln { ln } else { max_dist }
	return k_eff + 1
}

// wfa_distance_scratch_len returns the monotone maximum scratch slice length (in ints)
// required by wfa_distance_u8_into for inputs up to lengths a_len and b_len.
pub fn wfa_distance_scratch_len(a_len int, b_len int) !int {
	if a_len < 0 || b_len < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative input length')
	}
	ln := if a_len > b_len { a_len } else { b_len }
	return wfa_within_scratch_len(a_len, b_len, ln)
}

// wfa_core_u8 executes exact unit-cost WFA on non-empty slices with 1 <= short.len <= long.len,
// delta = long.len - short.len <= k_eff <= long.len, and scratch.len >= delta + 2*half + 1.
// Diagonal k = j - i is stored at scratch[k + half] and updated in-place via rolling scalars.
fn wfa_core_u8(mut scratch []int, short []u8, long []u8, k_eff int) WithinOutcome {
	sm := short.len
	ln := long.len
	delta := ln - sm
	half := (k_eff - delta) / 2
	offset := half

	// Score s = 0 on diagonal k = 0.
	i0 := extend_match_u8(short, long, 0, 0)
	if delta == 0 && i0 == sm {
		return WithinOutcome{
			within:   true
			distance: 0
		}
	}
	scratch[offset] = i0
	mut prev_lo := 0
	mut prev_hi := 0

	for s := 1; s <= k_eff; s++ {
		rem := k_eff - s
		lo_k := if -s > delta - rem { -s } else { delta - rem }
		hi_k := if s < delta + rem { s } else { delta + rem }

		mut left_old := if lo_k - 1 >= prev_lo && lo_k - 1 <= prev_hi {
			scratch[lo_k - 1 + offset]
		} else {
			-1
		}
		mut mid_old := if lo_k >= prev_lo && lo_k <= prev_hi {
			scratch[lo_k + offset]
		} else {
			-1
		}

		for k := lo_k; k <= hi_k; k++ {
			right_old := if k + 1 >= prev_lo && k + 1 <= prev_hi {
				scratch[k + 1 + offset]
			} else {
				-1
			}

			mut best_i := -1
			// Substitution on diagonal k: (mid_old, mid_old + k) -> (mid_old + 1, mid_old + k + 1).
			if mid_old >= 0 && mid_old < sm && mid_old + k < ln {
				best_i = mid_old + 1
			}
			// Insertion into short (advance j) from diagonal k - 1 -> k: (left_old, left_old + k).
			if left_old >= 0 && left_old + k <= ln && left_old > best_i {
				best_i = left_old
			}
			// Deletion from short (advance i) from diagonal k + 1 -> k: (right_old + 1, right_old + k + 1).
			if right_old >= 0 && right_old < sm && right_old + 1 > best_i {
				best_i = right_old + 1
			}

			if best_i >= 0 {
				best_i = extend_match_u8(short, long, best_i, best_i + k)
				if k == delta && best_i == sm {
					return WithinOutcome{
						within:   true
						distance: s
					}
				}
			}
			scratch[k + offset] = best_i
			left_old = mid_old
			mid_old = right_old
		}
		prev_lo = lo_k
		prev_hi = hi_k
	}

	return WithinOutcome{
		within:   false
		distance: 0
	}
}

// wfa_within_u8_into checks whether the exact unit-cost Levenshtein distance between a and b
// is at most max_dist using bounded-memory diamond-pruned Wavefront Alignment (0 heap allocs).
// Exceeding max_dist returns WithinOutcome{ within: false, distance: 0 }, not an error.
// On error (err_invalid_limit, err_scratch_too_small, err_overflow), scratch is left unchanged.
pub fn wfa_within_u8_into(mut scratch []int, a []u8, b []u8, max_dist int) !WithinOutcome {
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
	if ln == max_int {
		return errors.new_literal(err_overflow, .invalid_input, 'input length overflow')
	}
	k_eff := if max_dist > ln { ln } else { max_dist }
	req := wfa_core_scratch_req(sm, ln, k_eff)
	if scratch.len < req {
		return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
	}
	ta := unsafe { a[p..p + tm] }
	tb := unsafe { b[p..p + tn] }
	if tm <= tn {
		return wfa_core_u8(mut scratch, ta, tb, k_eff)
	}
	return wfa_core_u8(mut scratch, tb, ta, k_eff)
}

// wfa_distance_u8_into computes the exact unit-cost Levenshtein distance between a and b
// using diamond-pruned Wavefront Alignment over caller-supplied scratch (0 heap allocations).
// Excels on long low-divergence sequences. On error, scratch is left completely unchanged.
pub fn wfa_distance_u8_into(mut scratch []int, a []u8, b []u8) !int {
	p, tm, tn := trim_affixes_u8(a, b)
	if tm == 0 {
		return tn
	}
	if tn == 0 {
		return tm
	}
	sm := if tm < tn { tm } else { tn }
	ln := if tm > tn { tm } else { tn }
	if ln == max_int {
		return errors.new_literal(err_overflow, .invalid_input, 'input length overflow')
	}
	req := wfa_core_scratch_req(sm, ln, ln)
	if scratch.len < req {
		return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
	}
	ta := unsafe { a[p..p + tm] }
	tb := unsafe { b[p..p + tn] }
	res := if tm <= tn {
		wfa_core_u8(mut scratch, ta, tb, ln)
	} else {
		wfa_core_u8(mut scratch, tb, ta, ln)
	}
	return res.distance
}
