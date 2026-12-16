// Exact tiny-threshold specialization (k <= 3) for unit-cost Levenshtein distance
// integrated into within_u8_into and within_u32_into:
// - k == 1: O(1) post-affix-trim check (distance == 1 iff tm == 1 && tn == 1).
// - k == 2: mbleven 1..3 dominating models with 8-byte SWAR match extension.
// - k == 3: stack-only [4]int diamond-pruned wavefront (<= 7 match extensions).
// Zero heap allocations (-gc none safe).
module edit

import math.bits as mbits

const mb_op_r = u8(0)
const mb_op_i = u8(1)
const mb_op_d = u8(2)

@[inline]
fn extend_match_u8(short []u8, long []u8, i_in int, j_in int) int {
	mut i := i_in
	mut j := j_in
	sm := short.len
	ln := long.len
	for sm - i >= 8 && ln - j >= 8 {
		mut wa := u64(0)
		mut wb := u64(0)
		unsafe {
			vmemcpy(&wa, &u8(short.data) + i, 8)
			vmemcpy(&wb, &u8(long.data) + j, 8)
		}
		diff := wa ^ wb
		if diff == 0 {
			i += 8
			j += 8
			continue
		}
		$if little_endian {
			return i + mbits.trailing_zeros_64(diff) / 8
		} $else {
			return i + mbits.leading_zeros_64(diff) / 8
		}
	}
	for i < sm && j < ln && short[i] == long[j] {
		i++
		j++
	}
	return i
}

@[inline]
fn extend_match_u32(short []u32, long []u32, i_in int, j_in int) int {
	mut i := i_in
	mut j := j_in
	sm := short.len
	ln := long.len
	for i < sm && j < ln && short[i] == long[j] {
		i++
		j++
	}
	return i
}

// On non-empty affix-trimmed slices, short[0] != long[0], so op0 always applies at (0, 0).
@[inline]
fn mbleven_eval2_u8(short []u8, long []u8, op0 u8, op1 u8, best int) int {
	sm := short.len
	ln := long.len
	mut i := 0
	mut j := 0
	mut cost := 1
	if cost >= best {
		return best
	}
	if op0 == mb_op_r {
		i = 1
		j = 1
	} else if op0 == mb_op_i {
		j = 1
	} else {
		i = 1
	}

	ni1 := extend_match_u8(short, long, i, j)
	j += ni1 - i
	i = ni1
	if i == sm && j == ln {
		return cost
	}
	cost++
	if cost >= best {
		return best
	}
	if op1 == mb_op_r {
		if i < sm && j < ln {
			i++
			j++
		} else {
			return best
		}
	} else if op1 == mb_op_i {
		if j < ln {
			j++
		} else {
			return best
		}
	} else {
		if i < sm {
			i++
		} else {
			return best
		}
	}

	ni2 := extend_match_u8(short, long, i, j)
	j += ni2 - i
	i = ni2
	if i == sm && j == ln {
		return cost
	}
	return best
}

@[inline]
fn mbleven_eval2_u32(short []u32, long []u32, op0 u8, op1 u8, best int) int {
	sm := short.len
	ln := long.len
	mut i := 0
	mut j := 0
	mut cost := 1
	if cost >= best {
		return best
	}
	if op0 == mb_op_r {
		i = 1
		j = 1
	} else if op0 == mb_op_i {
		j = 1
	} else {
		i = 1
	}

	ni1 := extend_match_u32(short, long, i, j)
	j += ni1 - i
	i = ni1
	if i == sm && j == ln {
		return cost
	}
	cost++
	if cost >= best {
		return best
	}
	if op1 == mb_op_r {
		if i < sm && j < ln {
			i++
			j++
		} else {
			return best
		}
	} else if op1 == mb_op_i {
		if j < ln {
			j++
		} else {
			return best
		}
	} else {
		if i < sm {
			i++
		} else {
			return best
		}
	}

	ni2 := extend_match_u32(short, long, i, j)
	j += ni2 - i
	i = ni2
	if i == sm && j == ln {
		return cost
	}
	return best
}

// small_within_trimmed_u8 solves exact unit-cost Levenshtein within k_eff (1 <= k_eff <= 3)
// on non-empty affix-trimmed byte slices with 1 <= short.len <= long.len and long.len - short.len <= k_eff.
fn small_within_trimmed_u8(short []u8, long []u8, k_eff int) WithinOutcome {
	sm := short.len
	ln := long.len
	if sm == 1 && ln == 1 {
		return WithinOutcome{
			within:   true
			distance: 1
		}
	}
	if k_eff == 1 {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}

	delta := ln - sm
	if k_eff == 2 {
		mut best := 3
		if delta == 0 {
			best = mbleven_eval2_u8(short, long, mb_op_r, mb_op_r, best)
			if best > 2 {
				best = mbleven_eval2_u8(short, long, mb_op_i, mb_op_d, best)
			}
			if best > 2 {
				best = mbleven_eval2_u8(short, long, mb_op_d, mb_op_i, best)
			}
		} else if delta == 1 {
			best = mbleven_eval2_u8(short, long, mb_op_i, mb_op_r, best)
			if best > 2 {
				best = mbleven_eval2_u8(short, long, mb_op_r, mb_op_i, best)
			}
		} else {
			best = mbleven_eval2_u8(short, long, mb_op_i, mb_op_i, best)
		}
		if best <= 2 {
			return WithinOutcome{
				within:   true
				distance: best
			}
		}
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}

	// k_eff == 3: stack-only 4-int diamond-pruned wavefront.
	half := (3 - delta) / 2
	offset := half
	mut v := [4]int{}
	v[offset] = 0
	mut prev_lo := 0
	mut prev_hi := 0

	for s := 1; s <= 3; s++ {
		rem := 3 - s
		lo_k := if -s > delta - rem { -s } else { delta - rem }
		hi_k := if s < delta + rem { s } else { delta + rem }

		mut left_old := if lo_k - 1 >= prev_lo && lo_k - 1 <= prev_hi {
			v[lo_k - 1 + offset]
		} else {
			-1
		}
		mut mid_old := if lo_k >= prev_lo && lo_k <= prev_hi { v[lo_k + offset] } else { -1 }

		for k := lo_k; k <= hi_k; k++ {
			right_old := if k + 1 >= prev_lo && k + 1 <= prev_hi {
				v[k + 1 + offset]
			} else {
				-1
			}
			mut best_i := -1
			if mid_old >= 0 && mid_old < sm && mid_old + k < ln {
				best_i = mid_old + 1
			}
			if left_old >= 0 && left_old + k <= ln && left_old > best_i {
				best_i = left_old
			}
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
			v[k + offset] = best_i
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

// small_within_trimmed_u32 solves exact unit-cost Levenshtein within k_eff (1 <= k_eff <= 3)
// on non-empty affix-trimmed u32 slices with 1 <= short.len <= long.len and long.len - short.len <= k_eff.
fn small_within_trimmed_u32(short []u32, long []u32, k_eff int) WithinOutcome {
	sm := short.len
	ln := long.len
	if sm == 1 && ln == 1 {
		return WithinOutcome{
			within:   true
			distance: 1
		}
	}
	if k_eff == 1 {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}

	delta := ln - sm
	if k_eff == 2 {
		mut best := 3
		if delta == 0 {
			best = mbleven_eval2_u32(short, long, mb_op_r, mb_op_r, best)
			if best > 2 {
				best = mbleven_eval2_u32(short, long, mb_op_i, mb_op_d, best)
			}
			if best > 2 {
				best = mbleven_eval2_u32(short, long, mb_op_d, mb_op_i, best)
			}
		} else if delta == 1 {
			best = mbleven_eval2_u32(short, long, mb_op_i, mb_op_r, best)
			if best > 2 {
				best = mbleven_eval2_u32(short, long, mb_op_r, mb_op_i, best)
			}
		} else {
			best = mbleven_eval2_u32(short, long, mb_op_i, mb_op_i, best)
		}
		if best <= 2 {
			return WithinOutcome{
				within:   true
				distance: best
			}
		}
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}

	// k_eff == 3: stack-only 4-int diamond-pruned wavefront.
	half := (3 - delta) / 2
	offset := half
	mut v := [4]int{}
	v[offset] = 0
	mut prev_lo := 0
	mut prev_hi := 0

	for s := 1; s <= 3; s++ {
		rem := 3 - s
		lo_k := if -s > delta - rem { -s } else { delta - rem }
		hi_k := if s < delta + rem { s } else { delta + rem }

		mut left_old := if lo_k - 1 >= prev_lo && lo_k - 1 <= prev_hi {
			v[lo_k - 1 + offset]
		} else {
			-1
		}
		mut mid_old := if lo_k >= prev_lo && lo_k <= prev_hi { v[lo_k + offset] } else { -1 }

		for k := lo_k; k <= hi_k; k++ {
			right_old := if k + 1 >= prev_lo && k + 1 <= prev_hi {
				v[k + 1 + offset]
			} else {
				-1
			}
			mut best_i := -1
			if mid_old >= 0 && mid_old < sm && mid_old + k < ln {
				best_i = mid_old + 1
			}
			if left_old >= 0 && left_old + k <= ln && left_old > best_i {
				best_i = left_old
			}
			if right_old >= 0 && right_old < sm && right_old + 1 > best_i {
				best_i = right_old + 1
			}
			if best_i >= 0 {
				best_i = extend_match_u32(short, long, best_i, best_i + k)
				if k == delta && best_i == sm {
					return WithinOutcome{
						within:   true
						distance: s
					}
				}
			}
			v[k + offset] = best_i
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
