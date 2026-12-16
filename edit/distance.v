// Module edit provides zero-allocation exact Levenshtein edit distance primitives
// over []u8 and []u32 symbol slices: prefix/suffix-trimmed Ukkonen banded DP
// (caller-supplied scratch buffer) and Myers 64-bit bit-vector search.
module edit

import base.errors

// Local stable error codes for module kernels.edit (20950..20999).
pub const err_invalid_limit = 20951
pub const err_scratch_too_small = 20952
pub const err_pattern_too_long = 20953
pub const err_uninitialized = 20954
pub const err_overflow = 20955
pub const err_output_too_small = 20956
pub const err_length_mismatch = 20957

// WithinOutcome represents the domain result of a threshold-bounded edit distance check.
// Exceeding max_dist is an ordinary outcome (within == false, distance == 0), not an error.
pub struct WithinOutcome {
pub:
	within   bool
	distance int
}

@[inline]
fn abs_diff_int(a int, b int) int {
	return if a >= b { a - b } else { b - a }
}

// distance_scratch_len returns the maximum scratch slice length (in ints) needed by
// distance_u8_into or distance_u32_into for inputs of lengths a_len and b_len.
pub fn distance_scratch_len(a_len int, b_len int) !int {
	if a_len < 0 || b_len < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative input length')
	}
	min_len := if a_len < b_len { a_len } else { b_len }
	if min_len == 0 {
		return 0
	}
	if min_len == max_int {
		return errors.new_literal(err_overflow, .invalid_input, 'scratch length overflow')
	}
	return min_len + 1
}

// within_scratch_len returns the maximum scratch slice length (in ints) needed by
// within_u8_into or within_u32_into for inputs of lengths a_len and b_len with threshold max_dist.
pub fn within_scratch_len(a_len int, b_len int, max_dist int) !int {
	if a_len < 0 || b_len < 0 || max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative length or max_dist')
	}
	if a_len == 0 || b_len == 0 || max_dist == 0 {
		return 0
	}
	min_len := if a_len < b_len { a_len } else { b_len }
	max_len := if a_len > b_len { a_len } else { b_len }
	if max_len - min_len > max_dist {
		return 0
	}
	bound := if max_dist < min_len { max_dist } else { min_len }
	if bound == max_int {
		return errors.new_literal(err_overflow, .invalid_input, 'scratch length overflow')
	}
	return bound + 1
}

fn trim_affixes_u8(a []u8, b []u8) (int, int, int) {
	mut p := 0
	min_len := if a.len < b.len { a.len } else { b.len }
	for p < min_len && a[p] == b[p] {
		p++
	}
	rem_a := a.len - p
	rem_b := b.len - p
	min_rem := if rem_a < rem_b { rem_a } else { rem_b }
	mut s := 0
	for s < min_rem && a[a.len - 1 - s] == b[b.len - 1 - s] {
		s++
	}
	return p, rem_a - s, rem_b - s
}

fn trim_affixes_u32(a []u32, b []u32) (int, int, int) {
	mut p := 0
	min_len := if a.len < b.len { a.len } else { b.len }
	for p < min_len && a[p] == b[p] {
		p++
	}
	rem_a := a.len - p
	rem_b := b.len - p
	min_rem := if rem_a < rem_b { rem_a } else { rem_b }
	mut s := 0
	for s < min_rem && a[a.len - 1 - s] == b[b.len - 1 - s] {
		s++
	}
	return p, rem_a - s, rem_b - s
}

fn full_dp_u8(mut scratch []int, short []u8, long []u8) int {
	sm := short.len
	ln := long.len
	for j := 0; j <= sm; j++ {
		scratch[j] = j
	}
	for i := 1; i <= ln; i++ {
		mut prev_diag := scratch[0]
		scratch[0] = i
		ci := long[i - 1]
		for j := 1; j <= sm; j++ {
			saved := scratch[j]
			mut best := if ci == short[j - 1] { prev_diag } else { prev_diag + 1 }
			del_cost := saved + 1
			if del_cost < best {
				best = del_cost
			}
			ins_cost := scratch[j - 1] + 1
			if ins_cost < best {
				best = ins_cost
			}
			scratch[j] = best
			prev_diag = saved
		}
	}
	return scratch[sm]
}

fn full_dp_u32(mut scratch []int, short []u32, long []u32) int {
	sm := short.len
	ln := long.len
	for j := 0; j <= sm; j++ {
		scratch[j] = j
	}
	for i := 1; i <= ln; i++ {
		mut prev_diag := scratch[0]
		scratch[0] = i
		ci := long[i - 1]
		for j := 1; j <= sm; j++ {
			saved := scratch[j]
			mut best := if ci == short[j - 1] { prev_diag } else { prev_diag + 1 }
			del_cost := saved + 1
			if del_cost < best {
				best = del_cost
			}
			ins_cost := scratch[j - 1] + 1
			if ins_cost < best {
				best = ins_cost
			}
			scratch[j] = best
			prev_diag = saved
		}
	}
	return scratch[sm]
}

// Ukkonen tight banded DP in shifted diagonal coordinates:
// band index b = (j - i) + offset, where offset = delta + half and width = delta + 2*half + 1.
// Left-to-right update computes row i in-place using a single scratch slice of length width.
fn banded_within_u8(mut scratch []int, short []u8, long []u8, k_eff int) WithinOutcome {
	sm := short.len
	ln := long.len
	delta := ln - sm
	half := (k_eff - delta) / 2
	offset := delta + half
	width := offset + half + 1
	inf := k_eff + 1

	// When the band is wider than a full short row, fall back to full 1-row DP with row-min exit.
	if width > sm + 1 {
		for j := 0; j <= sm; j++ {
			scratch[j] = j
		}
		for i := 1; i <= ln; i++ {
			mut prev_diag := scratch[0]
			scratch[0] = i
			mut row_min := i
			ci := long[i - 1]
			for j := 1; j <= sm; j++ {
				saved := scratch[j]
				mut best := if ci == short[j - 1] { prev_diag } else { prev_diag + 1 }
				del_cost := saved + 1
				if del_cost < best {
					best = del_cost
				}
				ins_cost := scratch[j - 1] + 1
				if ins_cost < best {
					best = ins_cost
				}
				scratch[j] = best
				if best < row_min {
					row_min = best
				}
				prev_diag = saved
			}
			if row_min > k_eff {
				return WithinOutcome{
					within:   false
					distance: 0
				}
			}
		}
		d := scratch[sm]
		if d <= k_eff {
			return WithinOutcome{
				within:   true
				distance: d
			}
		}
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}

	// Row 0 initialization: j = b - offset.
	for b := 0; b < width; b++ {
		j := b - offset
		if j < 0 || j > sm {
			scratch[b] = inf
		} else {
			scratch[b] = if j <= k_eff { j } else { inf }
		}
	}

	for i := 1; i <= ln; i++ {
		ci := long[i - 1]
		mut row_min := inf
		for b := 0; b < width; b++ {
			j := i + b - offset
			if j < 0 || j > sm {
				scratch[b] = inf
				continue
			}
			if j == 0 {
				v := if i <= k_eff { i } else { inf }
				scratch[b] = v
				if v < row_min {
					row_min = v
				}
				continue
			}
			diag := scratch[b]
			mut best := if ci == short[j - 1] { diag } else { diag + 1 }
			if b + 1 < width {
				top := scratch[b + 1] + 1
				if top < best {
					best = top
				}
			}
			if b > 0 {
				left := scratch[b - 1] + 1
				if left < best {
					best = left
				}
			}
			if best > inf {
				best = inf
			}
			scratch[b] = best
			if best < row_min {
				row_min = best
			}
		}
		if row_min > k_eff {
			return WithinOutcome{
				within:   false
				distance: 0
			}
		}
	}

	d := scratch[half]
	if d <= k_eff {
		return WithinOutcome{
			within:   true
			distance: d
		}
	}
	return WithinOutcome{
		within:   false
		distance: 0
	}
}

fn banded_within_u32(mut scratch []int, short []u32, long []u32, k_eff int) WithinOutcome {
	sm := short.len
	ln := long.len
	delta := ln - sm
	half := (k_eff - delta) / 2
	offset := delta + half
	width := offset + half + 1
	inf := k_eff + 1

	if width > sm + 1 {
		for j := 0; j <= sm; j++ {
			scratch[j] = j
		}
		for i := 1; i <= ln; i++ {
			mut prev_diag := scratch[0]
			scratch[0] = i
			mut row_min := i
			ci := long[i - 1]
			for j := 1; j <= sm; j++ {
				saved := scratch[j]
				mut best := if ci == short[j - 1] { prev_diag } else { prev_diag + 1 }
				del_cost := saved + 1
				if del_cost < best {
					best = del_cost
				}
				ins_cost := scratch[j - 1] + 1
				if ins_cost < best {
					best = ins_cost
				}
				scratch[j] = best
				if best < row_min {
					row_min = best
				}
				prev_diag = saved
			}
			if row_min > k_eff {
				return WithinOutcome{
					within:   false
					distance: 0
				}
			}
		}
		d := scratch[sm]
		if d <= k_eff {
			return WithinOutcome{
				within:   true
				distance: d
			}
		}
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}

	for b := 0; b < width; b++ {
		j := b - offset
		if j < 0 || j > sm {
			scratch[b] = inf
		} else {
			scratch[b] = if j <= k_eff { j } else { inf }
		}
	}

	for i := 1; i <= ln; i++ {
		ci := long[i - 1]
		mut row_min := inf
		for b := 0; b < width; b++ {
			j := i + b - offset
			if j < 0 || j > sm {
				scratch[b] = inf
				continue
			}
			if j == 0 {
				v := if i <= k_eff { i } else { inf }
				scratch[b] = v
				if v < row_min {
					row_min = v
				}
				continue
			}
			diag := scratch[b]
			mut best := if ci == short[j - 1] { diag } else { diag + 1 }
			if b + 1 < width {
				top := scratch[b + 1] + 1
				if top < best {
					best = top
				}
			}
			if b > 0 {
				left := scratch[b - 1] + 1
				if left < best {
					best = left
				}
			}
			if best > inf {
				best = inf
			}
			scratch[b] = best
			if best < row_min {
				row_min = best
			}
		}
		if row_min > k_eff {
			return WithinOutcome{
				within:   false
				distance: 0
			}
		}
	}

	d := scratch[half]
	if d <= k_eff {
		return WithinOutcome{
			within:   true
			distance: d
		}
	}
	return WithinOutcome{
		within:   false
		distance: 0
	}
}

// distance_u8_into computes the exact unit-cost Levenshtein distance between byte slices a and b
// using prefix/suffix affix trimming and caller-provided scratch (0 heap allocations).
// On error (err_scratch_too_small or err_overflow), scratch is left completely unchanged.
pub fn distance_u8_into(mut scratch []int, a []u8, b []u8) !int {
	p, tm, tn := trim_affixes_u8(a, b)
	if tm == 0 {
		return tn
	}
	if tn == 0 {
		return tm
	}
	if tm == max_int || tn == max_int {
		return errors.new_literal(err_overflow, .invalid_input, 'input length overflow')
	}
	sm := if tm < tn { tm } else { tn }
	if scratch.len < sm + 1 {
		return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
	}
	ta := unsafe { a[p..p + tm] }
	tb := unsafe { b[p..p + tn] }
	if tm <= tn {
		return full_dp_u8(mut scratch, ta, tb)
	}
	return full_dp_u8(mut scratch, tb, ta)
}

// distance_u32_into computes the exact unit-cost Levenshtein distance between u32 slices a and b
// using prefix/suffix affix trimming and caller-provided scratch (0 heap allocations).
// On error (err_scratch_too_small or err_overflow), scratch is left completely unchanged.
pub fn distance_u32_into(mut scratch []int, a []u32, b []u32) !int {
	p, tm, tn := trim_affixes_u32(a, b)
	if tm == 0 {
		return tn
	}
	if tn == 0 {
		return tm
	}
	if tm == max_int || tn == max_int {
		return errors.new_literal(err_overflow, .invalid_input, 'input length overflow')
	}
	sm := if tm < tn { tm } else { tn }
	if scratch.len < sm + 1 {
		return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
	}
	ta := unsafe { a[p..p + tm] }
	tb := unsafe { b[p..p + tn] }
	if tm <= tn {
		return full_dp_u32(mut scratch, ta, tb)
	}
	return full_dp_u32(mut scratch, tb, ta)
}

// within_u8_into determines whether the unit-cost Levenshtein distance between a and b is
// at most max_dist using affix trimming and Ukkonen's banded DP (0 heap allocations).
// Exceeding max_dist returns WithinOutcome{ within: false, distance: 0 }, not an error.
// On error (err_invalid_limit or err_scratch_too_small), scratch is left unchanged.
pub fn within_u8_into(mut scratch []int, a []u8, b []u8, max_dist int) !WithinOutcome {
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
	delta := ln - sm
	half := (k_eff - delta) / 2
	band_width := delta + 2 * half + 1
	req := if band_width <= sm + 1 { band_width } else { sm + 1 }
	if scratch.len < req {
		return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
	}
	ta := unsafe { a[p..p + tm] }
	tb := unsafe { b[p..p + tn] }
	if k_eff <= 3 {
		if tm <= tn {
			return small_within_trimmed_u8(ta, tb, k_eff)
		}
		return small_within_trimmed_u8(tb, ta, k_eff)
	}
	if tm <= tn {
		return banded_within_u8(mut scratch, ta, tb, k_eff)
	}
	return banded_within_u8(mut scratch, tb, ta, k_eff)
}

// within_u32_into determines whether the unit-cost Levenshtein distance between u32 slices a and b
// is at most max_dist using affix trimming and Ukkonen's banded DP (0 heap allocations).
// Exceeding max_dist returns WithinOutcome{ within: false, distance: 0 }, not an error.
// On error (err_invalid_limit, err_scratch_too_small, or err_overflow), scratch is left unchanged.
pub fn within_u32_into(mut scratch []int, a []u32, b []u32, max_dist int) !WithinOutcome {
	if max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative max_dist')
	}
	if abs_diff_int(a.len, b.len) > max_dist {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	p, tm, tn := trim_affixes_u32(a, b)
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
	delta := ln - sm
	half := (k_eff - delta) / 2
	band_width := delta + 2 * half + 1
	req := if band_width <= sm + 1 { band_width } else { sm + 1 }
	if scratch.len < req {
		return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
	}
	ta := unsafe { a[p..p + tm] }
	tb := unsafe { b[p..p + tn] }
	if k_eff <= 3 {
		if tm <= tn {
			return small_within_trimmed_u32(ta, tb, k_eff)
		}
		return small_within_trimmed_u32(tb, ta, k_eff)
	}
	if tm <= tn {
		return banded_within_u32(mut scratch, ta, tb, k_eff)
	}
	return banded_within_u32(mut scratch, tb, ta, k_eff)
}
