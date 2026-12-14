// Myers 64-bit bit-vector exact Levenshtein distance for patterns up to 64 symbols
// over []u8 and []u32 with 0 heap allocations (-gc none safe).
module edit

import base.errors

// myers_max_pattern_len is the maximum pattern length supported by 64-bit Myers bit-vectors.
pub const myers_max_pattern_len = 64

// MyersPatternU8 holds precompiled 64-bit pattern equality masks for a []u8 pattern (len 0..64).
// Zero value MyersPatternU8{} fails closed with err_uninitialized; construct with compile_myers_u8.
// Do not apply external affix trimming to text before querying a compiled pattern: bit masks
// are anchored to the original compiled pattern coordinates.
pub struct MyersPatternU8 {
	peq         [256]u64
	pat_len     int
	initialized bool
}

// MyersPatternU32 holds precompiled 64-bit pattern equality masks for a []u32 pattern (len 0..64)
// in a fixed-size open-addressed table (128 slots, load factor <= 0.5, 0 heap allocations).
// Zero value MyersPatternU32{} fails closed with err_uninitialized; construct with compile_myers_u32.
pub struct MyersPatternU32 {
	slot_sym    [128]u32
	slot_mask   [128]u64
	pat_len     int
	initialized bool
}

@[inline]
fn hash_u32_slot(sym u32) int {
	mut h := sym
	h ^= h >> 16
	h *= u32(0x7feb352d)
	h ^= h >> 15
	return int(h & u32(127))
}

@[inline]
fn myers_step(eq u64, high_bit u64, pv_in u64, mv_in u64, score_in int) (u64, u64, int) {
	xv := eq | mv_in
	xh := (((eq & pv_in) + pv_in) ^ pv_in) | eq
	mut ph := mv_in | ~(xh | pv_in)
	mut mh := pv_in & xh
	mut score := score_in
	if (ph & high_bit) != 0 {
		score++
	} else if (mh & high_bit) != 0 {
		score--
	}
	ph = (ph << 1) | u64(1)
	mh = mh << 1
	pv := mh | ~(xv | ph)
	mv := ph & xv
	return pv, mv, score
}

// compile_myers_u8 compiles a []u8 pattern of length 0..64 into a reusable MyersPatternU8
// (0 heap allocations). Rejects pattern.len > 64 with err_pattern_too_long.
pub fn compile_myers_u8(pattern []u8) !MyersPatternU8 {
	if pattern.len > myers_max_pattern_len {
		return errors.new_literal(err_pattern_too_long, .invalid_input, 'myers pattern exceeds 64 symbols')
	}
	mut peq := [256]u64{}
	for i, b in pattern {
		peq[b] |= u64(1) << u64(i)
	}
	return MyersPatternU8{
		peq:         peq
		pat_len:     pattern.len
		initialized: true
	}
}

// len returns the compiled pattern length (0..64), or 0 for an uninitialized pattern.
pub fn (p &MyersPatternU8) len() int {
	return p.pat_len
}

// is_valid reports whether p was constructed by compile_myers_u8.
pub fn (p &MyersPatternU8) is_valid() bool {
	return p.initialized
}

// distance computes the exact Levenshtein distance between the compiled pattern and text.
pub fn (p &MyersPatternU8) distance(text []u8) !int {
	if !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized myers pattern')
	}
	m := p.pat_len
	if m == 0 {
		return text.len
	}
	if text.len == 0 {
		return m
	}
	high_bit := u64(1) << u64(m - 1)
	mut pv := ~u64(0)
	mut mv := u64(0)
	mut score := m
	for b in text {
		pv, mv, score = myers_step(p.peq[b], high_bit, pv, mv, score)
	}
	return score
}

// within checks whether the exact Levenshtein distance between the compiled pattern and text
// is at most max_dist. Exceeding max_dist returns WithinOutcome{ within: false, distance: 0 }.
pub fn (p &MyersPatternU8) within(text []u8, max_dist int) !WithinOutcome {
	if !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized myers pattern')
	}
	if max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative max_dist')
	}
	m := p.pat_len
	if abs_diff_int(m, text.len) > max_dist {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	if m == 0 {
		return WithinOutcome{
			within:   true
			distance: text.len
		}
	}
	if text.len == 0 {
		return WithinOutcome{
			within:   true
			distance: m
		}
	}
	high_bit := u64(1) << u64(m - 1)
	mut pv := ~u64(0)
	mut mv := u64(0)
	mut score := m
	n := text.len
	for i := 0; i < n; i++ {
		pv, mv, score = myers_step(p.peq[text[i]], high_bit, pv, mv, score)
		rem := n - 1 - i
		if score > max_dist && score - max_dist > rem {
			return WithinOutcome{
				within:   false
				distance: 0
			}
		}
	}
	if score <= max_dist {
		return WithinOutcome{
			within:   true
			distance: score
		}
	}
	return WithinOutcome{
		within:   false
		distance: 0
	}
}

// myers_distance_u8 computes the exact Levenshtein distance for a []u8 pattern of length 0..64
// against text using affix trimming followed by fresh Myers bit-vector compilation (0 heap allocs).
pub fn myers_distance_u8(pattern []u8, text []u8) !int {
	if pattern.len > myers_max_pattern_len {
		return errors.new_literal(err_pattern_too_long, .invalid_input, 'myers pattern exceeds 64 symbols')
	}
	p, tm, tn := trim_affixes_u8(pattern, text)
	if tm == 0 {
		return tn
	}
	if tn == 0 {
		return tm
	}
	tp := unsafe { pattern[p..p + tm] }
	tt := unsafe { text[p..p + tn] }
	compiled := compile_myers_u8(tp)!
	return compiled.distance(tt)
}

// myers_within_u8 checks whether the Levenshtein distance for a []u8 pattern of length 0..64
// against text is at most max_dist (0 heap allocations).
pub fn myers_within_u8(pattern []u8, text []u8, max_dist int) !WithinOutcome {
	if pattern.len > myers_max_pattern_len {
		return errors.new_literal(err_pattern_too_long, .invalid_input, 'myers pattern exceeds 64 symbols')
	}
	if max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative max_dist')
	}
	if abs_diff_int(pattern.len, text.len) > max_dist {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	p, tm, tn := trim_affixes_u8(pattern, text)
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
	tp := unsafe { pattern[p..p + tm] }
	tt := unsafe { text[p..p + tn] }
	compiled := compile_myers_u8(tp)!
	return compiled.within(tt, max_dist)
}

// compile_myers_u32 compiles a []u32 pattern of length 0..64 into a reusable MyersPatternU32
// (0 heap allocations). Rejects pattern.len > 64 with err_pattern_too_long.
pub fn compile_myers_u32(pattern []u32) !MyersPatternU32 {
	if pattern.len > myers_max_pattern_len {
		return errors.new_literal(err_pattern_too_long, .invalid_input, 'myers pattern exceeds 64 symbols')
	}
	mut slot_sym := [128]u32{}
	mut slot_mask := [128]u64{}
	for i, sym in pattern {
		bit := u64(1) << u64(i)
		mut idx := hash_u32_slot(sym)
		for {
			if slot_mask[idx] == 0 {
				slot_sym[idx] = sym
				slot_mask[idx] = bit
				break
			}
			if slot_sym[idx] == sym {
				slot_mask[idx] |= bit
				break
			}
			idx = (idx + 1) & 127
		}
	}
	return MyersPatternU32{
		slot_sym:    slot_sym
		slot_mask:   slot_mask
		pat_len:     pattern.len
		initialized: true
	}
}

// len returns the compiled pattern length (0..64), or 0 for an uninitialized pattern.
pub fn (p &MyersPatternU32) len() int {
	return p.pat_len
}

// is_valid reports whether p was constructed by compile_myers_u32.
pub fn (p &MyersPatternU32) is_valid() bool {
	return p.initialized
}

// distance computes the exact Levenshtein distance between the compiled u32 pattern and text.
pub fn (p &MyersPatternU32) distance(text []u32) !int {
	if !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized myers pattern')
	}
	m := p.pat_len
	if m == 0 {
		return text.len
	}
	if text.len == 0 {
		return m
	}
	high_bit := u64(1) << u64(m - 1)
	mut pv := ~u64(0)
	mut mv := u64(0)
	mut score := m
	for sym in text {
		mut idx := hash_u32_slot(sym)
		mut eq := u64(0)
		for {
			mk := p.slot_mask[idx]
			if mk == 0 {
				break
			}
			if p.slot_sym[idx] == sym {
				eq = mk
				break
			}
			idx = (idx + 1) & 127
		}
		pv, mv, score = myers_step(eq, high_bit, pv, mv, score)
	}
	return score
}

// within checks whether the exact Levenshtein distance between the compiled u32 pattern and text
// is at most max_dist. Exceeding max_dist returns WithinOutcome{ within: false, distance: 0 }.
pub fn (p &MyersPatternU32) within(text []u32, max_dist int) !WithinOutcome {
	if !p.initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized myers pattern')
	}
	if max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative max_dist')
	}
	m := p.pat_len
	if abs_diff_int(m, text.len) > max_dist {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	if m == 0 {
		return WithinOutcome{
			within:   true
			distance: text.len
		}
	}
	if text.len == 0 {
		return WithinOutcome{
			within:   true
			distance: m
		}
	}
	high_bit := u64(1) << u64(m - 1)
	mut pv := ~u64(0)
	mut mv := u64(0)
	mut score := m
	n := text.len
	for i := 0; i < n; i++ {
		sym := text[i]
		mut idx := hash_u32_slot(sym)
		mut eq := u64(0)
		for {
			mk := p.slot_mask[idx]
			if mk == 0 {
				break
			}
			if p.slot_sym[idx] == sym {
				eq = mk
				break
			}
			idx = (idx + 1) & 127
		}
		pv, mv, score = myers_step(eq, high_bit, pv, mv, score)
		rem := n - 1 - i
		if score > max_dist && score - max_dist > rem {
			return WithinOutcome{
				within:   false
				distance: 0
			}
		}
	}
	if score <= max_dist {
		return WithinOutcome{
			within:   true
			distance: score
		}
	}
	return WithinOutcome{
		within:   false
		distance: 0
	}
}

// myers_distance_u32 computes the exact Levenshtein distance for a []u32 pattern of length 0..64
// against text using affix trimming followed by fresh Myers bit-vector compilation (0 heap allocs).
pub fn myers_distance_u32(pattern []u32, text []u32) !int {
	if pattern.len > myers_max_pattern_len {
		return errors.new_literal(err_pattern_too_long, .invalid_input, 'myers pattern exceeds 64 symbols')
	}
	p, tm, tn := trim_affixes_u32(pattern, text)
	if tm == 0 {
		return tn
	}
	if tn == 0 {
		return tm
	}
	tp := unsafe { pattern[p..p + tm] }
	tt := unsafe { text[p..p + tn] }
	compiled := compile_myers_u32(tp)!
	return compiled.distance(tt)
}

// myers_within_u32 checks whether the Levenshtein distance for a []u32 pattern of length 0..64
// against text is at most max_dist (0 heap allocations).
pub fn myers_within_u32(pattern []u32, text []u32, max_dist int) !WithinOutcome {
	if pattern.len > myers_max_pattern_len {
		return errors.new_literal(err_pattern_too_long, .invalid_input, 'myers pattern exceeds 64 symbols')
	}
	if max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative max_dist')
	}
	if abs_diff_int(pattern.len, text.len) > max_dist {
		return WithinOutcome{
			within:   false
			distance: 0
		}
	}
	p, tm, tn := trim_affixes_u32(pattern, text)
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
	tp := unsafe { pattern[p..p + tm] }
	tt := unsafe { text[p..p + tn] }
	compiled := compile_myers_u32(tp)!
	return compiled.within(tt, max_dist)
}
