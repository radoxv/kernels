// Linear-space Hirschberg optimal unit-cost edit script reconstruction in O(min(n, m))
// working space over caller-supplied scratch and output slices (0 heap allocations,
// iterative explicit stack, deterministic tie-breaking, atomic error on short buffers).
module edit

import base.errors

// EditOpKind classifies a single unit-cost edit alignment step between a and b.
pub enum EditOpKind {
	equal
	substitute
	insert
	delete
}

// EditOp records one operation in a minimal-cost alignment transforming a into b:
// - .equal: a[a_idx] == b[b_idx] (cost 0)
// - .substitute: replace a[a_idx] with b[b_idx] (cost 1)
// - .insert: insert b[b_idx] at a_idx (cost 1)
// - .delete: delete a[a_idx] at b_idx (cost 1)
pub struct EditOp {
pub:
	kind  EditOpKind
	a_idx int
	b_idx int
}

// EditScriptResult reports the number of EditOp entries written to dst[..op_count]
// and the exact optimal Levenshtein edit distance (number of non-.equal operations).
pub struct EditScriptResult {
pub:
	op_count int
	distance int
}

struct HirschbergFrame {
	l0 int
	l1 int
	s0 int
	s1 int
}

// hirschberg_scratch_len returns the required []int scratch length for
// hirschberg_script_u8_into on inputs of lengths a_len and b_len: 2 * (min(a_len, b_len) + 1).
pub fn hirschberg_scratch_len(a_len int, b_len int) !int {
	if a_len < 0 || b_len < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative input length')
	}
	sm := if a_len < b_len { a_len } else { b_len }
	if sm == 0 {
		return 0
	}
	if sm > (max_int - 2) / 2 {
		return errors.new_literal(err_overflow, .invalid_input, 'hirschberg scratch overflow')
	}
	return 2 * (sm + 1)
}

// hirschberg_output_len returns the safe caller output capacity (in EditOps) guaranteed to hold
// any optimal edit script produced by hirschberg_script_u8_into for lengths a_len and b_len.
pub fn hirschberg_output_len(a_len int, b_len int) !int {
	if a_len < 0 || b_len < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative input length')
	}
	if a_len > max_int - b_len {
		return errors.new_literal(err_overflow, .invalid_input, 'hirschberg output length overflow')
	}
	return a_len + b_len
}

fn hirschberg_fwd_row_u8(mut row []int, long []u8, l0 int, l1 int, short []u8, s0 int, s1 int) {
	sl := s1 - s0
	for j := 0; j <= sl; j++ {
		row[j] = j
	}
	for i := l0; i < l1; i++ {
		mut prev_diag := row[0]
		row[0] = i - l0 + 1
		ci := long[i]
		for j := 1; j <= sl; j++ {
			saved := row[j]
			mut best := if ci == short[s0 + j - 1] { prev_diag } else { prev_diag + 1 }
			del_c := saved + 1
			if del_c < best {
				best = del_c
			}
			ins_c := row[j - 1] + 1
			if ins_c < best {
				best = ins_c
			}
			row[j] = best
			prev_diag = saved
		}
	}
}

fn hirschberg_rev_row_u8(mut scratch []int, rev_off int, long []u8, l0 int, l1 int, short []u8, s0 int, s1 int) {
	sl := s1 - s0
	for j := 0; j <= sl; j++ {
		scratch[rev_off + j] = j
	}
	for step := 1; step <= l1 - l0; step++ {
		mut prev_diag := scratch[rev_off]
		scratch[rev_off] = step
		ci := long[l1 - step]
		for j := 1; j <= sl; j++ {
			saved := scratch[rev_off + j]
			mut best := if ci == short[s1 - j] { prev_diag } else { prev_diag + 1 }
			del_c := saved + 1
			if del_c < best {
				best = del_c
			}
			ins_c := scratch[rev_off + j - 1] + 1
			if ins_c < best {
				best = ins_c
			}
			scratch[rev_off + j] = best
			prev_diag = saved
		}
	}
}

@[inline]
fn emit_op(mut dst []EditOp, out_idx int, kind EditOpKind, long_idx int, short_idx int, base_off int, swapped bool) {
	if !swapped {
		// long is a, short is b.
		dst[out_idx] = EditOp{
			kind:  kind
			a_idx: base_off + long_idx
			b_idx: base_off + short_idx
		}
	} else {
		// long is b, short is a: flip insert <-> delete and swap (a_idx, b_idx).
		flipped := match kind {
			.insert { EditOpKind.delete }
			.delete { EditOpKind.insert }
			else { kind }
		}
		dst[out_idx] = EditOp{
			kind:  flipped
			a_idx: base_off + short_idx
			b_idx: base_off + long_idx
		}
	}
}

// hirschberg_script_u8_into reconstructs a deterministic optimal unit-cost EditOp script
// transforming a into b in O(min(a.len, b.len)) working space (0 heap allocations).
// On error (err_scratch_too_small, err_output_too_small, err_overflow), both dst and
// scratch are left completely unchanged.
pub fn hirschberg_script_u8_into(mut dst []EditOp, mut scratch []int, a []u8, b []u8) !EditScriptResult {
	p, tm, tn := trim_affixes_u8(a, b)
	s := a.len - p - tm
	sm := if tm < tn { tm } else { tn }
	if sm > 0 {
		req_scratch := hirschberg_scratch_len(tm, tn)!
		if scratch.len < req_scratch {
			return errors.new_literal(err_scratch_too_small, .invalid_input, 'scratch buffer too small')
		}
	}
	// Exact worst-case ops needed: p prefix matches + (tm + tn) core ops + s suffix matches.
	if p > max_int - s {
		return errors.new_literal(err_overflow, .invalid_input, 'hirschberg output length overflow')
	}
	affix_ops := p + s
	if tm > max_int - tn || affix_ops > max_int - (tm + tn) {
		return errors.new_literal(err_overflow, .invalid_input, 'hirschberg output length overflow')
	}
	req_dst := affix_ops + tm + tn
	if dst.len < req_dst {
		return errors.new_literal(err_output_too_small, .invalid_input, 'output edit script buffer too small')
	}

	mut out := 0
	mut dist := 0

	// 1. Emit common prefix matches.
	for i := 0; i < p; i++ {
		dst[out] = EditOp{
			kind:  .equal
			a_idx: i
			b_idx: i
		}
		out++
	}

	// 2. Reconstruct trimmed core via iterative Hirschberg splitting the longer side.
	if tm == 0 {
		for j := 0; j < tn; j++ {
			dst[out] = EditOp{
				kind:  .insert
				a_idx: p
				b_idx: p + j
			}
			out++
			dist++
		}
	} else if tn == 0 {
		for i := 0; i < tm; i++ {
			dst[out] = EditOp{
				kind:  .delete
				a_idx: p + i
				b_idx: p
			}
			out++
			dist++
		}
	} else {
		ta := unsafe { a[p..p + tm] }
		tb := unsafe { b[p..p + tn] }
		swapped := tm < tn
		long_s := if swapped { tb } else { ta }
		short_s := if swapped { ta } else { tb }
		rev_off := sm + 1

		// Depth is strictly <= ceil(log2(long_s.len)) + 2 <= 66 for any 64-bit slice length.
		mut stack := [72]HirschbergFrame{}
		mut sp := 0
		stack[sp] = HirschbergFrame{
			l0: 0
			l1: long_s.len
			s0: 0
			s1: short_s.len
		}
		sp++

		for sp > 0 {
			sp--
			fr := stack[sp]
			ll := fr.l1 - fr.l0
			sl := fr.s1 - fr.s0

			if ll == 0 {
				for j := 0; j < sl; j++ {
					emit_op(mut dst, out, .insert, fr.l0, fr.s0 + j, p, swapped)
					out++
					dist++
				}
				continue
			}
			if sl == 0 {
				for i := 0; i < ll; i++ {
					emit_op(mut dst, out, .delete, fr.l0 + i, fr.s0, p, swapped)
					out++
					dist++
				}
				continue
			}
			if ll == 1 {
				ch := long_s[fr.l0]
				mut match_pos := -1
				for j := 0; j < sl; j++ {
					if short_s[fr.s0 + j] == ch {
						match_pos = j
						break
					}
				}
				if match_pos >= 0 {
					for j := 0; j < match_pos; j++ {
						emit_op(mut dst, out, .insert, fr.l0, fr.s0 + j, p, swapped)
						out++
						dist++
					}
					emit_op(mut dst, out, .equal, fr.l0, fr.s0 + match_pos, p, swapped)
					out++
					for j := match_pos + 1; j < sl; j++ {
						emit_op(mut dst, out, .insert, fr.l0 + 1, fr.s0 + j, p, swapped)
						out++
						dist++
					}
				} else {
					emit_op(mut dst, out, .substitute, fr.l0, fr.s0, p, swapped)
					out++
					dist++
					for j := 1; j < sl; j++ {
						emit_op(mut dst, out, .insert, fr.l0 + 1, fr.s0 + j, p, swapped)
						out++
						dist++
					}
				}
				continue
			}

			lmid := fr.l0 + ll / 2
			hirschberg_fwd_row_u8(mut scratch, long_s, fr.l0, lmid, short_s, fr.s0, fr.s1)
			hirschberg_rev_row_u8(mut scratch, rev_off, long_s, lmid, fr.l1, short_s, fr.s0,
				fr.s1)

			// Deterministic tie-breaking: pick smallest split j minimizing fwd[j] + rev[sl - j].
			mut best_j := 0
			mut best_cost := scratch[0] + scratch[rev_off + sl]
			for j := 1; j <= sl; j++ {
				c := scratch[j] + scratch[rev_off + sl - j]
				if c < best_cost {
					best_cost = c
					best_j = j
				}
			}
			smid := fr.s0 + best_j

			// Push right half first so left half is popped and emitted in strictly ascending order.
			stack[sp] = HirschbergFrame{
				l0: lmid
				l1: fr.l1
				s0: smid
				s1: fr.s1
			}
			sp++
			stack[sp] = HirschbergFrame{
				l0: fr.l0
				l1: lmid
				s0: fr.s0
				s1: smid
			}
			sp++
		}
	}

	// 3. Emit common suffix matches.
	for k := 0; k < s; k++ {
		dst[out] = EditOp{
			kind:  .equal
			a_idx: p + tm + k
			b_idx: p + tn + k
		}
		out++
	}

	return EditScriptResult{
		op_count: out
		distance: dist
	}
}
