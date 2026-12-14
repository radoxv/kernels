// Crochemore-Perrin Two-Way exact substring search with bounded short-needle SIMD/SWAR prefilter.
// Worst-case O(n + m) time, O(1) auxiliary space, 0 heap allocations.
module bytes

import kernels.cpu

const two_way_prefilter_max_needle = 32
const two_way_prefilter_max_false = 16

fn maximal_suffix(needle []u8, reverse bool) (int, int) {
	mut ms := -1
	mut j := 0
	mut k := 1
	mut p := 1
	m := needle.len
	for j + k < m {
		a := needle[j + k]
		b := needle[ms + k]
		cmp := if reverse {
			if a < b {
				1
			} else if a > b {
				-1
			} else {
				0
			}
		} else {
			if a < b {
				-1
			} else if a > b {
				1
			} else {
				0
			}
		}
		if cmp < 0 {
			j += k
			k = 1
			p = j - ms
		} else if cmp == 0 {
			if k != p {
				k++
			} else {
				j += p
				k = 1
			}
		} else {
			ms = j
			j = ms + 1
			k = 1
			p = 1
		}
	}
	return ms + 1, p
}

fn find_pair_with_mask(buf []u8, b0 u8, b1 u8, off1 int, mask u64, allow_simd bool) ?int {
	if off1 <= 0 || buf.len <= off1 {
		return none
	}
	search_len := buf.len - off1
	avx2_mask := cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)
	if allow_simd && search_len >= 32 && (mask & avx2_mask) == avx2_mask {
		idx := C.kernels_bytes_simd_find_pair_avx2(&u8(buf.data), u64(buf.len), b0, b1,
			u64(off1))
		if idx < 0 {
			return none
		}
		return int(idx)
	}
	if search_len >= 16 && allow_simd {
		idx := C.kernels_bytes_simd_find_pair_sse2(&u8(buf.data), u64(buf.len), b0, b1,
			u64(off1))
		if idx < 0 {
			return none
		}
		return int(idx)
	}
	mut pos := 0
	for pos < search_len {
		rem := unsafe { buf[pos..search_len] }
		rel := find_with_mask(rem, b0, 0, false) or { return none }
		cand := pos + rel
		if buf[cand + off1] == b1 {
			return cand
		}
		pos = cand + 1
	}
	return none
}

fn two_way_core(haystack []u8, needle []u8, start_pos int, mask u64, allow_simd bool) ?int {
	m := needle.len
	limit := haystack.len - m
	if start_pos > limit {
		return none
	}
	ms1, p1 := maximal_suffix(needle, false)
	ms2, p2 := maximal_suffix(needle, true)
	ell := if ms1 > ms2 { ms1 } else { ms2 }
	period := if ms1 > ms2 { p1 } else { p2 }

	is_periodic := ell <= period && ell + period <= m
		&& equal_bytes_with_mask(unsafe { needle[0..ell] }, unsafe { needle[period..period + ell] }, mask, allow_simd)

	if is_periodic {
		mut pos := start_pos
		mut memory := -1
		for pos <= limit {
			if memory < 0 && limit - pos >= 32 {
				scan := unsafe { haystack[pos + ell..limit + ell + 1] }
				rel := find_with_mask(scan, needle[ell], mask, allow_simd) or { return none }
				pos += rel
				if pos > limit {
					return none
				}
			}
			mut i := if ell > memory + 1 { ell } else { memory + 1 }
			for i < m && needle[i] == haystack[pos + i] {
				i++
			}
			if i < m {
				pos += i - ell + 1
				memory = -1
				continue
			}
			mut j := ell - 1
			for j > memory && needle[j] == haystack[pos + j] {
				j--
			}
			if j <= memory {
				return pos
			}
			pos += period
			memory = m - period - 1
		}
		return none
	}

	step := if ell > m - ell { ell + 1 } else { m - ell + 1 }
	mut pos := start_pos
	for pos <= limit {
		if limit - pos >= 32 {
			scan := unsafe { haystack[pos + ell..limit + ell + 1] }
			rel := find_with_mask(scan, needle[ell], mask, allow_simd) or { return none }
			pos += rel
			if pos > limit {
				return none
			}
		}
		mut i := ell
		for i < m && needle[i] == haystack[pos + i] {
			i++
		}
		if i < m {
			pos += i - ell + 1
			continue
		}
		mut j := ell - 1
		for j >= 0 && needle[j] == haystack[pos + j] {
			j--
		}
		if j < 0 {
			return pos
		}
		pos += step
	}
	return none
}

fn find_subslice_with_mask(haystack []u8, needle []u8, mask u64, allow_simd bool) ?int {
	m := needle.len
	if m == 0 {
		return 0
	}
	if m > haystack.len {
		return none
	}
	if m == 1 {
		return find_with_mask(haystack, needle[0], mask, allow_simd)
	}
	if m == haystack.len {
		if equal_bytes_with_mask(haystack, needle, mask, allow_simd) {
			return 0
		}
		return none
	}

	// Short-needle two-byte prefilter with strict false-candidate budget to preserve
	// worst-case O(n + m) time on adversarial periodic inputs.
	if m <= two_way_prefilter_max_needle && haystack.len >= 32 {
		b0 := needle[0]
		mut off1 := m - 1
		mut b1 := needle[off1]
		if b1 == b0 && m > 2 {
			for k := m - 2; k >= 1; k-- {
				if needle[k] != b0 {
					off1 = k
					b1 = needle[k]
					break
				}
			}
		}
		limit := haystack.len - m
		mut pos := 0
		mut false_cands := 0
		for pos <= limit {
			window := unsafe { haystack[pos..limit + off1 + 1] }
			rel := find_pair_with_mask(window, b0, b1, off1, mask, allow_simd) or { return none }
			cand := pos + rel
			if equal_bytes_with_mask(unsafe { haystack[cand..cand + m] }, needle, mask,
				allow_simd)
			{
				return cand
			}
			false_cands++
			pos = cand + 1
			// Fall back to pure Two-Way once false candidates exceed linear work budget.
			if false_cands >= two_way_prefilter_max_false && cand < false_cands * m {
				return two_way_core(haystack, needle, pos, mask, allow_simd)
			}
		}
		return none
	}

	return two_way_core(haystack, needle, 0, mask, allow_simd)
}

// find_subslice returns the lowest 0-based index of needle in haystack, or none.
// An empty needle matches at index 0. Uses Crochemore-Perrin Two-Way search with a
// bounded short-needle prefilter (O(n + m) worst-case time, O(1) space, 0 heap allocs).
pub fn find_subslice(haystack []u8, needle []u8) ?int {
	return find_subslice_with_mask(haystack, needle, cpu.host_dispatch_mask(), cpu.simd_compiled())
}
