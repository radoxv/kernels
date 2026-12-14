module edit

// Independent full 2-row Wagner-Fischer DP oracle (no trimming, no banding, no bit-vectors).
fn oracle_levenshtein_u8(a []u8, b []u8) int {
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

fn oracle_levenshtein_u32(a []u32, b []u32) int {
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

fn next_lcg(state u64) u64 {
	return state * u64(6364136223846793005) + u64(1442695040888963407)
}

fn test_law_exhaustive_binary_alphabet_u8() ! {
	// Exhaustive verification over all binary strings of lengths 0..5 against full DP oracle.
	mut scratch := []int{len: 16}
	mut a := []u8{len: 5}
	mut b := []u8{len: 5}
	defer {
		unsafe {
			scratch.free()
			a.free()
			b.free()
		}
	}
	for la := 0; la <= 5; la++ {
		na := 1 << la
		for ma := 0; ma < na; ma++ {
			for k := 0; k < la; k++ {
				a[k] = u8((ma >> k) & 1)
			}
			sa := unsafe { a[0..la] }
			pat := compile_myers_u8(sa)!
			for lb := 0; lb <= 5; lb++ {
				nb := 1 << lb
				for mb := 0; mb < nb; mb++ {
					for k := 0; k < lb; k++ {
						b[k] = u8((mb >> k) & 1)
					}
					sb := unsafe { b[0..lb] }
					exp := oracle_levenshtein_u8(sa, sb)
					assert distance_u8_into(mut scratch, sa, sb)! == exp
					assert pat.distance(sb)! == exp
					assert myers_distance_u8(sa, sb)! == exp
					// Verify exact k-1, k, k+1 threshold boundaries on both Ukkonen and Myers.
					if exp > 0 {
						w_lo := within_u8_into(mut scratch, sa, sb, exp - 1)!
						assert !w_lo.within && w_lo.distance == 0
						m_lo := pat.within(sb, exp - 1)!
						assert !m_lo.within && m_lo.distance == 0
					}
					w_eq := within_u8_into(mut scratch, sa, sb, exp)!
					assert w_eq.within && w_eq.distance == exp
					m_eq := pat.within(sb, exp)!
					assert m_eq.within && m_eq.distance == exp
					w_hi := within_u8_into(mut scratch, sa, sb, exp + 1)!
					assert w_hi.within && w_hi.distance == exp
					m_hi := pat.within(sb, exp + 1)!
					assert m_hi.within && m_hi.distance == exp
				}
			}
		}
	}
}

fn test_law_seeded_differential_u8_and_u32_across_word_boundaries() ! {
	// Pinned seed covering lengths 0, 1, 2, 7, 16, 31, 32, 63, 64, 65, 96, 128.
	lens := [0, 1, 2, 7, 16, 31, 32, 63, 64, 65, 96, 128]!
	mut scratch := []int{len: 130}
	mut a8 := []u8{len: 128}
	mut b8 := []u8{len: 128}
	mut a32 := []u32{len: 128}
	mut b32 := []u32{len: 128}
	defer {
		unsafe {
			scratch.free()
			a8.free()
			b8.free()
			a32.free()
			b32.free()
		}
	}

	mut rng := u64(0x20260300a5a51234)
	for la in lens {
		for lb in lens {
			// Run 2 alphabet sizes: small (4 symbols, heavy repetition) and wider (32 symbols).
			for alpha_idx := 0; alpha_idx < 2; alpha_idx++ {
				alpha := if alpha_idx == 0 { u32(4) } else { u32(32) }
				for i := 0; i < la; i++ {
					rng = next_lcg(rng)
					v := u32((rng >> 32) % u64(alpha))
					a8[i] = u8(v)
					a32[i] = v * u32(2654435761)
				}
				for i := 0; i < lb; i++ {
					rng = next_lcg(rng)
					v := u32((rng >> 32) % u64(alpha))
					b8[i] = u8(v)
					b32[i] = v * u32(2654435761)
				}
				// Inject shared prefix/suffix on half the cases to exercise affix trimming.
				if alpha_idx == 1 && la >= 6 && lb >= 6 {
					a8[0] = b8[0]
					a8[1] = b8[1]
					a8[la - 1] = b8[lb - 1]
					a32[0] = b32[0]
					a32[1] = b32[1]
					a32[la - 1] = b32[lb - 1]
				}
				sa8 := unsafe { a8[0..la] }
				sb8 := unsafe { b8[0..lb] }
				sa32 := unsafe { a32[0..la] }
				sb32 := unsafe { b32[0..lb] }

				exp8 := oracle_levenshtein_u8(sa8, sb8)
				assert distance_u8_into(mut scratch, sa8, sb8)! == exp8
				// Symmetry law.
				assert distance_u8_into(mut scratch, sb8, sa8)! == exp8
				if exp8 > 0 {
					w_lo := within_u8_into(mut scratch, sa8, sb8, exp8 - 1)!
					assert !w_lo.within && w_lo.distance == 0
				}
				w_eq := within_u8_into(mut scratch, sa8, sb8, exp8)!
				assert w_eq.within && w_eq.distance == exp8

				exp32 := oracle_levenshtein_u32(sa32, sb32)
				assert distance_u32_into(mut scratch, sa32, sb32)! == exp32
				assert distance_u32_into(mut scratch, sb32, sa32)! == exp32
				if exp32 > 0 {
					w32_lo := within_u32_into(mut scratch, sa32, sb32, exp32 - 1)!
					assert !w32_lo.within && w32_lo.distance == 0
				}
				w32_eq := within_u32_into(mut scratch, sa32, sb32, exp32)!
				assert w32_eq.within && w32_eq.distance == exp32

				if la <= 64 {
					assert myers_distance_u8(sa8, sb8)! == exp8
					p8 := compile_myers_u8(sa8)!
					assert p8.distance(sb8)! == exp8
					mw8 := myers_within_u8(sa8, sb8, exp8)!
					assert mw8.within && mw8.distance == exp8
					if exp8 > 0 {
						mw8_lo := p8.within(sb8, exp8 - 1)!
						assert !mw8_lo.within && mw8_lo.distance == 0
					}

					assert myers_distance_u32(sa32, sb32)! == exp32
					p32 := compile_myers_u32(sa32)!
					assert p32.distance(sb32)! == exp32
					mw32 := myers_within_u32(sa32, sb32, exp32)!
					assert mw32.within && mw32.distance == exp32
					if exp32 > 0 {
						mw32_lo := p32.within(sb32, exp32 - 1)!
						assert !mw32_lo.within && mw32_lo.distance == 0
					}
				}
			}
		}
	}
}
