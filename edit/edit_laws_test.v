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

fn verify_edit_script_replay(a []u8, b []u8, ops []EditOp, res EditScriptResult, exp_dist int) ! {
	assert res.distance == exp_dist
	assert res.op_count <= a.len + b.len
	mut rebuilt := []u8{cap: b.len + 1}
	defer {
		unsafe { rebuilt.free() }
	}
	mut ai := 0
	mut bi := 0
	mut cost := 0
	for k := 0; k < res.op_count; k++ {
		op := ops[k]
		match op.kind {
			.equal {
				assert op.a_idx == ai && op.b_idx == bi
				assert a[ai] == b[bi]
				rebuilt << a[ai]
				ai++
				bi++
			}
			.substitute {
				assert op.a_idx == ai && op.b_idx == bi
				rebuilt << b[bi]
				ai++
				bi++
				cost++
			}
			.insert {
				assert op.a_idx == ai && op.b_idx == bi
				rebuilt << b[bi]
				bi++
				cost++
			}
			.delete {
				assert op.a_idx == ai && op.b_idx == bi
				ai++
				cost++
			}
		}
	}
	assert ai == a.len && bi == b.len
	assert cost == exp_dist
	assert rebuilt.len == b.len
	for i := 0; i < b.len; i++ {
		assert rebuilt[i] == b[i]
	}
}

fn test_law_exhaustive_ternary_small_k_oracle() ! {
	// Exhaustive {a, b, c} up to length 5 (364 strings -> 132,496 pairs) for k = 0..3.
	mut strs := [][]u8{cap: 364}
	strs << []u8{}
	mut start := 0
	for _ in 0 .. 5 {
		end := strs.len
		for idx := start; idx < end; idx++ {
			base := strs[idx]
			for ch in [u8(`a`), `b`, `c`]! {
				mut nxt := []u8{len: base.len + 1}
				for t := 0; t < base.len; t++ {
					nxt[t] = base[t]
				}
				nxt[base.len] = ch
				strs << nxt
			}
		}
		start = end
	}
	mut scratch := []int{len: 16}
	defer {
		for s in strs {
			unsafe { s.free() }
		}
		strs.clear()
		unsafe {
			strs.free()
			scratch.free()
		}
	}
	for i := 0; i < strs.len; i++ {
		for j := 0; j < strs.len; j++ {
			exp := oracle_levenshtein_u8(strs[i], strs[j])
			for k in [0, 1, 2, 3]! {
				got := within_u8_into(mut scratch, strs[i], strs[j], k)!
				want_in := exp <= k
				want_d := if want_in { exp } else { 0 }
				assert got.within == want_in && got.distance == want_d
			}
		}
	}
}

fn test_law_block_myers_wfa_hirschberg_differential_boundaries() ! {
	lens := [0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 256, 512]!
	mut bm_s := []u64{len: block_myers_scratch_len(512, 512)!}
	mut wf_s := []int{len: wfa_distance_scratch_len(512, 512)!}
	mut hs := []int{len: hirschberg_scratch_len(512, 512)!}
	mut ho := []EditOp{len: hirschberg_output_len(512, 512)!}
	mut ho2 := []EditOp{len: hirschberg_output_len(512, 512)!}
	defer {
		unsafe {
			bm_s.free()
			wf_s.free()
			hs.free()
			ho.free()
			ho2.free()
		}
	}

	mut rng := u64(0x20260400beefcafe)
	mut a_buf := []u8{len: 512}
	mut b_buf := []u8{len: 512}
	defer {
		unsafe {
			a_buf.free()
			b_buf.free()
		}
	}
	for la in lens {
		for lb_off in [-65, -2, 0, 1, 64]! {
			lb := la + lb_off
			if lb < 0 || lb > 512 {
				continue
			}
			for i := 0; i < la; i++ {
				rng = next_lcg(rng)
				a_buf[i] = u8(`a` + int((rng >> 32) % 4))
			}
			// Half low-divergence (mutations of a), half independent random.
			if (la + lb) % 2 == 0 && la > 0 && lb > 0 {
				min_ab := if la < lb { la } else { lb }
				for i := 0; i < min_ab; i++ {
					b_buf[i] = a_buf[i]
				}
				for i := min_ab; i < lb; i++ {
					rng = next_lcg(rng)
					b_buf[i] = u8(`a` + int((rng >> 32) % 4))
				}
				edits := if min_ab / 16 > 0 { min_ab / 16 } else { 1 }
				for _ in 0 .. edits {
					rng = next_lcg(rng)
					pos := int((rng >> 32) % u64(lb))
					b_buf[pos] = u8(`a` + ((int(b_buf[pos] - `a`) + 1) % 4))
				}
			} else {
				for i := 0; i < lb; i++ {
					rng = next_lcg(rng)
					b_buf[i] = u8(`a` + int((rng >> 32) % 4))
				}
			}
			a := unsafe { a_buf[0..la] }
			b := unsafe { b_buf[0..lb] }

			exp := oracle_levenshtein_u8(a, b)
			assert block_myers_distance_u8_into(mut bm_s, a, b)! == exp
			assert wfa_distance_u8_into(mut wf_s, a, b)! == exp

			// Active-band Block Myers & WFA exact boundary checks at k-1, k, k+1, k+70.
			ks := [exp - 1, exp, exp + 1, exp + 70]!
			for k in ks {
				if k < 0 {
					continue
				}
				want_in := exp <= k
				want_d := if want_in { exp } else { 0 }
				wb := block_myers_within_u8_into(mut bm_s, a, b, k)!
				assert wb.within == want_in && wb.distance == want_d
				ww := wfa_within_u8_into(mut wf_s, a, b, k)!
				assert ww.within == want_in && ww.distance == want_d
			}

			// Hirschberg exact replay + deterministic tie-breaking on repeat call.
			r1 := hirschberg_script_u8_into(mut ho, mut hs, a, b)!
			verify_edit_script_replay(a, b, ho, r1, exp)!
			r2 := hirschberg_script_u8_into(mut ho2, mut hs, a, b)!
			assert r1.op_count == r2.op_count && r1.distance == r2.distance
			for k := 0; k < r1.op_count; k++ {
				assert ho[k] == ho2[k]
			}
		}
	}
}
