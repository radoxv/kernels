// Multi-lane SIMD Myers 64-bit batch Levenshtein distance across independent texts and pairs.
// Uses runtime host ISA dispatch via kernels.cpu (AVX2 4-lane, SSE2 2-lane, portable scalar fallback),
// streaming lane refill for heterogeneous lengths with 0 heap allocations (-gc none safe).
module edit

import base.errors
import kernels.cpu

#include "@VMODROOT/edit/edit_simd.h"

fn C.kernels_edit_simd_myers_step4_shared_avx2(peq &u64, high_bit u64, t0 &u8, t1 &u8, t2 &u8, t3 &u8, steps u64, pv_io &u64, mv_io &u64, score_io &i64)
fn C.kernels_edit_simd_myers_step2_shared_sse2(peq &u64, high_bit u64, shift_hi u32, t0 &u8, t1 &u8, steps u64, pv_io &u64, mv_io &u64, score_io &i64)
fn C.kernels_edit_simd_myers_step4_indep_avx2(peq0 &u64, peq1 &u64, peq2 &u64, peq3 &u64, high_bits &u64, t0 &u8, t1 &u8, t2 &u8, t3 &u8, steps u64, pv_io &u64, mv_io &u64, score_io &i64)
fn C.kernels_edit_simd_myers_step2_indep_sse2(peq0 &u64, peq1 &u64, high_bits &u64, t0 &u8, t1 &u8, steps u64, pv_io &u64, mv_io &u64, score_io &i64)

const edit_simd_mask_avx_avx2 = cpu.feature_bit(.avx) | cpu.feature_bit(.avx2)

fn pairs_distance_batch_with_mask(mut out []int, patterns [][]u8, texts [][]u8, mask u64, allow_simd bool) ! {
	if patterns.len != texts.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'patterns and texts length mismatch')
	}
	if out.len < patterns.len {
		return errors.new_literal(err_output_too_small, .invalid_input, 'output slice too small')
	}
	for pat in patterns {
		if pat.len > myers_max_pattern_len {
			return errors.new_literal(err_pattern_too_long, .invalid_input, 'myers pattern exceeds 64 symbols')
		}
	}
	n := patterns.len
	use_avx2 := allow_simd && (mask & edit_simd_mask_avx_avx2) == edit_simd_mask_avx_avx2
	use_sse2 := allow_simd && !use_avx2

	if use_avx2 && n >= 4 {
		mut peqs := [1024]u64{}
		mut hb := [4]u64{}
		mut lane_idx := [4]int{}
		mut lane_off := [4]int{}
		mut lane_pos := [4]int{}
		mut lane_len := [4]int{}
		mut pv := [4]u64{}
		mut mv := [4]u64{}
		mut score := [4]i64{}
		mut active := 0
		mut next_i := 0

		for active < 4 && next_i < n {
			pref, tm, tn := trim_affixes_u8(patterns[next_i], texts[next_i])
			if tm == 0 {
				out[next_i] = tn
				next_i++
				continue
			}
			if tn == 0 {
				out[next_i] = tm
				next_i++
				continue
			}
			base := active * 256
			unsafe {
				vmemset(&peqs[base], 0, 256 * int(sizeof(u64)))
			}
			for ci := 0; ci < tm; ci++ {
				peqs[base + int(patterns[next_i][pref + ci])] |= u64(1) << u64(ci)
			}
			hb[active] = u64(1) << u64(tm - 1)
			lane_idx[active] = next_i
			lane_off[active] = pref
			lane_pos[active] = 0
			lane_len[active] = tn
			pv[active] = ~u64(0)
			mv[active] = u64(0)
			score[active] = i64(tm)
			active++
			next_i++
		}

		for active == 4 {
			mut step := lane_len[0] - lane_pos[0]
			for l := 1; l < 4; l++ {
				rem := lane_len[l] - lane_pos[l]
				if rem < step {
					step = rem
				}
			}
			unsafe {
				C.kernels_edit_simd_myers_step4_indep_avx2(&peqs[0], &peqs[256], &peqs[512],
					&peqs[768], &hb[0], &u8(texts[lane_idx[0]].data) + lane_off[0] + lane_pos[0],
					&u8(texts[lane_idx[1]].data) + lane_off[1] + lane_pos[1], &u8(texts[lane_idx[2]].data) +
						lane_off[2] + lane_pos[2], &u8(texts[lane_idx[3]].data) + lane_off[3] +
						lane_pos[3], u64(step), &pv[0], &mv[0], &score[0])
			}
			for l := 0; l < 4; l++ {
				lane_pos[l] += step
				if lane_pos[l] == lane_len[l] {
					out[lane_idx[l]] = int(score[l])
					mut refilled := false
					for next_i < n {
						pref, tm, tn := trim_affixes_u8(patterns[next_i], texts[next_i])
						if tm == 0 {
							out[next_i] = tn
							next_i++
							continue
						}
						if tn == 0 {
							out[next_i] = tm
							next_i++
							continue
						}
						base := l * 256
						unsafe {
							vmemset(&peqs[base], 0, 256 * int(sizeof(u64)))
						}
						for ci := 0; ci < tm; ci++ {
							peqs[base + int(patterns[next_i][pref + ci])] |= u64(1) << u64(ci)
						}
						hb[l] = u64(1) << u64(tm - 1)
						lane_idx[l] = next_i
						lane_off[l] = pref
						lane_pos[l] = 0
						lane_len[l] = tn
						pv[l] = ~u64(0)
						mv[l] = u64(0)
						score[l] = i64(tm)
						next_i++
						refilled = true
						break
					}
					if !refilled {
						lane_idx[l] = -1
						active--
					}
				}
			}
		}

		for l := 0; l < 4; l++ {
			idx := lane_idx[l]
			if idx >= 0 && lane_pos[l] < lane_len[l] {
				base := l * 256
				mut pv_l := pv[l]
				mut mv_l := mv[l]
				mut sc_l := int(score[l])
				off_l := lane_off[l]
				for pos := lane_pos[l]; pos < lane_len[l]; pos++ {
					eq := peqs[base + int(texts[idx][off_l + pos])]
					pv_l, mv_l, sc_l = myers_step(eq, hb[l], pv_l, mv_l, sc_l)
				}
				out[idx] = sc_l
			}
		}
		return
	}

	if use_sse2 && n >= 2 {
		mut peqs := [512]u64{}
		mut hb := [2]u64{}
		mut lane_idx := [2]int{}
		mut lane_off := [2]int{}
		mut lane_pos := [2]int{}
		mut lane_len := [2]int{}
		mut pv := [2]u64{}
		mut mv := [2]u64{}
		mut score := [2]i64{}
		mut active := 0
		mut next_i := 0

		for active < 2 && next_i < n {
			pref, tm, tn := trim_affixes_u8(patterns[next_i], texts[next_i])
			if tm == 0 {
				out[next_i] = tn
				next_i++
				continue
			}
			if tn == 0 {
				out[next_i] = tm
				next_i++
				continue
			}
			base := active * 256
			unsafe {
				vmemset(&peqs[base], 0, 256 * int(sizeof(u64)))
			}
			for ci := 0; ci < tm; ci++ {
				peqs[base + int(patterns[next_i][pref + ci])] |= u64(1) << u64(ci)
			}
			hb[active] = u64(1) << u64(tm - 1)
			lane_idx[active] = next_i
			lane_off[active] = pref
			lane_pos[active] = 0
			lane_len[active] = tn
			pv[active] = ~u64(0)
			mv[active] = u64(0)
			score[active] = i64(tm)
			active++
			next_i++
		}

		for active == 2 {
			r0 := lane_len[0] - lane_pos[0]
			r1 := lane_len[1] - lane_pos[1]
			step := if r0 < r1 { r0 } else { r1 }
			unsafe {
				C.kernels_edit_simd_myers_step2_indep_sse2(&peqs[0], &peqs[256], &hb[0],
					&u8(texts[lane_idx[0]].data) + lane_off[0] + lane_pos[0], &u8(texts[lane_idx[1]].data) +
						lane_off[1] + lane_pos[1], u64(step), &pv[0], &mv[0], &score[0])
			}
			for l := 0; l < 2; l++ {
				lane_pos[l] += step
				if lane_pos[l] == lane_len[l] {
					out[lane_idx[l]] = int(score[l])
					mut refilled := false
					for next_i < n {
						pref, tm, tn := trim_affixes_u8(patterns[next_i], texts[next_i])
						if tm == 0 {
							out[next_i] = tn
							next_i++
							continue
						}
						if tn == 0 {
							out[next_i] = tm
							next_i++
							continue
						}
						base := l * 256
						unsafe {
							vmemset(&peqs[base], 0, 256 * int(sizeof(u64)))
						}
						for ci := 0; ci < tm; ci++ {
							peqs[base + int(patterns[next_i][pref + ci])] |= u64(1) << u64(ci)
						}
						hb[l] = u64(1) << u64(tm - 1)
						lane_idx[l] = next_i
						lane_off[l] = pref
						lane_pos[l] = 0
						lane_len[l] = tn
						pv[l] = ~u64(0)
						mv[l] = u64(0)
						score[l] = i64(tm)
						next_i++
						refilled = true
						break
					}
					if !refilled {
						lane_idx[l] = -1
						active--
					}
				}
			}
		}

		for l := 0; l < 2; l++ {
			idx := lane_idx[l]
			if idx >= 0 && lane_pos[l] < lane_len[l] {
				base := l * 256
				mut pv_l := pv[l]
				mut mv_l := mv[l]
				mut sc_l := int(score[l])
				off_l := lane_off[l]
				for pos := lane_pos[l]; pos < lane_len[l]; pos++ {
					eq := peqs[base + int(texts[idx][off_l + pos])]
					pv_l, mv_l, sc_l = myers_step(eq, hb[l], pv_l, mv_l, sc_l)
				}
				out[idx] = sc_l
			}
		}
		return
	}

	for i := 0; i < n; i++ {
		out[i] = myers_distance_u8(patterns[i], texts[i])!
	}
}

fn pairs_within_batch_with_mask(mut out []WithinOutcome, patterns [][]u8, texts [][]u8, max_dist int, mask u64, allow_simd bool) ! {
	if max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative max_dist')
	}
	if patterns.len != texts.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'patterns and texts length mismatch')
	}
	if out.len < patterns.len {
		return errors.new_literal(err_output_too_small, .invalid_input, 'output slice too small')
	}
	for pat in patterns {
		if pat.len > myers_max_pattern_len {
			return errors.new_literal(err_pattern_too_long, .invalid_input, 'myers pattern exceeds 64 symbols')
		}
	}
	n := patterns.len
	use_avx2 := allow_simd && (mask & edit_simd_mask_avx_avx2) == edit_simd_mask_avx_avx2
	use_sse2 := allow_simd && !use_avx2

	if use_avx2 && n >= 4 {
		mut peqs := [1024]u64{}
		mut hb := [4]u64{}
		mut lane_idx := [4]int{}
		mut lane_off := [4]int{}
		mut lane_pos := [4]int{}
		mut lane_len := [4]int{}
		mut pv := [4]u64{}
		mut mv := [4]u64{}
		mut score := [4]i64{}
		mut active := 0
		mut next_i := 0

		for active < 4 && next_i < n {
			if abs_diff_int(patterns[next_i].len, texts[next_i].len) > max_dist {
				out[next_i] = WithinOutcome{
					within:   false
					distance: 0
				}
				next_i++
				continue
			}
			pref, tm, tn := trim_affixes_u8(patterns[next_i], texts[next_i])
			if tm == 0 {
				out[next_i] = if tn <= max_dist {
					WithinOutcome{
						within:   true
						distance: tn
					}
				} else {
					WithinOutcome{
						within:   false
						distance: 0
					}
				}
				next_i++
				continue
			}
			if tn == 0 {
				out[next_i] = if tm <= max_dist {
					WithinOutcome{
						within:   true
						distance: tm
					}
				} else {
					WithinOutcome{
						within:   false
						distance: 0
					}
				}
				next_i++
				continue
			}
			if max_dist == 0 {
				out[next_i] = WithinOutcome{
					within:   false
					distance: 0
				}
				next_i++
				continue
			}
			base := active * 256
			unsafe {
				vmemset(&peqs[base], 0, 256 * int(sizeof(u64)))
			}
			for ci := 0; ci < tm; ci++ {
				peqs[base + int(patterns[next_i][pref + ci])] |= u64(1) << u64(ci)
			}
			hb[active] = u64(1) << u64(tm - 1)
			lane_idx[active] = next_i
			lane_off[active] = pref
			lane_pos[active] = 0
			lane_len[active] = tn
			pv[active] = ~u64(0)
			mv[active] = u64(0)
			score[active] = i64(tm)
			active++
			next_i++
		}

		for active == 4 {
			mut step := lane_len[0] - lane_pos[0]
			for l := 1; l < 4; l++ {
				rem := lane_len[l] - lane_pos[l]
				if rem < step {
					step = rem
				}
			}
			unsafe {
				C.kernels_edit_simd_myers_step4_indep_avx2(&peqs[0], &peqs[256], &peqs[512],
					&peqs[768], &hb[0], &u8(texts[lane_idx[0]].data) + lane_off[0] + lane_pos[0],
					&u8(texts[lane_idx[1]].data) + lane_off[1] + lane_pos[1], &u8(texts[lane_idx[2]].data) +
						lane_off[2] + lane_pos[2], &u8(texts[lane_idx[3]].data) + lane_off[3] +
						lane_pos[3], u64(step), &pv[0], &mv[0], &score[0])
			}
			for l := 0; l < 4; l++ {
				lane_pos[l] += step
				rem_l := lane_len[l] - lane_pos[l]
				sc_l := int(score[l])
				done := lane_pos[l] == lane_len[l]
				pruned := !done && sc_l > max_dist && sc_l - max_dist > rem_l
				if done || pruned {
					out[lane_idx[l]] = if done && sc_l <= max_dist {
						WithinOutcome{
							within:   true
							distance: sc_l
						}
					} else {
						WithinOutcome{
							within:   false
							distance: 0
						}
					}
					mut refilled := false
					for next_i < n {
						if abs_diff_int(patterns[next_i].len, texts[next_i].len) > max_dist {
							out[next_i] = WithinOutcome{
								within:   false
								distance: 0
							}
							next_i++
							continue
						}
						pref, tm, tn := trim_affixes_u8(patterns[next_i], texts[next_i])
						if tm == 0 {
							out[next_i] = if tn <= max_dist {
								WithinOutcome{
									within:   true
									distance: tn
								}
							} else {
								WithinOutcome{
									within:   false
									distance: 0
								}
							}
							next_i++
							continue
						}
						if tn == 0 {
							out[next_i] = if tm <= max_dist {
								WithinOutcome{
									within:   true
									distance: tm
								}
							} else {
								WithinOutcome{
									within:   false
									distance: 0
								}
							}
							next_i++
							continue
						}
						if max_dist == 0 {
							out[next_i] = WithinOutcome{
								within:   false
								distance: 0
							}
							next_i++
							continue
						}
						base := l * 256
						unsafe {
							vmemset(&peqs[base], 0, 256 * int(sizeof(u64)))
						}
						for ci := 0; ci < tm; ci++ {
							peqs[base + int(patterns[next_i][pref + ci])] |= u64(1) << u64(ci)
						}
						hb[l] = u64(1) << u64(tm - 1)
						lane_idx[l] = next_i
						lane_off[l] = pref
						lane_pos[l] = 0
						lane_len[l] = tn
						pv[l] = ~u64(0)
						mv[l] = u64(0)
						score[l] = i64(tm)
						next_i++
						refilled = true
						break
					}
					if !refilled {
						lane_idx[l] = -1
						active--
					}
				}
			}
		}

		for l := 0; l < 4; l++ {
			idx := lane_idx[l]
			if idx >= 0 && lane_pos[l] < lane_len[l] {
				base := l * 256
				mut pv_l := pv[l]
				mut mv_l := mv[l]
				mut sc_l := int(score[l])
				off_l := lane_off[l]
				for pos := lane_pos[l]; pos < lane_len[l]; pos++ {
					eq := peqs[base + int(texts[idx][off_l + pos])]
					pv_l, mv_l, sc_l = myers_step(eq, hb[l], pv_l, mv_l, sc_l)
				}
				out[idx] = if sc_l <= max_dist {
					WithinOutcome{
						within:   true
						distance: sc_l
					}
				} else {
					WithinOutcome{
						within:   false
						distance: 0
					}
				}
			}
		}
		return
	}

	if use_sse2 && n >= 2 {
		mut peqs := [512]u64{}
		mut hb := [2]u64{}
		mut lane_idx := [2]int{}
		mut lane_off := [2]int{}
		mut lane_pos := [2]int{}
		mut lane_len := [2]int{}
		mut pv := [2]u64{}
		mut mv := [2]u64{}
		mut score := [2]i64{}
		mut active := 0
		mut next_i := 0

		for active < 2 && next_i < n {
			if abs_diff_int(patterns[next_i].len, texts[next_i].len) > max_dist {
				out[next_i] = WithinOutcome{
					within:   false
					distance: 0
				}
				next_i++
				continue
			}
			pref, tm, tn := trim_affixes_u8(patterns[next_i], texts[next_i])
			if tm == 0 {
				out[next_i] = if tn <= max_dist {
					WithinOutcome{
						within:   true
						distance: tn
					}
				} else {
					WithinOutcome{
						within:   false
						distance: 0
					}
				}
				next_i++
				continue
			}
			if tn == 0 {
				out[next_i] = if tm <= max_dist {
					WithinOutcome{
						within:   true
						distance: tm
					}
				} else {
					WithinOutcome{
						within:   false
						distance: 0
					}
				}
				next_i++
				continue
			}
			if max_dist == 0 {
				out[next_i] = WithinOutcome{
					within:   false
					distance: 0
				}
				next_i++
				continue
			}
			base := active * 256
			unsafe {
				vmemset(&peqs[base], 0, 256 * int(sizeof(u64)))
			}
			for ci := 0; ci < tm; ci++ {
				peqs[base + int(patterns[next_i][pref + ci])] |= u64(1) << u64(ci)
			}
			hb[active] = u64(1) << u64(tm - 1)
			lane_idx[active] = next_i
			lane_off[active] = pref
			lane_pos[active] = 0
			lane_len[active] = tn
			pv[active] = ~u64(0)
			mv[active] = u64(0)
			score[active] = i64(tm)
			active++
			next_i++
		}

		for active == 2 {
			r0 := lane_len[0] - lane_pos[0]
			r1 := lane_len[1] - lane_pos[1]
			step := if r0 < r1 { r0 } else { r1 }
			unsafe {
				C.kernels_edit_simd_myers_step2_indep_sse2(&peqs[0], &peqs[256], &hb[0],
					&u8(texts[lane_idx[0]].data) + lane_off[0] + lane_pos[0], &u8(texts[lane_idx[1]].data) +
						lane_off[1] + lane_pos[1], u64(step), &pv[0], &mv[0], &score[0])
			}
			for l := 0; l < 2; l++ {
				lane_pos[l] += step
				rem_l := lane_len[l] - lane_pos[l]
				sc_l := int(score[l])
				done := lane_pos[l] == lane_len[l]
				pruned := !done && sc_l > max_dist && sc_l - max_dist > rem_l
				if done || pruned {
					out[lane_idx[l]] = if done && sc_l <= max_dist {
						WithinOutcome{
							within:   true
							distance: sc_l
						}
					} else {
						WithinOutcome{
							within:   false
							distance: 0
						}
					}
					mut refilled := false
					for next_i < n {
						if abs_diff_int(patterns[next_i].len, texts[next_i].len) > max_dist {
							out[next_i] = WithinOutcome{
								within:   false
								distance: 0
							}
							next_i++
							continue
						}
						pref, tm, tn := trim_affixes_u8(patterns[next_i], texts[next_i])
						if tm == 0 {
							out[next_i] = if tn <= max_dist {
								WithinOutcome{
									within:   true
									distance: tn
								}
							} else {
								WithinOutcome{
									within:   false
									distance: 0
								}
							}
							next_i++
							continue
						}
						if tn == 0 {
							out[next_i] = if tm <= max_dist {
								WithinOutcome{
									within:   true
									distance: tm
								}
							} else {
								WithinOutcome{
									within:   false
									distance: 0
								}
							}
							next_i++
							continue
						}
						if max_dist == 0 {
							out[next_i] = WithinOutcome{
								within:   false
								distance: 0
							}
							next_i++
							continue
						}
						base := l * 256
						unsafe {
							vmemset(&peqs[base], 0, 256 * int(sizeof(u64)))
						}
						for ci := 0; ci < tm; ci++ {
							peqs[base + int(patterns[next_i][pref + ci])] |= u64(1) << u64(ci)
						}
						hb[l] = u64(1) << u64(tm - 1)
						lane_idx[l] = next_i
						lane_off[l] = pref
						lane_pos[l] = 0
						lane_len[l] = tn
						pv[l] = ~u64(0)
						mv[l] = u64(0)
						score[l] = i64(tm)
						next_i++
						refilled = true
						break
					}
					if !refilled {
						lane_idx[l] = -1
						active--
					}
				}
			}
		}

		for l := 0; l < 2; l++ {
			idx := lane_idx[l]
			if idx >= 0 && lane_pos[l] < lane_len[l] {
				base := l * 256
				mut pv_l := pv[l]
				mut mv_l := mv[l]
				mut sc_l := int(score[l])
				off_l := lane_off[l]
				for pos := lane_pos[l]; pos < lane_len[l]; pos++ {
					eq := peqs[base + int(texts[idx][off_l + pos])]
					pv_l, mv_l, sc_l = myers_step(eq, hb[l], pv_l, mv_l, sc_l)
				}
				out[idx] = if sc_l <= max_dist {
					WithinOutcome{
						within:   true
						distance: sc_l
					}
				} else {
					WithinOutcome{
						within:   false
						distance: 0
					}
				}
			}
		}
		return
	}

	for i := 0; i < n; i++ {
		out[i] = myers_within_u8(patterns[i], texts[i], max_dist)!
	}
}

fn shared_distance_batch_impl(peq [256]u64, m int, initialized bool, mut out []int, texts [][]u8, mask u64, allow_simd bool) ! {
	if !initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized myers pattern')
	}
	if out.len < texts.len {
		return errors.new_literal(err_output_too_small, .invalid_input, 'output slice too small')
	}
	if m == 0 {
		for i, t in texts {
			out[i] = t.len
		}
		return
	}
	high_bit := u64(1) << u64(m - 1)
	use_avx2 := allow_simd && (mask & edit_simd_mask_avx_avx2) == edit_simd_mask_avx_avx2
	use_sse2 := allow_simd && !use_avx2

	if use_avx2 && texts.len >= 4 {
		mut lane_idx := [4]int{}
		mut lane_pos := [4]int{}
		mut lane_len := [4]int{}
		mut pv := [4]u64{}
		mut mv := [4]u64{}
		mut score := [4]i64{}
		mut active := 0
		mut next_i := 0

		for active < 4 && next_i < texts.len {
			t := texts[next_i]
			if t.len == 0 {
				out[next_i] = m
				next_i++
				continue
			}
			lane_idx[active] = next_i
			lane_pos[active] = 0
			lane_len[active] = t.len
			pv[active] = ~u64(0)
			mv[active] = u64(0)
			score[active] = i64(m)
			active++
			next_i++
		}

		for active == 4 {
			mut step := lane_len[0] - lane_pos[0]
			for l := 1; l < 4; l++ {
				rem := lane_len[l] - lane_pos[l]
				if rem < step {
					step = rem
				}
			}
			unsafe {
				C.kernels_edit_simd_myers_step4_shared_avx2(&peq[0], high_bit, &u8(texts[lane_idx[0]].data) +
					lane_pos[0], &u8(texts[lane_idx[1]].data) + lane_pos[1], &u8(texts[lane_idx[2]].data) +
					lane_pos[2], &u8(texts[lane_idx[3]].data) + lane_pos[3], u64(step),
					&pv[0], &mv[0], &score[0])
			}
			for l := 0; l < 4; l++ {
				lane_pos[l] += step
				if lane_pos[l] == lane_len[l] {
					out[lane_idx[l]] = int(score[l])
					mut refilled := false
					for next_i < texts.len {
						t := texts[next_i]
						if t.len == 0 {
							out[next_i] = m
							next_i++
							continue
						}
						lane_idx[l] = next_i
						lane_pos[l] = 0
						lane_len[l] = t.len
						pv[l] = ~u64(0)
						mv[l] = u64(0)
						score[l] = i64(m)
						next_i++
						refilled = true
						break
					}
					if !refilled {
						lane_idx[l] = -1
						active--
					}
				}
			}
		}

		for l := 0; l < 4; l++ {
			idx := lane_idx[l]
			if idx >= 0 && lane_pos[l] < lane_len[l] {
				mut pv_l := pv[l]
				mut mv_l := mv[l]
				mut sc_l := int(score[l])
				for pos := lane_pos[l]; pos < lane_len[l]; pos++ {
					pv_l, mv_l, sc_l = myers_step(peq[texts[idx][pos]], high_bit, pv_l,
						mv_l, sc_l)
				}
				out[idx] = sc_l
			}
		}
		return
	}

	if use_sse2 && texts.len >= 2 {
		shift_hi := u32(m - 1)
		mut lane_idx := [2]int{}
		mut lane_pos := [2]int{}
		mut lane_len := [2]int{}
		mut pv := [2]u64{}
		mut mv := [2]u64{}
		mut score := [2]i64{}
		mut active := 0
		mut next_i := 0

		for active < 2 && next_i < texts.len {
			t := texts[next_i]
			if t.len == 0 {
				out[next_i] = m
				next_i++
				continue
			}
			lane_idx[active] = next_i
			lane_pos[active] = 0
			lane_len[active] = t.len
			pv[active] = ~u64(0)
			mv[active] = u64(0)
			score[active] = i64(m)
			active++
			next_i++
		}

		for active == 2 {
			r0 := lane_len[0] - lane_pos[0]
			r1 := lane_len[1] - lane_pos[1]
			step := if r0 < r1 { r0 } else { r1 }
			unsafe {
				C.kernels_edit_simd_myers_step2_shared_sse2(&peq[0], high_bit, shift_hi,
					&u8(texts[lane_idx[0]].data) + lane_pos[0], &u8(texts[lane_idx[1]].data) +
						lane_pos[1], u64(step), &pv[0], &mv[0], &score[0])
			}
			for l := 0; l < 2; l++ {
				lane_pos[l] += step
				if lane_pos[l] == lane_len[l] {
					out[lane_idx[l]] = int(score[l])
					mut refilled := false
					for next_i < texts.len {
						t := texts[next_i]
						if t.len == 0 {
							out[next_i] = m
							next_i++
							continue
						}
						lane_idx[l] = next_i
						lane_pos[l] = 0
						lane_len[l] = t.len
						pv[l] = ~u64(0)
						mv[l] = u64(0)
						score[l] = i64(m)
						next_i++
						refilled = true
						break
					}
					if !refilled {
						lane_idx[l] = -1
						active--
					}
				}
			}
		}

		for l := 0; l < 2; l++ {
			idx := lane_idx[l]
			if idx >= 0 && lane_pos[l] < lane_len[l] {
				mut pv_l := pv[l]
				mut mv_l := mv[l]
				mut sc_l := int(score[l])
				for pos := lane_pos[l]; pos < lane_len[l]; pos++ {
					pv_l, mv_l, sc_l = myers_step(peq[texts[idx][pos]], high_bit, pv_l,
						mv_l, sc_l)
				}
				out[idx] = sc_l
			}
		}
		return
	}

	for i, t in texts {
		if t.len == 0 {
			out[i] = m
			continue
		}
		mut pv_l := ~u64(0)
		mut mv_l := u64(0)
		mut sc_l := m
		for b in t {
			pv_l, mv_l, sc_l = myers_step(peq[b], high_bit, pv_l, mv_l, sc_l)
		}
		out[i] = sc_l
	}
}

fn shared_within_batch_impl(peq [256]u64, m int, initialized bool, mut out []WithinOutcome, texts [][]u8, max_dist int, mask u64, allow_simd bool) ! {
	if !initialized {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized myers pattern')
	}
	if max_dist < 0 {
		return errors.new_literal(err_invalid_limit, .invalid_input, 'negative max_dist')
	}
	if out.len < texts.len {
		return errors.new_literal(err_output_too_small, .invalid_input, 'output slice too small')
	}
	if m == 0 {
		for i, t in texts {
			out[i] = if t.len <= max_dist {
				WithinOutcome{
					within:   true
					distance: t.len
				}
			} else {
				WithinOutcome{
					within:   false
					distance: 0
				}
			}
		}
		return
	}
	high_bit := u64(1) << u64(m - 1)
	use_avx2 := allow_simd && (mask & edit_simd_mask_avx_avx2) == edit_simd_mask_avx_avx2
	use_sse2 := allow_simd && !use_avx2

	if use_avx2 && texts.len >= 4 {
		mut lane_idx := [4]int{}
		mut lane_pos := [4]int{}
		mut lane_len := [4]int{}
		mut pv := [4]u64{}
		mut mv := [4]u64{}
		mut score := [4]i64{}
		mut active := 0
		mut next_i := 0

		for active < 4 && next_i < texts.len {
			t := texts[next_i]
			if abs_diff_int(m, t.len) > max_dist {
				out[next_i] = WithinOutcome{
					within:   false
					distance: 0
				}
				next_i++
				continue
			}
			if t.len == 0 {
				out[next_i] = WithinOutcome{
					within:   true
					distance: m
				}
				next_i++
				continue
			}
			lane_idx[active] = next_i
			lane_pos[active] = 0
			lane_len[active] = t.len
			pv[active] = ~u64(0)
			mv[active] = u64(0)
			score[active] = i64(m)
			active++
			next_i++
		}

		for active == 4 {
			mut step := lane_len[0] - lane_pos[0]
			for l := 1; l < 4; l++ {
				rem := lane_len[l] - lane_pos[l]
				if rem < step {
					step = rem
				}
			}
			unsafe {
				C.kernels_edit_simd_myers_step4_shared_avx2(&peq[0], high_bit, &u8(texts[lane_idx[0]].data) +
					lane_pos[0], &u8(texts[lane_idx[1]].data) + lane_pos[1], &u8(texts[lane_idx[2]].data) +
					lane_pos[2], &u8(texts[lane_idx[3]].data) + lane_pos[3], u64(step),
					&pv[0], &mv[0], &score[0])
			}
			for l := 0; l < 4; l++ {
				lane_pos[l] += step
				rem_l := lane_len[l] - lane_pos[l]
				sc_l := int(score[l])
				done := lane_pos[l] == lane_len[l]
				pruned := !done && sc_l > max_dist && sc_l - max_dist > rem_l
				if done || pruned {
					out[lane_idx[l]] = if done && sc_l <= max_dist {
						WithinOutcome{
							within:   true
							distance: sc_l
						}
					} else {
						WithinOutcome{
							within:   false
							distance: 0
						}
					}
					mut refilled := false
					for next_i < texts.len {
						t := texts[next_i]
						if abs_diff_int(m, t.len) > max_dist {
							out[next_i] = WithinOutcome{
								within:   false
								distance: 0
							}
							next_i++
							continue
						}
						if t.len == 0 {
							out[next_i] = WithinOutcome{
								within:   true
								distance: m
							}
							next_i++
							continue
						}
						lane_idx[l] = next_i
						lane_pos[l] = 0
						lane_len[l] = t.len
						pv[l] = ~u64(0)
						mv[l] = u64(0)
						score[l] = i64(m)
						next_i++
						refilled = true
						break
					}
					if !refilled {
						lane_idx[l] = -1
						active--
					}
				}
			}
		}

		for l := 0; l < 4; l++ {
			idx := lane_idx[l]
			if idx >= 0 && lane_pos[l] < lane_len[l] {
				mut pv_l := pv[l]
				mut mv_l := mv[l]
				mut sc_l := int(score[l])
				for pos := lane_pos[l]; pos < lane_len[l]; pos++ {
					pv_l, mv_l, sc_l = myers_step(peq[texts[idx][pos]], high_bit, pv_l,
						mv_l, sc_l)
				}
				out[idx] = if sc_l <= max_dist {
					WithinOutcome{
						within:   true
						distance: sc_l
					}
				} else {
					WithinOutcome{
						within:   false
						distance: 0
					}
				}
			}
		}
		return
	}

	if use_sse2 && texts.len >= 2 {
		shift_hi := u32(m - 1)
		mut lane_idx := [2]int{}
		mut lane_pos := [2]int{}
		mut lane_len := [2]int{}
		mut pv := [2]u64{}
		mut mv := [2]u64{}
		mut score := [2]i64{}
		mut active := 0
		mut next_i := 0

		for active < 2 && next_i < texts.len {
			t := texts[next_i]
			if abs_diff_int(m, t.len) > max_dist {
				out[next_i] = WithinOutcome{
					within:   false
					distance: 0
				}
				next_i++
				continue
			}
			if t.len == 0 {
				out[next_i] = WithinOutcome{
					within:   true
					distance: m
				}
				next_i++
				continue
			}
			lane_idx[active] = next_i
			lane_pos[active] = 0
			lane_len[active] = t.len
			pv[active] = ~u64(0)
			mv[active] = u64(0)
			score[active] = i64(m)
			active++
			next_i++
		}

		for active == 2 {
			r0 := lane_len[0] - lane_pos[0]
			r1 := lane_len[1] - lane_pos[1]
			step := if r0 < r1 { r0 } else { r1 }
			unsafe {
				C.kernels_edit_simd_myers_step2_shared_sse2(&peq[0], high_bit, shift_hi,
					&u8(texts[lane_idx[0]].data) + lane_pos[0], &u8(texts[lane_idx[1]].data) +
						lane_pos[1], u64(step), &pv[0], &mv[0], &score[0])
			}
			for l := 0; l < 2; l++ {
				lane_pos[l] += step
				rem_l := lane_len[l] - lane_pos[l]
				sc_l := int(score[l])
				done := lane_pos[l] == lane_len[l]
				pruned := !done && sc_l > max_dist && sc_l - max_dist > rem_l
				if done || pruned {
					out[lane_idx[l]] = if done && sc_l <= max_dist {
						WithinOutcome{
							within:   true
							distance: sc_l
						}
					} else {
						WithinOutcome{
							within:   false
							distance: 0
						}
					}
					mut refilled := false
					for next_i < texts.len {
						t := texts[next_i]
						if abs_diff_int(m, t.len) > max_dist {
							out[next_i] = WithinOutcome{
								within:   false
								distance: 0
							}
							next_i++
							continue
						}
						if t.len == 0 {
							out[next_i] = WithinOutcome{
								within:   true
								distance: m
							}
							next_i++
							continue
						}
						lane_idx[l] = next_i
						lane_pos[l] = 0
						lane_len[l] = t.len
						pv[l] = ~u64(0)
						mv[l] = u64(0)
						score[l] = i64(m)
						next_i++
						refilled = true
						break
					}
					if !refilled {
						lane_idx[l] = -1
						active--
					}
				}
			}
		}

		for l := 0; l < 2; l++ {
			idx := lane_idx[l]
			if idx >= 0 && lane_pos[l] < lane_len[l] {
				mut pv_l := pv[l]
				mut mv_l := mv[l]
				mut sc_l := int(score[l])
				for pos := lane_pos[l]; pos < lane_len[l]; pos++ {
					pv_l, mv_l, sc_l = myers_step(peq[texts[idx][pos]], high_bit, pv_l,
						mv_l, sc_l)
				}
				out[idx] = if sc_l <= max_dist {
					WithinOutcome{
						within:   true
						distance: sc_l
					}
				} else {
					WithinOutcome{
						within:   false
						distance: 0
					}
				}
			}
		}
		return
	}

	for i, t in texts {
		if abs_diff_int(m, t.len) > max_dist {
			out[i] = WithinOutcome{
				within:   false
				distance: 0
			}
			continue
		}
		if t.len == 0 {
			out[i] = WithinOutcome{
				within:   true
				distance: m
			}
			continue
		}
		mut pv_l := ~u64(0)
		mut mv_l := u64(0)
		mut sc_l := m
		mut pruned := false
		for j := 0; j < t.len; j++ {
			pv_l, mv_l, sc_l = myers_step(peq[t[j]], high_bit, pv_l, mv_l, sc_l)
			rem := t.len - 1 - j
			if sc_l > max_dist && sc_l - max_dist > rem {
				pruned = true
				break
			}
		}
		out[i] = if !pruned && sc_l <= max_dist {
			WithinOutcome{
				within:   true
				distance: sc_l
			}
		} else {
			WithinOutcome{
				within:   false
				distance: 0
			}
		}
	}
}

fn (p &MyersPatternU8) distance_batch_with_mask(mut out []int, texts [][]u8, mask u64, allow_simd bool) ! {
	shared_distance_batch_impl(p.peq, p.pat_len, p.initialized, mut out, texts, mask,
		allow_simd)!
}

fn (p &MyersPatternU8) within_batch_with_mask(mut out []WithinOutcome, texts [][]u8, max_dist int, mask u64, allow_simd bool) ! {
	shared_within_batch_impl(p.peq, p.pat_len, p.initialized, mut out, texts, max_dist,
		mask, allow_simd)!
}

// distance_batch_into computes exact Levenshtein distances from compiled pattern p to every
// text in texts into out[..texts.len] using multi-lane AVX2/SSE2 SIMD with scalar fallback.
// 0 heap allocations; on error (err_uninitialized or err_output_too_small), out is untouched.
pub fn (p &MyersPatternU8) distance_batch_into(mut out []int, texts [][]u8) ! {
	shared_distance_batch_impl(p.peq, p.pat_len, p.initialized, mut out, texts, cpu.host_dispatch_mask(),
		cpu.simd_compiled())!
}

// within_batch_into checks whether each text in texts is within max_dist edits of compiled
// pattern p into out[..texts.len] using multi-lane AVX2/SSE2 SIMD with scalar fallback.
// 0 heap allocations; on error, out is left completely unchanged.
pub fn (p &MyersPatternU8) within_batch_into(mut out []WithinOutcome, texts [][]u8, max_dist int) ! {
	shared_within_batch_impl(p.peq, p.pat_len, p.initialized, mut out, texts, max_dist,
		cpu.host_dispatch_mask(), cpu.simd_compiled())!
}

// myers_distance_u8_batch_into computes exact Levenshtein distances for independent pairs
// (patterns[i], texts[i]) (each pattern.len <= 64) into out[..patterns.len] using multi-lane
// AVX2/SSE2 SIMD with scalar fallback (0 heap allocations; atomic on error).
pub fn myers_distance_u8_batch_into(mut out []int, patterns [][]u8, texts [][]u8) ! {
	pairs_distance_batch_with_mask(mut out, patterns, texts, cpu.host_dispatch_mask(),
		cpu.simd_compiled())!
}

// myers_within_u8_batch_into evaluates threshold-bounded Levenshtein distance for independent
// pairs (patterns[i], texts[i]) (each pattern.len <= 64) into out[..patterns.len] using
// multi-lane AVX2/SSE2 SIMD with scalar fallback (0 heap allocations; atomic on error).
pub fn myers_within_u8_batch_into(mut out []WithinOutcome, patterns [][]u8, texts [][]u8, max_dist int) ! {
	pairs_within_batch_with_mask(mut out, patterns, texts, max_dist, cpu.host_dispatch_mask(),
		cpu.simd_compiled())!
}
