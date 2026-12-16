module stats

import base.errors
import kernels.random
import math

fn oracle_variance(xs []f64, ddof int) f64 {
	mut sum := 0.0
	for x in xs {
		sum += x
	}
	mean := sum / f64(xs.len)
	mut ss := 0.0
	for x in xs {
		d := x - mean
		ss += d * d
	}
	return ss / f64(xs.len - ddof)
}

fn test_law_moments_parallel_merge_matches_single_pass() ! {
	mut rng := random.seeded(random.seed_from_u64(0x12345678), .xoshiro256ss_v1)!
	mut all := []f64{len: 200}
	defer {
		unsafe { all.free() }
	}
	for i in 0 .. 200 {
		all[i] = rng.normal(50.0, 12.0)!
	}

	mut single := new_moments(.reject)!
	for x in all {
		single.add(x)!
	}

	mut left := new_moments(.reject)!
	mut right := new_moments(.reject)!
	for i in 0 .. 73 {
		left.add(all[i])!
	}
	for i in 73 .. 200 {
		right.add(all[i])!
	}
	merged := left.merge(right)!
	assert merged.count() == single.count()
	assert math.abs(merged.mean()! - single.mean()!) <= 1e-11
	assert math.abs(merged.variance(1)! - oracle_variance(all, 1)) <= 1e-9
	assert merged.min()! == single.min()!
	assert merged.max()! == single.max()!
}

fn test_law_histogram_conservation() ! {
	edges := [-10.0, -2.5, 0.0, 2.5, 10.0]
	defer {
		unsafe { edges.free() }
	}
	mut h := new_histogram(edges, .count_extremes)!
	defer {
		h.destroy()
	}
	mut rng := random.seeded(random.seed_from_u64(99), .pcg32_v1)!
	for _ in 0 .. 500 {
		v := rng.uniform_f64(-15.0, 15.0)!
		h.observe(v)!
	}
	mut bin_sum := u64(0)
	for i in 0 .. h.bucket_count() {
		bin_sum += h.bin_count(i)!
	}
	assert h.underflow() + bin_sum + h.overflow() == h.total()
	assert h.total() == 500
}

fn test_law_quantile_monotonicity_and_nominal_error() ! {
	mut q := new_quantile_sketch(QuantileConfig{ k: 128, seed: 2026 })!
	defer {
		q.destroy()
	}
	n := 2000
	mut rng := random.seeded(random.seed_from_u64(777), .xoshiro256ss_v1)!
	mut perm := []int{len: n}
	defer {
		unsafe { perm.free() }
	}
	for i in 0 .. n {
		perm[i] = i
	}
	for i := n - 1; i > 0; i-- {
		j := int(rng.next_u64_bounded(u64(i + 1))!)
		tmp := perm[i]
		perm[i] = perm[j]
		perm[j] = tmp
	}
	for i in 0 .. n {
		q.observe(f64(perm[i]))!
	}
	assert !q.is_exact()
	eps := q.nominal_rank_error()
	assert eps > 0.0
	mut prev := q.estimate(0.0)!
	qs := [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
	defer {
		unsafe { qs.free() }
	}
	for qv in qs {
		est := q.estimate(qv)!
		assert est >= prev
		prev = est
		true_rank := est / f64(n)
		assert math.abs(true_rank - qv) <= eps * 2.0 + 0.01
	}
}

fn test_law_ols_error_codes_and_atomicity() ! {
	opts_unset := FitOptions{
		rank_tol:    0.0
		rank_policy: .unset
	}
	x := [1.0, 2.0]
	y := [3.0, 4.0]
	bad_y := [3.0, math.nan()]
	defer {
		unsafe {
			x.free()
			y.free()
			bad_y.free()
		}
	}
	if _ := fit_linear(x, y, opts_unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	opts_ok := FitOptions{
		rank_tol:    1e-12
		rank_policy: .require_full_rank
	}
	if _ := fit_linear(x, bad_y, opts_ok) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
}

fn test_law_ddsketch_uncollapsed_all_ranks_and_merge_associativity() ! {
	alpha := 0.01
	gz := 1e-6
	cfg := DDSketchConfig{
		alpha:             alpha
		gamma_zero:        gz
		max_bins:          4096
		collapse_policy:   .collapse_lowest
		non_finite_policy: .reject
	}
	mut single := new_ddsketch(cfg)!
	mut part_a1 := new_ddsketch(cfg)!
	mut part_b1 := new_ddsketch(cfg)!
	mut part_c1 := new_ddsketch(cfg)!
	mut part_a2 := new_ddsketch(cfg)!
	mut part_b2 := new_ddsketch(cfg)!
	mut part_c2 := new_ddsketch(cfg)!
	defer {
		single.destroy()
		part_a1.destroy()
		part_b1.destroy()
		part_c1.destroy()
		part_a2.destroy()
		part_b2.destroy()
		part_c2.destroy()
	}

	n := 600
	mut rng := random.seeded(random.seed_from_u64(0xdd5ce7c4), .xoshiro256ss_v1)!
	mut exact := []f64{len: n}
	defer {
		unsafe { exact.free() }
	}
	for i := 0; i < n; i++ {
		u := rng.next_f64_unit()!
		mut v := 0.0
		if i % 15 == 0 {
			v = (u - 0.5) * gz
		} else {
			// Wide non-collapsed range: ~1e-4 to ~1.6e5 (mixed signs).
			v = math.exp((u * 21.0) - 9.0)
			if i % 3 == 0 {
				v = -v
			}
		}
		exact[i] = v
		single.add(v)!
		if i < 200 {
			part_a1.add(v)!
			part_a2.add(v)!
		} else if i < 400 {
			part_b1.add(v)!
			part_b2.add(v)!
		} else {
			part_c1.add(v)!
			part_c2.add(v)!
		}
	}

	// Verify BOTH merge trees: ((A + B) + C) and (A + (B + C)) match single-pass!
	part_a1.merge(&part_b1)!
	part_a1.merge(&part_c1)!
	part_b2.merge(&part_c2)!
	part_a2.merge(&part_b2)!

	assert single.collapsed_bins() == 0
	assert part_a1.collapsed_bins() == 0
	assert part_a2.collapsed_bins() == 0
	assert part_a1.count() == single.count() && part_a2.count() == single.count()
	assert part_a1.min()! == single.min()! && part_a2.min()! == single.min()!
	assert part_a1.max()! == single.max()! && part_a2.max()! == single.max()!

	sort_f64_in_place(mut exact)
	mut prev_est := single.quantile(0.0)!
	mut checked_nonzero := 0
	mut checked_zero := 0
	for r := 1; r <= n; r++ {
		// Interior rank probe guarantees exact ceil(q * n) == r without float boundary ambiguity.
		q := (f64(r) - 0.5) / f64(n)
		est_res := single.quantile_estimate(q)!
		est_l := part_a1.quantile_estimate(q)!
		est_r := part_a2.quantile_estimate(q)!
		assert !est_res.in_collapsed_region
		assert !est_l.in_collapsed_region
		assert !est_r.in_collapsed_region
		est := est_res.value
		assert est >= prev_est
		prev_est = est
		truth := exact[r - 1]
		if math.abs(truth) <= gz {
			assert est == 0.0
			checked_zero++
		} else {
			rel := math.abs(est - truth) / math.abs(truth)
			assert rel <= alpha + 1e-9
			checked_nonzero++
		}
		assert math.abs(est_l.value - est) <= 1e-12 * math.abs(est) + 1e-15
		assert math.abs(est_r.value - est) <= 1e-12 * math.abs(est) + 1e-15
	}
	assert checked_nonzero > 500
	assert checked_zero > 20
}

fn test_law_ddsketch_collapse_extremes_and_subnormals() ! {
	alpha := 0.05
	min_gz := ddsketch_min_gamma_zero(alpha)!
	mut d_lo := new_ddsketch(DDSketchConfig{
		alpha:             alpha
		gamma_zero:        min_gz
		max_bins:          16
		collapse_policy:   .collapse_lowest
		non_finite_policy: .reject
	})!
	mut d_hi := new_ddsketch(DDSketchConfig{
		alpha:             alpha
		gamma_zero:        min_gz
		max_bins:          16
		collapse_policy:   .collapse_highest
		non_finite_policy: .reject
	})!
	defer {
		d_lo.destroy()
		d_hi.destroy()
	}

	samples := [-math.max_f64, -1e100, -10.0, -5e-324, 0.0, 5e-324, min_gz * 1.1, 10.0, 1e100,
		math.max_f64]
	defer {
		unsafe { samples.free() }
	}
	for v in samples {
		d_lo.add(v)!
		d_hi.add(v)!
	}
	assert d_lo.collapsed_bins() > 0
	assert d_hi.collapsed_bins() > 0

	// Under .collapse_lowest, extreme high tails (+max_f64 and -max_f64) remain uncollapsed & accurate.
	e_max := d_lo.quantile_estimate(0.95)!
	assert !e_max.in_collapsed_region
	assert math.abs(e_max.value - math.max_f64) / math.max_f64 <= alpha + 1e-9
	e_min := d_lo.quantile_estimate(0.05)!
	assert !e_min.in_collapsed_region
	assert math.abs(e_min.value + math.max_f64) / math.max_f64 <= alpha + 1e-9

	// Zero region (ranks 4,5,6 -> subnormals & 0.0) returns exact 0.0.
	assert d_lo.quantile(0.45)! == 0.0
	assert d_lo.quantile(0.55)! == 0.0

	// Under .collapse_highest, smallest non-zero positive value (min_gz * 1.1) stays uncollapsed & accurate.
	e_small := d_hi.quantile_estimate(0.65)!
	assert !e_small.in_collapsed_region
	assert math.abs(e_small.value - min_gz * 1.1) / (min_gz * 1.1) <= alpha + 1e-9
	e_tail := d_hi.quantile_estimate(0.95)!
	assert e_tail.in_collapsed_region
}
