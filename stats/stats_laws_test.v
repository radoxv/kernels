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
