module stats

import base.errors
import math

fn approx_eq(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_moments_welford_merge_and_overflow() ! {
	uninit := Moments{}
	assert !uninit.is_valid()
	if _ := uninit.mean() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if _ := uninit.min() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if _ := uninit.max() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
	if _ := uninit.variance(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	if _ := new_moments(.unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}

	mut a := new_moments(.reject)!
	assert a.is_valid()
	assert a.policy() == .reject
	assert a.count() == 0
	if _ := a.mean() {
		assert false
	} else {
		assert errors.code_of(err) == err_empty_input
		errors.destroy_error(err)
	}

	samples_a := [2.0, 4.0, 4.0, 4.0]
	samples_b := [5.0, 5.0, 7.0, 9.0]
	defer {
		unsafe {
			samples_a.free()
			samples_b.free()
		}
	}
	for x in samples_a {
		a.add(x)!
	}
	// Error-atomic rejection of NaN/Inf under .reject
	if _ := a.add(math.nan()) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := a.add(math.inf(1)) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert a.count() == 4

	mut b := new_moments(.reject)!
	for x in samples_b {
		b.add(x)!
	}
	merged := a.merge(b)!
	assert merged.count() == 8
	assert approx_eq(merged.mean()!, 5.0, 1e-12)
	assert approx_eq(merged.variance(0)!, 4.0, 1e-12)
	assert approx_eq(merged.std_dev(0)!, 2.0, 1e-12)
	assert merged.min()! == 2.0
	assert merged.max()! == 9.0

	// ddof bounds
	if _ := merged.variance(-1) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_ddof
		errors.destroy_error(err)
	}
	if _ := merged.variance(8) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_ddof
		errors.destroy_error(err)
	}

	// Policy mismatch on merge
	prop := new_moments(.propagate)!
	if _ := a.merge(prop) {
		assert false
	} else {
		assert errors.code_of(err) == err_policy_mismatch
		errors.destroy_error(err)
	}

	// u64 count overflow on add and merge
	mut full := Moments{
		pol:         .reject
		initialized: true
		n:           max_u64
		mean_val:    1.0
	}
	if _ := full.add(1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	half_plus := Moments{
		pol:         .reject
		initialized: true
		n:           max_u64 / 2 + 1
		mean_val:    1.0
	}
	if _ := half_plus.merge(half_plus) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
}

fn test_histogram_bins_atomicity_and_merge() ! {
	edges := [0.0, 10.0, 20.0]
	bad_edges_short := [1.0]
	bad_edges_order := [0.0, 5.0, 5.0]
	bad_edges_nan := [0.0, math.nan(), 10.0]
	defer {
		unsafe {
			edges.free()
			bad_edges_short.free()
			bad_edges_order.free()
			bad_edges_nan.free()
		}
	}
	if _ := new_histogram(edges, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	if _ := new_histogram(bad_edges_short, .count_extremes) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_edges
		errors.destroy_error(err)
	}
	if _ := new_histogram(bad_edges_order, .count_extremes) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_edges
		errors.destroy_error(err)
	}
	if _ := new_histogram(bad_edges_nan, .count_extremes) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_edges
		errors.destroy_error(err)
	}

	mut h1 := new_histogram(edges, .count_extremes)!
	defer {
		h1.destroy()
	}
	samples := [-1.0, 0.0, 9.99, 10.0, 20.0, 25.0]
	defer {
		unsafe { samples.free() }
	}
	for x in samples {
		h1.observe(x)!
	}
	assert h1.bucket_count() == 2
	assert h1.underflow() == 1
	assert h1.bin_count(0)! == 2
	assert h1.bin_count(1)! == 1
	assert h1.overflow() == 2
	assert h1.total() == 6

	mut h2 := new_histogram(edges, .count_extremes)!
	defer {
		h2.destroy()
	}
	for x in samples {
		h2.observe(x)!
	}
	h1.merge(&h2)!
	assert h1.total() == 12
	assert h1.underflow() == 2
	assert h1.bin_count(0)! == 4
	assert h1.bin_count(1)! == 2
	assert h1.overflow() == 4

	// Out-of-range reject and NaN rejection atomicity
	mut hr := new_histogram(edges, .reject)!
	defer {
		hr.destroy()
	}
	hr.observe(-0.0)!
	assert hr.bin_count(0)! == 1
	if _ := hr.observe(20.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_range
		errors.destroy_error(err)
	}
	if _ := hr.observe(math.nan()) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert hr.underflow() == 0
	assert hr.bin_count(0)! == 1
	assert hr.bin_count(1)! == 0
	assert hr.overflow() == 0
	assert hr.total() == 1

	// Policy mismatch & destroy idempotence
	if _ := hr.merge(&h2) {
		assert false
	} else {
		assert errors.code_of(err) == err_policy_mismatch
		errors.destroy_error(err)
	}
	hr.destroy()
	hr.destroy()
	assert !hr.is_valid()
}

fn test_quantile_sketch_exact_compacted_and_merge() ! {
	if _ := new_quantile_sketch(QuantileConfig{ k: 4, seed: 1 }) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_config
		errors.destroy_error(err)
	}

	mut q_exact := new_quantile_sketch(QuantileConfig{ k: 16, seed: 42 })!
	defer {
		q_exact.destroy()
	}
	exact_samples := [50.0, 10.0, 40.0, 20.0, 30.0]
	defer {
		unsafe { exact_samples.free() }
	}
	for x in exact_samples {
		q_exact.observe(x)!
	}
	assert q_exact.is_exact()
	assert q_exact.nominal_rank_error() == 0.0
	assert q_exact.estimate(0.5)! == 30.0
	assert q_exact.estimate(0.0)! == 10.0
	assert q_exact.estimate(1.0)! == 50.0

	if _ := q_exact.estimate(1.5) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_range
		errors.destroy_error(err)
	}
	if _ := q_exact.observe(math.nan()) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// Compacted KLL and merge
	mut qa := new_quantile_sketch(QuantileConfig{ k: 32, seed: 7 })!
	mut qb := new_quantile_sketch(QuantileConfig{ k: 32, seed: 11 })!
	defer {
		qa.destroy()
		qb.destroy()
	}
	for i in 0 .. 256 {
		qa.observe(f64(i))!
		qb.observe(f64(i + 256))!
	}
	assert !qa.is_exact()
	assert qa.nominal_rank_error() > 0.0
	qa.merge(&qb)!
	assert qa.count() == 512
	p10 := qa.estimate(0.1)!
	p50 := qa.estimate(0.5)!
	p90 := qa.estimate(0.9)!
	assert p10 <= p50 && p50 <= p90
	assert math.abs(p50 - 256.0) <= 64.0

	qa.destroy()
	qa.destroy()
	assert !qa.is_valid()
}

fn test_fit_linear_and_fit_ols() ! {
	x := [0.0, 1.0, 2.0, 3.0]
	y := [2.0, 5.0, 8.0, 11.0]
	y_const := [7.0, 7.0, 7.0, 7.0]
	defer {
		unsafe {
			x.free()
			y.free()
			y_const.free()
		}
	}
	opts_req := FitOptions{
		rank_tol:    1e-12
		rank_policy: .require_full_rank
	}
	lin := fit_linear(x, y, opts_req)!
	assert lin.rank == 2
	assert lin.is_full_rank
	assert approx_eq(lin.intercept, 2.0, 1e-10)
	assert approx_eq(lin.slope, 3.0, 1e-10)
	assert approx_eq(lin.r_squared, 1.0, 1e-10)

	lin_c := fit_linear(x, y_const, opts_req)!
	assert approx_eq(lin_c.r_squared, 1.0, 1e-12)

	// Multi-column OLS exact recovery: y = 1 + 2*x1 - 3*x2
	design := [
		1.0,
		0.0,
		0.0,
		1.0,
		1.0,
		0.0,
		1.0,
		0.0,
		1.0,
		1.0,
		1.0,
		1.0,
		1.0,
		2.0,
		1.0,
	]
	y_ols := [1.0, 3.0, -2.0, 0.0, 2.0]
	defer {
		unsafe {
			design.free()
			y_ols.free()
		}
	}
	mut fit := fit_ols(design, 5, 3, y_ols, opts_req)!
	defer {
		fit.destroy()
	}
	assert fit.is_valid()
	assert fit.rank == 3
	assert fit.is_full_rank
	assert approx_eq(fit.coeff_at(0)!, 1.0, 1e-10)
	assert approx_eq(fit.coeff_at(1)!, 2.0, 1e-10)
	assert approx_eq(fit.coeff_at(2)!, -3.0, 1e-10)

	// Leading zero column [[0, 1], [0, 0]] with y = [3, 0]
	lz_design := [0.0, 1.0, 0.0, 0.0]
	lz_y := [3.0, 0.0]
	defer {
		unsafe {
			lz_design.free()
			lz_y.free()
		}
	}
	if _ := fit_ols(lz_design, 2, 2, lz_y, opts_req) {
		assert false
	} else {
		assert errors.code_of(err) == err_rank_deficient
		errors.destroy_error(err)
	}
	opts_diag := FitOptions{
		rank_tol:    1e-12
		rank_policy: .diagnose_rank
	}
	mut lz_fit := fit_ols(lz_design, 2, 2, lz_y, opts_diag)!
	defer {
		lz_fit.destroy()
	}
	assert lz_fit.rank == 1
	assert !lz_fit.is_full_rank
	assert approx_eq(lz_fit.coeff_at(0)!, 0.0, 1e-12)
	assert approx_eq(lz_fit.coeff_at(1)!, 3.0, 1e-12)

	lz_fit.destroy()
	lz_fit.destroy()
	assert !lz_fit.is_valid()
}

fn test_phase4_overflow_scale_and_leak_regressions() ! {
	// Moments.add overflow-safe mean update (1.7e308 + -1.7e308)
	mut m_prop := new_moments(.propagate)!
	m_prop.add(1.7e308)!
	m_prop.add(-1.7e308)!
	assert m_prop.mean()! == 0.0

	mut m_rej := new_moments(.reject)!
	m_rej.add(1.7e308)!
	if _ := m_rej.add(-1.7e308) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert m_rej.count() == 1
	assert m_rej.mean()! == 1.7e308

	// Moments.merge overflow-safe cross term on 0.0 and 2^512
	mut m0 := new_moments(.reject)!
	m0.add(0.0)!
	mut m1 := new_moments(.reject)!
	m1.add(math.pow(2.0, 512.0))!
	merged := m0.merge(m1)!
	assert merged.count() == 2
	assert merged.variance(0)! == math.pow(2.0, 1022.0)

	// fit_ols at 1e308 scale (normalized Householder reflector)
	d_huge := [1e308]
	y_one := [1.0]
	defer {
		unsafe {
			d_huge.free()
			y_one.free()
		}
	}
	mut fit_huge := fit_ols(d_huge, 1, 1, y_one, FitOptions{
		rank_tol:    1e-12
		rank_policy: .require_full_rank
	})!
	defer {
		fit_huge.destroy()
	}
	assert fit_huge.rank == 1
	assert math.is_finite(fit_huge.coeff_at(0)!)
	assert approx_eq(d_huge[0] * fit_huge.coeff_at(0)!, 1.0, 1e-12)

	// fit_ols scale-invariant r_squared at 2^600 and 2^-600
	d_r2 := [1.0, 0.0, 0.0]
	scales := [math.pow(2.0, 600.0), math.pow(2.0, -600.0)]
	mut y_r2 := [0.0, 0.0, 0.0]
	defer {
		unsafe {
			d_r2.free()
			scales.free()
			y_r2.free()
		}
	}
	for a in scales {
		y_r2[1] = a
		y_r2[2] = -a
		mut f_r2 := fit_ols(d_r2, 3, 1, y_r2, FitOptions{
			rank_tol:    1e-12
			rank_policy: .require_full_rank
		})!
		assert math.abs(f_r2.r_squared) < 1e-12
		f_r2.destroy()
	}

	// fit_ols coeffs leak path + error-code hygiene (must return stats.err_nan_or_inf 20903, 0 leaks)
	y_ovf := [0.0, 1.3e308, 1.3e308]
	defer {
		unsafe { y_ovf.free() }
	}
	if mut f_ovf := fit_ols(d_r2, 3, 1, y_ovf, FitOptions{
		rank_tol:    1e-12
		rank_policy: .require_full_rank
	})
	{
		f_ovf.destroy()
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// Relative rank threshold on small-scale 1e-13 inputs
	xs_small := [1e-13, 2e-13, 3e-13, 4e-13]
	ys_small := [1.0, 2.0, 3.0, 4.0]
	defer {
		unsafe {
			xs_small.free()
			ys_small.free()
		}
	}
	mut f_small_ols := fit_ols(xs_small, 4, 1, ys_small, FitOptions{
		rank_tol:    1e-10
		rank_policy: .require_full_rank
	})!
	assert f_small_ols.rank == 1
	f_small_ols.destroy()

	f_small_lin := fit_linear(xs_small, ys_small, FitOptions{
		rank_tol:    1e-14
		rank_policy: .require_full_rank
	})!
	assert f_small_lin.rank == 2
}
