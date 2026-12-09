module numeric

import base.errors
import math

fn fn_sqrt2(x f64, _ voidptr) f64 {
	return x * x - 2.0
}

fn fn_tiny_same_sign(x f64, _ voidptr) f64 {
	_ = x
	return 1e-200
}

fn fn_step_sign(x f64, _ voidptr) f64 {
	if x <= 1.0 {
		return -1.0
	}
	return 1.0
}

fn fn_nan_interior(x f64, _ voidptr) f64 {
	if x > 0.5 && x < 1.5 {
		return math.nan()
	}
	return x - 1.0
}

fn test_accumulator_and_compensated_sum() ! {
	uninit := Accumulator{}
	assert !uninit.is_valid()
	if _ := uninit.sum() {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	mut acc := new_accumulator(.reject)!
	assert acc.is_valid()
	assert acc.policy() == .reject
	assert acc.count() == 0
	assert acc.sum()! == 0.0

	acc.add(1e16)!
	acc.add(1.0)!
	acc.add(-1e16)!
	assert acc.count() == 3
	assert math.f64_bits(acc.sum()!) == u64(0x3ff0000000000000)

	// Error-atomic on .reject NaN
	if _ := acc.add(math.nan()) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert acc.count() == 3
	assert acc.sum()! == 1.0

	// Policy mismatch on merge
	prop_acc := new_accumulator(.propagate)!
	if _ := acc.merge(prop_acc) {
		assert false
	} else {
		assert errors.code_of(err) == err_policy_mismatch
		errors.destroy_error(err)
	}

	// u64 count overflow on add and merge
	mut full := Accumulator{
		pol:         .reject
		initialized: true
		n:           max_u64
	}
	if _ := full.add(1.0) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	half_plus := Accumulator{
		pol:         .reject
		initialized: true
		sum_val:     1.0
		n:           max_u64 / 2 + 1
	}
	if _ := half_plus.merge(half_plus) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Lone +Inf under .propagate must yield +Inf, not NaN
	inf_xs := [1.0, math.inf(1), 2.0]
	defer {
		unsafe {
			inf_xs.free()
		}
	}
	inf_sum := sum_compensated(inf_xs, .propagate)!
	assert math.f64_bits(inf_sum) == u64(0x7ff0000000000000)

	// +Inf + -Inf under .propagate yields NaN
	mixed_inf := [math.inf(1), math.inf(-1)]
	defer {
		unsafe {
			mixed_inf.free()
		}
	}
	assert math.is_nan(sum_compensated(mixed_inf, .propagate)!)
}

fn test_dot_compensated_and_norm_l2() ! {
	a := [1e16, 1.0, -1e16]
	b := [1.0, 1.0, 1.0]
	defer {
		unsafe {
			a.free()
			b.free()
		}
	}
	d := dot_compensated(a, b, .reject)!
	assert math.f64_bits(d) == u64(0x3ff0000000000000)

	big := [1e200, 1e200]
	tiny := [1e-200, 1e-200]
	defer {
		unsafe {
			big.free()
			tiny.free()
		}
	}
	nb := norm_l2(big, .reject)!
	nt := norm_l2(tiny, .reject)!
	assert math.is_finite(nb) && math.abs(nb - 1e200 * math.sqrt2) < 1e186
	assert math.is_finite(nt) && math.abs(nt - 1e-200 * math.sqrt2) < 1e-214

	// norm_l2 .propagate precedence: NaN dominates, else ±Inf -> +Inf
	nan_inf := [math.inf(-1), math.nan(), 1.0]
	only_inf := [math.inf(-1), 3.0, math.inf(1)]
	defer {
		unsafe {
			nan_inf.free()
			only_inf.free()
		}
	}
	assert math.is_nan(norm_l2(nan_inf, .propagate)!)
	assert math.is_inf(norm_l2(only_inf, .propagate)!, 1)
}

fn test_welford_moments_and_errors() ! {
	xs := [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
	defer {
		unsafe {
			xs.free()
		}
	}
	assert math.abs(mean(xs, .reject)! - 5.0) < 1e-12
	assert math.abs(variance(xs, 0, .reject)! - 4.0) < 1e-12
	assert math.abs(std_dev(xs, 0, .reject)! - 2.0) < 1e-12
	assert math.abs(variance(xs, 1, .reject)! - (32.0 / 7.0)) < 1e-12
	assert math.abs(covariance(xs, xs, 0, .reject)! - 4.0) < 1e-12

	empty := []f64{}
	defer {
		unsafe {
			empty.free()
		}
	}
	if _ := mean(empty, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_empty_input
		errors.destroy_error(err)
	}

	single := [5.0]
	defer {
		unsafe {
			single.free()
		}
	}
	if _ := variance(single, 1, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_ddof
		errors.destroy_error(err)
	}
}

fn test_root_bisection_brent_and_edges() ! {
	opts_brent := RootOptions{
		method:    .brent
		abs_tol:   1e-12
		rel_tol:   1e-12
		max_iters: 100
	}
	opts_bisect := RootOptions{
		method:    .bisection
		abs_tol:   1e-12
		rel_tol:   1e-12
		max_iters: 100
	}
	r1 := root(fn_sqrt2, unsafe { nil }, Bracket{ low: 1.0, high: 2.0 }, opts_brent)!
	r2 := root(fn_sqrt2, unsafe { nil }, Bracket{ low: 1.0, high: 2.0 }, opts_bisect)!
	assert r1.converged && math.abs(r1.root - math.sqrt2) < 1e-12
	assert r2.converged && math.abs(r2.root - math.sqrt2) < 1e-12

	// Tiny same-sign 1e-200 rejected without product underflow
	if _ := root(fn_tiny_same_sign, unsafe { nil }, Bracket{ low: 1.0, high: 2.0 }, opts_brent) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_bracket
		errors.destroy_error(err)
	}

	// Adjacent f64 endpoints converge cleanly
	adj_hi := 1.0 + math.exp2(-52)
	r_adj := root(fn_step_sign, unsafe { nil }, Bracket{ low: 1.0, high: adj_hi }, opts_brent)!
	assert r_adj.converged

	// Non-finite interior evaluation rejected
	if _ := root(fn_nan_interior, unsafe { nil }, Bracket{ low: 0.0, high: 2.0 }, opts_bisect) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// Exhausted max_iters
	opts_short := RootOptions{
		method:    .bisection
		abs_tol:   1e-15
		rel_tol:   0.0
		max_iters: 2
	}
	if _ := root(fn_sqrt2, unsafe { nil }, Bracket{ low: 1.0, high: 2.0 }, opts_short) {
		assert false
	} else {
		assert errors.code_of(err) == err_max_iters
		errors.destroy_error(err)
	}
}

fn test_phase4_mean_overflow_and_dot2_regression() ! {
	a := [1.7e308, -1.7e308]
	b := [-1.7e308, 1.7e308]
	defer {
		unsafe {
			a.free()
			b.free()
		}
	}
	assert mean(a, .reject)! == 0.0
	assert mean(b, .reject)! == 0.0
	assert mean(a, .propagate)! == 0.0
	assert mean(b, .propagate)! == 0.0

	t := math.pow(2.0, -27.0)
	da := [1.0 + t, -1.0]
	db := [1.0 - t, 1.0]
	defer {
		unsafe {
			da.free()
			db.free()
		}
	}
	assert dot_compensated(da, db, .reject)! == -math.pow(2.0, -54.0)
}
