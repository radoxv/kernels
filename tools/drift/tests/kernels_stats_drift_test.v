module main

import drift_v
import base.errors
import kernels.stats
import math
import x.json2

fn decode_f64_samples_stats(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not a number') }
		}
	}
	return out
}

fn when_f64_stats(ctx &drift_v.DriftContext, case_id string, key string) !f64 {
	v := ctx.when_any(case_id, key)!
	return match v {
		f64 { v }
		i64 { f64(v) }
		int { f64(v) }
		else { error('when."${key}" is not a number') }
	}
}

fn run_stats_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut float_out := 0.0
	mut float_sec := 0.0
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	mut observed_writes := []string{}
	mut has_frame := false
	mut state_before := ''
	mut state_after := ''

	match op {
		'moments_merge_and_overflow' {
			s_a := decode_f64_samples_stats(ctx.when_any(case_id, 'samples')!)!
			s_b := decode_f64_samples_stats(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					s_a.free()
					s_b.free()
				}
			}
			mut ma := stats.new_moments(.reject)!
			for x in s_a {
				ma.add(x)!
			}
			mut mb := stats.new_moments(.reject)!
			for x in s_b {
				mb.add(x)!
			}
			merged := ma.merge(mb)!
			int_out = i64(merged.count())
			float_out = merged.mean()!
			float_sec = merged.variance(0)!

			mut ov := stats.new_moments(.reject)!
			ov.add(1.0)!
			mut ovf_code := 0
			for _ in 0 .. 64 {
				if next := ov.merge(ov) {
					ov = next
				} else {
					ovf_code = errors.code_of(err)
					errors.destroy_error(err)
					break
				}
			}
			text_out = 'ovf=${ovf_code}'
			has_frame = true
		}
		'histogram_bins_and_merge' {
			samples := decode_f64_samples_stats(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut h1 := stats.new_histogram([0.0, 10.0, 20.0], .count_extremes)!
			defer {
				h1.destroy()
			}
			mut h2 := stats.new_histogram([0.0, 10.0, 20.0], .count_extremes)!
			defer {
				h2.destroy()
			}
			for x in samples {
				h1.observe(x)!
				h2.observe(x)!
			}
			u := h1.underflow()
			b0 := h1.bin_count(0)!
			b1 := h1.bin_count(1)!
			o := h1.overflow()
			t := h1.total()
			h1.merge(&h2)!
			mt := h1.total()
			text_out = 'u=${u},b0=${b0},b1=${b1},o=${o},t=${t}|merged_t=${mt}'
			observed_writes = ['state']
		}
		'histogram_reject_atomic' {
			mut h := stats.new_histogram([0.0, 10.0, 20.0], .reject)!
			defer {
				h.destroy()
			}
			h.observe(5.0)!
			state_before = '${h.underflow()},${h.bin_count(0)!},${h.bin_count(1)!},${h.overflow()},${h.total()}'
			mut oor_code := 0
			if _ := h.observe(20.0) {
			} else {
				oor_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut nan_code := 0
			if _ := h.observe(math.nan()) {
			} else {
				nan_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			state_after = '${h.underflow()},${h.bin_count(0)!},${h.bin_count(1)!},${h.overflow()},${h.total()}'
			text_out = 'oor=${oor_code}|nan=${nan_code}|state=${state_after}'
			has_frame = true
		}
		'quantile_exact' {
			samples := decode_f64_samples_stats(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			q_arg := when_f64_stats(ctx, case_id, 'float_input')!
			mut q := stats.new_quantile_sketch(stats.QuantileConfig{ k: 16, seed: 42 })!
			defer {
				q.destroy()
			}
			for x in samples {
				q.observe(x)!
			}
			float_out = q.estimate(q_arg)!
			bool_out = q.is_exact() && q.nominal_rank_error() == 0.0
			observed_writes = ['state']
		}
		'quantile_compacted_and_merge' {
			k := int(ctx.when_int(case_id, 'int_input')!)
			n := int(ctx.when_int(case_id, 'int_arg')!)
			half := n / 2
			mut q1 := stats.new_quantile_sketch(stats.QuantileConfig{ k: k, seed: 11 })!
			defer {
				q1.destroy()
			}
			mut q2 := stats.new_quantile_sketch(stats.QuantileConfig{ k: k, seed: 22 })!
			defer {
				q2.destroy()
			}
			for i in 0 .. half {
				q1.observe(f64(i))!
			}
			for i in half .. n {
				q2.observe(f64(i))!
			}
			q1.merge(&q2)!
			bool_out = !q1.is_exact() && q1.nominal_rank_error() > 0.0 && q1.count() == u64(n)
			q10 := q1.estimate(0.1)!
			q50 := q1.estimate(0.5)!
			q90 := q1.estimate(0.9)!
			err_bound := f64(n) * q1.nominal_rank_error() * 2.0
			bool_sec = q10 <= q50 && q50 <= q90 && math.abs(q50 - f64(half)) <= err_bound
			observed_writes = ['state']
		}
		'quantile_bad_q' {
			q_arg := when_f64_stats(ctx, case_id, 'float_input')!
			mut q := stats.new_quantile_sketch(stats.QuantileConfig{ k: 16, seed: 42 })!
			defer {
				q.destroy()
			}
			q.observe(1.0)!
			if _ := q.estimate(q_arg) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			has_frame = true
		}
		'fit_linear_and_const_y' {
			xs := decode_f64_samples_stats(ctx.when_any(case_id, 'samples')!)!
			ys := decode_f64_samples_stats(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					xs.free()
					ys.free()
				}
			}
			opts := stats.FitOptions{
				rank_tol:    1e-12
				rank_policy: .require_full_rank
			}
			fit := stats.fit_linear(xs, ys, opts)!
			cfit := stats.fit_linear([0.0, 1.0, 2.0], [5.0, 5.0, 5.0], opts)!
			float_out = fit.intercept
			float_sec = fit.slope
			const_r2_val := if cfit.r_squared == 1.0 { '1' } else { '0' }
			text_out = 'rank=${fit.rank}|const_r2=${const_r2_val}'
			has_frame = true
		}
		'fit_ols_multicolumn' {
			// y = 1 + 2*x1 - 3*x2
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
				2.0,
				1.0,
				1.0,
				1.0,
				3.0,
			]
			y := [1.0, 3.0, -2.0, 2.0, -6.0]
			mut fit := stats.fit_ols(design, 5, 3, y, stats.FitOptions{
				rank_tol:    1e-12
				rank_policy: .require_full_rank
			})!
			defer {
				fit.destroy()
			}
			c0 := fit.coeff_at(0)!
			c1 := fit.coeff_at(1)!
			c2 := fit.coeff_at(2)!
			int_out = i64(fit.rank)
			bool_out = fit.is_full_rank
			good := math.abs(c0 - 1.0) < 1e-9 && math.abs(c1 - 2.0) < 1e-9
				&& math.abs(c2 + 3.0) < 1e-9
			text_out = 'ok=${good}'
			has_frame = true
		}
		'fit_ols_leading_zero' {
			design := [0.0, 1.0, 0.0, 0.0]
			y := [3.0, 0.0]
			mut req_code := 0
			if mut f_bad := stats.fit_ols(design, 2, 2, y, stats.FitOptions{
				rank_tol:    1e-12
				rank_policy: .require_full_rank
			})
			{
				f_bad.destroy()
			} else {
				req_code = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut f := stats.fit_ols(design, 2, 2, y, stats.FitOptions{
				rank_tol:    1e-12
				rank_policy: .diagnose_rank
			})!
			defer {
				f.destroy()
			}
			c0 := f.coeff_at(0)!
			c1 := f.coeff_at(1)!
			text_out = 'req=${req_code}|diag_rank=${f.rank}|c0=${int(math.round(c0))}|c1=${int(math.round(c1))}'
			has_frame = true
		}
		'stats_error_codes' {
			mut c_pol := 0
			if _ := stats.new_moments(.unset) {
			} else {
				c_pol = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_uninit := 0
			uninit_m := stats.Moments{}
			if _ := uninit_m.mean() {
			} else {
				c_uninit = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_empty := 0
			empty_m := stats.new_moments(.reject)!
			if _ := empty_m.mean() {
			} else {
				c_empty = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_ddof := 0
			mut one_m := stats.new_moments(.reject)!
			one_m.add(5.0)!
			if _ := one_m.variance(1) {
			} else {
				c_ddof = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_mismatch := 0
			prop_m := stats.new_moments(.propagate)!
			if _ := one_m.merge(prop_m) {
			} else {
				c_mismatch = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_edges := 0
			if mut h_bad := stats.new_histogram([1.0, 1.0], .reject) {
				h_bad.destroy()
			} else {
				c_edges = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_cfg := 0
			if mut q_bad := stats.new_quantile_sketch(stats.QuantileConfig{ k: 2, seed: 1 }) {
				q_bad.destroy()
			} else {
				c_cfg = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_len := 0
			if _ := stats.fit_linear([1.0], [1.0, 2.0], stats.FitOptions{
				rank_tol:    1e-12
				rank_policy: .require_full_rank
			})
			{
			} else {
				c_len = errors.code_of(err)
				errors.destroy_error(err)
			}
			text_out = 'pol=${c_pol}|uninit=${c_uninit}|empty=${c_empty}|ddof=${c_ddof}|mismatch=${c_mismatch}|edges=${c_edges}|cfg=${c_cfg}|len=${c_len}'
			has_frame = true
		}
		'ddsketch_domain_accuracy' {
			alpha := when_f64_stats(ctx, case_id, 'float_input')!
			gz := when_f64_stats(ctx, case_id, 'float_arg')!
			mut dd := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             alpha
				gamma_zero:        gz
				max_bins:          2048
				collapse_policy:   .collapse_lowest
				non_finite_policy: .reject
			})!
			defer {
				dd.destroy()
			}
			vals := [-100.0, -5.0, -5e-7, 0.0, 5e-7, 1.0, 10.0, 1000.0, 100000.0]
			defer {
				unsafe { vals.free() }
			}
			for v in vals {
				dd.add(v)!
			}
			// Zero region ranks (1-based ranks 3, 4, 5 -> interior probes 2.5/9, 3.5/9, 4.5/9) must return exact 0.0.
			z_ok := dd.quantile(2.5 / 9.0)! == 0.0 && dd.quantile(3.5 / 9.0)! == 0.0
				&& dd.quantile(4.5 / 9.0)! == 0.0
			mut rel_ok := dd.min()! == -100.0 && dd.max()! == 100000.0 && dd.count() == 9
			for idx, truth in vals {
				if math.abs(truth) <= gz {
					continue
				}
				q := (f64(idx) + 0.5) / 9.0
				est := dd.quantile_estimate(q)!
				rel := math.abs(est.value - truth) / math.abs(truth)
				if est.in_collapsed_region || rel > alpha + 1e-9 {
					rel_ok = false
				}
			}
			bool_out = z_ok
			bool_sec = rel_ok
			int_out = i64(dd.collapsed_bins())
			observed_writes = ['state']
		}
		'ddsketch_collapse' {
			mb := int(ctx.when_int(case_id, 'int_input')!)
			mut dl := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             0.05
				gamma_zero:        1e-9
				max_bins:          mb
				collapse_policy:   .collapse_lowest
				non_finite_policy: .reject
			})!
			mut dh := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             0.05
				gamma_zero:        1e-9
				max_bins:          mb
				collapse_policy:   .collapse_highest
				non_finite_policy: .reject
			})!
			defer {
				dl.destroy()
				dh.destroy()
			}
			dl.add(1.0)!
			dl.add(10.0)!
			dl.add(1000.0)!
			dl.add(1.0e9)!
			dl_lo := dl.quantile_estimate(0.25)!
			dl_hi := dl.quantile_estimate(1.0)!
			bool_out = dl.collapsed_bins() > 0 && dl_lo.in_collapsed_region
				&& !dl_hi.in_collapsed_region
				&& math.abs(dl_hi.value - 1.0e9) / 1.0e9 <= 0.05 + 1e-9

			dh.add(1.0)!
			dh.add(1.0e9)!
			dh_lo := dh.quantile_estimate(0.5)!
			dh_hi := dh.quantile_estimate(1.0)!
			bool_sec = dh.collapsed_bins() > 0 && !dh_lo.in_collapsed_region
				&& dh_hi.in_collapsed_region && math.abs(dh_lo.value - 1.0) / 1.0 <= 0.05 + 1e-9
			observed_writes = ['state']
		}
		'ddsketch_merge_and_mismatch' {
			cfg := stats.DDSketchConfig{
				alpha:             0.01
				gamma_zero:        1e-9
				max_bins:          1024
				collapse_policy:   .collapse_lowest
				non_finite_policy: .reject
			}
			mut da := stats.new_ddsketch(cfg)!
			mut db := stats.new_ddsketch(cfg)!
			mut d_other := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             0.02
				gamma_zero:        1e-9
				max_bins:          1024
				collapse_policy:   .collapse_lowest
				non_finite_policy: .reject
			})!
			defer {
				da.destroy()
				db.destroy()
				d_other.destroy()
			}
			da.add(-10.0)!
			da.add(0.0)!
			da.add(10.0)!
			db.add(100.0)!
			db.add(1000.0)!
			db.add(10000.0)!
			mut c_mm := 0
			if _ := da.merge(&d_other) {
			} else {
				c_mm = errors.code_of(err)
				errors.destroy_error(err)
			}
			da.merge(&db)!
			est_hi := da.quantile(1.0)!
			bool_out = da.min()! == -10.0 && da.max()! == 10000.0
				&& math.abs(est_hi - 10000.0) / 10000.0 <= 0.01 + 1e-9
			text_out = 'mismatch=${c_mm}|count=${da.count()}'
			observed_writes = ['state']
		}
		'ddsketch_errors' {
			mut c_pol := 0
			if mut d0 := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             0.01
				gamma_zero:        1e-9
				max_bins:          64
				collapse_policy:   .unset
				non_finite_policy: .reject
			})
			{
				d0.destroy()
			} else {
				c_pol = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_cfg := 0
			if mut d1 := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             1.0
				gamma_zero:        1e-9
				max_bins:          64
				collapse_policy:   .collapse_lowest
				non_finite_policy: .reject
			})
			{
				d1.destroy()
			} else {
				c_cfg = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_uninit := 0
			u_dd := stats.DDSketch{}
			if _ := u_dd.quantile(0.5) {
			} else {
				c_uninit = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut d_rej := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             0.01
				gamma_zero:        1e-9
				max_bins:          64
				collapse_policy:   .collapse_lowest
				non_finite_policy: .reject
			})!
			mut d_ign := stats.new_ddsketch(stats.DDSketchConfig{
				alpha:             0.01
				gamma_zero:        1e-9
				max_bins:          64
				collapse_policy:   .collapse_lowest
				non_finite_policy: .ignore
			})!
			defer {
				d_rej.destroy()
				d_ign.destroy()
			}
			mut c_empty := 0
			if _ := d_rej.quantile(0.5) {
			} else {
				c_empty = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_nan := 0
			if _ := d_rej.add(math.nan()) {
			} else {
				c_nan = errors.code_of(err)
				errors.destroy_error(err)
			}
			mut c_q := 0
			if _ := d_rej.quantile(1.5) {
			} else {
				c_q = errors.code_of(err)
				errors.destroy_error(err)
			}
			d_ign.add(math.nan())!
			d_ign.add(math.inf(1))!
			text_out = 'pol=${c_pol}|cfg=${c_cfg}|uninit=${c_uninit}|empty=${c_empty}|q=${c_q}|nan=${c_nan}|ign=${d_ign.count()}'
			has_frame = true
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	if has_frame {
		mut frame_map := map[string]json2.Any{}
		if state_before != '' || state_after != '' {
			mut st := map[string]json2.Any{}
			st['before'] = json2.Any(state_before)
			st['after'] = json2.Any(state_after)
			frame_map['state'] = json2.Any(st)
		} else {
			frame_map['state'] = json2.Any(0)
		}
		frame_json := json2.Any(frame_map).json_str()
		defer {
			unsafe {
				frame_json.free()
				if state_before != '' {
					state_before.free()
				}
				if state_after != '' {
					state_after.free()
				}
			}
		}
		ctx.check_frame(case_id, frame_json)!
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['float_secondary'] = json2.Any(float_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_kernels_stats_contract() ! {
	cases := [
		'moments-parallel-merge-and-count-overflow',
		'histogram-half-open-bins-and-merge',
		'histogram-reject-oor-and-nan-full-state-atomic',
		'quantile-sketch-exact-below-k',
		'quantile-sketch-compacted-and-merged-bounded',
		'quantile-out-of-range-q-rejected',
		'fit-linear-exact-qr-and-constant-y',
		'fit-ols-multicolumn-exact-recovery',
		'fit-ols-pivoted-leading-zero-column-rank-one',
		'stats-policy-uninit-empty-ddof-edges-cfg-len',
		'ddsketch-zero-region-and-relative-error-exact',
		'ddsketch-bounded-collapse-diagnostics',
		'ddsketch-merge-and-policy-mismatch-atomic',
		'ddsketch-non-finite-and-config-errors',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'kernels-stats'
		test:     'tools.drift.tests.kernels_stats_drift_test#test_kernels_stats_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_stats_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
