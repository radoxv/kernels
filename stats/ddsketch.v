// Deterministic bounded-bin DDSketch relative-error quantile sketch (Masson et al., VLDB 2019).
// Domain-qualified accuracy contract:
// - Zero region |x| <= gamma_zero: maps to zero bucket, returns exact 0.0 (absolute error <= gamma_zero).
//   gamma_zero must be >= ddsketch_min_gamma_zero(alpha) so every non-zero bin representative
//   remains strictly normal in IEEE-754 binary64 (full 53-bit precision, no subnormal loss).
// - Non-collapsed positive (x > gamma_zero) and negative (x < -gamma_zero) bins: relative error
//   |est - true| / |true| <= alpha (up to floating-point log/exp rounding).
// - Collapsed boundary bin (when extreme values span more than max_bins): relative error <= alpha
//   is NO LONGER guaranteed in the collapsed boundary bin; inspect collapsed_bins() (saturating
//   non-zero collapse indicator) and quantile_estimate(q).in_collapsed_region explicitly.
// Single-owner heap container; call destroy() idempotently under -gc none.
module stats

import base.errors
import math

// Explicit parameter bounds for DDSketch.
pub const ddsketch_min_alpha = 1e-9
pub const ddsketch_min_bins = 2
pub const ddsketch_max_bins = 65536

const ddsketch_min_normal_f64 = 2.2250738585072014e-308

// ddsketch_min_gamma_zero returns the minimum valid zero-region threshold for alpha so that
// every non-zero bin representative (1 - alpha) * gamma^idx remains strictly normal in binary64.
pub fn ddsketch_min_gamma_zero(alpha f64) !f64 {
	if !math.is_finite(alpha) || alpha < ddsketch_min_alpha || alpha >= 1.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'ddsketch alpha out of bounds')
	}
	return (2.0 * ddsketch_min_normal_f64) / (1.0 - alpha)
}

@[inline]
fn saturating_add_u64(a u64, b u64) u64 {
	if a > max_u64 - b {
		return max_u64
	}
	return a + b
}

// mul_u64_wide returns the exact 128-bit product (hi, lo) of two u64 values without overflow.
@[inline]
fn mul_u64_wide(a u64, b u64) (u64, u64) {
	a_lo := a & u64(0xffffffff)
	a_hi := a >> 32
	b_lo := b & u64(0xffffffff)
	b_hi := b >> 32
	p0 := a_lo * b_lo
	p1 := a_lo * b_hi
	p2 := a_hi * b_lo
	p3 := a_hi * b_hi
	mid := (p0 >> 32) + (p1 & u64(0xffffffff)) + (p2 & u64(0xffffffff))
	hi := p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
	lo := (mid << 32) | (p0 & u64(0xffffffff))
	return hi, lo
}

// ddsketch_exact_rank computes exact ceil(q * total_count) clamped to [1, total_count]
// for finite 0.0 <= q <= 1.0 and total_count >= 1, preserving full 64-bit integer precision
// even when total_count > 2^53.
fn ddsketch_exact_rank(q f64, total_count u64) u64 {
	if q <= 0.0 {
		return 1
	}
	if q >= 1.0 {
		return total_count
	}
	bits := math.f64_bits(q)
	raw_exp := int((bits >> 52) & u64(0x7ff))
	frac := bits & ((u64(1) << 52) - 1)
	if raw_exp == 0 {
		// Positive subnormal q <= 2^-1022: 0 < q * total_count < 1 => ceil == 1.
		return 1
	}
	mant := (u64(1) << 52) | frac
	shift := 1075 - raw_exp // 53 <= shift <= 1074
	if shift >= 128 {
		// Exact product < 2^117 < 2^128 <= 2^shift, strictly positive => ceil == 1.
		return 1
	}
	hi, lo := mul_u64_wide(total_count, mant)
	mut target := u64(0)
	if shift >= 64 {
		s := u64(shift - 64)
		quot := hi >> s
		rem_nz := lo != 0 || (s > 0 && (hi & ((u64(1) << s) - 1)) != 0)
		target = quot + if rem_nz { u64(1) } else { u64(0) }
	} else {
		s := u64(shift)
		quot := (hi << (u64(64) - s)) | (lo >> s)
		rem_nz := (lo & ((u64(1) << s) - 1)) != 0
		target = quot + if rem_nz { u64(1) } else { u64(0) }
	}
	if target < 1 {
		return 1
	}
	if target > total_count {
		return total_count
	}
	return target
}

// NonFinitePolicy controls how DDSketch handles NaN and +-Inf observations.
// Zero value .unset fails closed.
pub enum NonFinitePolicy {
	unset
	reject
	ignore
}

// DDSketchCollapsePolicy selects which boundary collapses when active bin span exceeds max_bins.
// Zero value .unset fails closed.
pub enum DDSketchCollapsePolicy {
	unset
	collapse_lowest
	collapse_highest
}

// DDSketchEstimate holds a quantile value paired with explicit collapse-region provenance.
// When in_collapsed_region is true, the estimate resolved to a collapsed boundary bin where
// the <= alpha relative-error guarantee no longer applies.
pub struct DDSketchEstimate {
pub:
	value               f64
	in_collapsed_region bool
}

// DDSketchConfig configures a bounded-bin DDSketch.
pub struct DDSketchConfig {
pub:
	alpha             f64
	gamma_zero        f64
	max_bins          int
	collapse_policy   DDSketchCollapsePolicy
	non_finite_policy NonFinitePolicy
}

struct DDSketchStore {
mut:
	bins                []u64
	min_idx             i64
	max_idx             i64
	count               u64
	collapsed_bin_count u64
	lowest_collapsed    bool
	highest_collapsed   bool
}

// DDSketch estimates quantiles with bounded relative error on non-collapsed bins,
// separate positive and negative logarithmic stores, and an explicit zero region.
// Single-owner heap container; do not copy after construction; call destroy() idempotently under -gc none.
pub struct DDSketch {
	alpha_val          f64
	gamma_zero_val     f64
	gamma              f64
	ln_gamma           f64
	inv_ln_gamma       f64
	ln_one_minus_alpha f64
	max_bins_val       int
	collapse_pol       DDSketchCollapsePolicy
	non_finite_pol     NonFinitePolicy
	initialized        bool
mut:
	total_count u64
	zero_count  u64
	min_val     f64
	max_val     f64
	pos         DDSketchStore
	neg         DDSketchStore
}

fn store_add_bin(mut s DDSketchStore, idx i64, add_cnt u64, max_bins int, pol DDSketchCollapsePolicy) {
	if add_cnt == 0 {
		return
	}
	if s.count == 0 {
		if s.bins.len == 0 {
			s.bins = []u64{len: max_bins, cap: max_bins}
		}
		s.min_idx = idx
		s.max_idx = idx
		s.bins[0] = add_cnt
		s.count = add_cnt
		return
	}

	limit_hi := s.min_idx + i64(max_bins)
	if idx >= s.min_idx && idx < limit_hi {
		off := int(idx - s.min_idx)
		s.bins[off] += add_cnt
		if idx > s.max_idx {
			s.max_idx = idx
		}
		s.count += add_cnt
		return
	}

	if idx < s.min_idx {
		span := s.max_idx - idx + 1
		if span <= i64(max_bins) {
			shift := int(s.min_idx - idx)
			active_hi := int(s.max_idx - s.min_idx)
			for i := active_hi; i >= 0; i-- {
				s.bins[i + shift] = s.bins[i]
			}
			for i := 0; i < shift; i++ {
				s.bins[i] = 0
			}
			s.min_idx = idx
			s.bins[0] = add_cnt
			s.count += add_cnt
			return
		}
		if pol == .collapse_lowest {
			// Expand left to full max_bins span before folding into bins[0].
			new_min := s.max_idx - i64(max_bins) + 1
			shift := int(s.min_idx - new_min)
			if shift > 0 {
				active_hi := int(s.max_idx - s.min_idx)
				for i := active_hi; i >= 0; i-- {
					s.bins[i + shift] = s.bins[i]
				}
				for i := 0; i < shift; i++ {
					s.bins[i] = 0
				}
				s.min_idx = new_min
			}
			s.bins[0] += add_cnt
			s.count += add_cnt
			s.lowest_collapsed = true
			s.collapsed_bin_count = saturating_add_u64(s.collapsed_bin_count, 1)
			return
		}
		// .collapse_highest: anchor min_idx at idx and fold high tail into bins[max_bins - 1].
		new_min := idx
		new_max := idx + i64(max_bins) - 1
		shift_i64 := s.min_idx - idx
		if shift_i64 >= i64(max_bins) {
			mut ne := u64(0)
			active_hi := int(s.max_idx - s.min_idx)
			for i := 0; i <= active_hi; i++ {
				if s.bins[i] > 0 {
					ne++
				}
				s.bins[i] = 0
			}
			old_total := s.count
			s.bins[0] = add_cnt
			s.bins[max_bins - 1] = old_total
			s.min_idx = new_min
			s.max_idx = new_max
			s.count += add_cnt
			s.highest_collapsed = true
			s.collapsed_bin_count = saturating_add_u64(s.collapsed_bin_count, if ne > 0 {
				ne
			} else {
				u64(1)
			})
			return
		}
		sh := int(shift_i64)
		keep := max_bins - 1 - sh
		mut folded := u64(0)
		mut ne := u64(0)
		for i := keep; i < max_bins; i++ {
			if s.bins[i] > 0 {
				folded += s.bins[i]
				if i > keep {
					ne++
				}
			}
		}
		for i := keep - 1; i >= 0; i-- {
			s.bins[i + sh] = s.bins[i]
		}
		for i := 0; i < sh; i++ {
			s.bins[i] = 0
		}
		s.bins[0] = add_cnt
		s.bins[max_bins - 1] = folded
		s.min_idx = new_min
		s.max_idx = new_max
		s.count += add_cnt
		s.highest_collapsed = true
		s.collapsed_bin_count = saturating_add_u64(s.collapsed_bin_count, if ne > 0 {
			ne
		} else {
			u64(1)
		})
		return
	}

	// idx >= s.min_idx + max_bins
	if pol == .collapse_lowest {
		new_min := idx - i64(max_bins) + 1
		shift_i64 := new_min - s.min_idx
		if shift_i64 >= i64(max_bins) {
			mut ne := u64(0)
			active_hi := int(s.max_idx - s.min_idx)
			for i := 0; i <= active_hi; i++ {
				if s.bins[i] > 0 {
					ne++
				}
				s.bins[i] = 0
			}
			old_total := s.count
			s.bins[0] = old_total
			s.bins[max_bins - 1] = add_cnt
			s.min_idx = new_min
			s.max_idx = idx
			s.count += add_cnt
			s.lowest_collapsed = true
			s.collapsed_bin_count = saturating_add_u64(s.collapsed_bin_count, if ne > 0 {
				ne
			} else {
				u64(1)
			})
			return
		}
		sh := int(shift_i64)
		mut folded := u64(0)
		mut ne := u64(0)
		for i := 0; i <= sh; i++ {
			if s.bins[i] > 0 {
				folded += s.bins[i]
				if i < sh {
					ne++
				}
			}
		}
		for i := sh + 1; i < max_bins; i++ {
			s.bins[i - sh] = s.bins[i]
		}
		for i := max_bins - sh; i < max_bins; i++ {
			s.bins[i] = 0
		}
		s.bins[0] = folded
		s.bins[max_bins - 1] = add_cnt
		s.min_idx = new_min
		s.max_idx = idx
		s.count += add_cnt
		s.lowest_collapsed = true
		s.collapsed_bin_count = saturating_add_u64(s.collapsed_bin_count, if ne > 0 {
			ne
		} else {
			u64(1)
		})
		return
	}

	// .collapse_highest: fold directly into bins[max_bins - 1] with full max_bins span.
	s.bins[max_bins - 1] += add_cnt
	s.max_idx = s.min_idx + i64(max_bins) - 1
	s.count += add_cnt
	s.highest_collapsed = true
	s.collapsed_bin_count = saturating_add_u64(s.collapsed_bin_count, 1)
}

fn store_merge(mut dst DDSketchStore, src DDSketchStore, max_bins int, pol DDSketchCollapsePolicy) {
	if src.count == 0 {
		return
	}
	if dst.count == 0 {
		if dst.bins.len == 0 {
			dst.bins = []u64{len: max_bins, cap: max_bins}
		}
		for i := 0; i < max_bins; i++ {
			dst.bins[i] = src.bins[i]
		}
		dst.min_idx = src.min_idx
		dst.max_idx = src.max_idx
		dst.count = src.count
		dst.collapsed_bin_count = src.collapsed_bin_count
		dst.lowest_collapsed = src.lowest_collapsed
		dst.highest_collapsed = src.highest_collapsed
		return
	}
	active_hi := int(src.max_idx - src.min_idx)
	for i := 0; i <= active_hi; i++ {
		c := src.bins[i]
		if c > 0 {
			store_add_bin(mut dst, src.min_idx + i64(i), c, max_bins, pol)
		}
	}
	if src.lowest_collapsed {
		dst.lowest_collapsed = true
	}
	if src.highest_collapsed {
		dst.highest_collapsed = true
	}
	if src.collapsed_bin_count > 0 {
		dst.collapsed_bin_count = saturating_add_u64(dst.collapsed_bin_count, src.collapsed_bin_count)
	}
}

// new_ddsketch constructs a bounded-bin DDSketch with explicit accuracy, zero region,
// collapse policy, and non-finite handling policy.
// Rejects gamma_zero < ddsketch_min_gamma_zero(alpha) so non-zero bin representatives
// remain strictly normal IEEE-754 binary64 values with full relative accuracy <= alpha.
pub fn new_ddsketch(cfg DDSketchConfig) !DDSketch {
	if cfg.collapse_policy == .unset || cfg.non_finite_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset ddsketch policy')
	}
	min_gz := ddsketch_min_gamma_zero(cfg.alpha)!
	if !math.is_finite(cfg.gamma_zero) || cfg.gamma_zero < min_gz {
		return errors.new_literal(err_invalid_config, .invalid_input, 'ddsketch gamma_zero below normal relative-error threshold')
	}
	if cfg.max_bins < ddsketch_min_bins || cfg.max_bins > ddsketch_max_bins {
		return errors.new_literal(err_invalid_config, .invalid_input, 'ddsketch max_bins out of bounds')
	}
	gamma := (1.0 + cfg.alpha) / (1.0 - cfg.alpha)
	if !math.is_finite(gamma) || gamma <= 1.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'ddsketch gamma not representable')
	}
	ln_gamma := math.log(gamma)
	if !math.is_finite(ln_gamma) || ln_gamma <= 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'ddsketch ln(gamma) invalid')
	}
	inv_ln_gamma := 1.0 / ln_gamma
	ln_one_minus_alpha := math.log(1.0 - cfg.alpha)
	if !math.is_finite(inv_ln_gamma) || !math.is_finite(ln_one_minus_alpha) {
		return errors.new_literal(err_invalid_config, .invalid_input, 'ddsketch log constants invalid')
	}
	// Pre-allocate positive store upfront for 0-alloc hot path on positive latency streams;
	// negative store allocates lazily on first negative sample.
	pos_bins := []u64{len: cfg.max_bins, cap: cfg.max_bins}
	return DDSketch{
		alpha_val:          cfg.alpha
		gamma_zero_val:     cfg.gamma_zero
		gamma:              gamma
		ln_gamma:           ln_gamma
		inv_ln_gamma:       inv_ln_gamma
		ln_one_minus_alpha: ln_one_minus_alpha
		max_bins_val:       cfg.max_bins
		collapse_pol:       cfg.collapse_policy
		non_finite_pol:     cfg.non_finite_policy
		initialized:        true
		pos:                DDSketchStore{
			bins: pos_bins
		}
	}
}

// is_valid reports whether d was constructed by new_ddsketch and has not been destroyed.
pub fn (d DDSketch) is_valid() bool {
	return d.initialized && d.max_bins_val >= ddsketch_min_bins && d.collapse_pol != .unset
		&& d.non_finite_pol != .unset
}

// count returns the total number of accepted finite observations.
pub fn (d DDSketch) count() u64 {
	return d.total_count
}

// alpha returns the configured relative accuracy parameter.
pub fn (d DDSketch) alpha() f64 {
	return d.alpha_val
}

// gamma_zero returns the configured absolute zero-region threshold.
pub fn (d DDSketch) gamma_zero() f64 {
	return d.gamma_zero_val
}

// max_bins returns the maximum bin capacity per sign store.
pub fn (d DDSketch) max_bins() int {
	return d.max_bins_val
}

// collapsed_bins returns a saturating diagnostic count of collapse events accumulated across
// both stores (guaranteed 0 iff no collapse occurred; > 0 whenever any collapse occurred).
// Exact values may vary across merge trees; use collapsed_bins() > 0 and
// quantile_estimate(q).in_collapsed_region to check domain accuracy provenance.
pub fn (d DDSketch) collapsed_bins() u64 {
	return saturating_add_u64(d.pos.collapsed_bin_count, d.neg.collapsed_bin_count)
}

// min returns the exact minimum observed finite value (err_empty_input when count == 0).
pub fn (d DDSketch) min() !f64 {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ddsketch')
	}
	if d.total_count == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'ddsketch has no samples')
	}
	return d.min_val
}

// max returns the exact maximum observed finite value (err_empty_input when count == 0).
pub fn (d DDSketch) max() !f64 {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ddsketch')
	}
	if d.total_count == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'ddsketch has no samples')
	}
	return d.max_val
}

@[inline]
fn ddsketch_value_to_bin_index(inv_ln_gamma f64, abs_x f64) !i64 {
	raw := math.log(abs_x) * inv_ln_gamma
	if !math.is_finite(raw) {
		return errors.new_literal(err_overflow, .invalid_input, 'ddsketch bin index non-finite')
	}
	ceiled := math.ceil(raw)
	if !math.is_finite(ceiled) || ceiled < -4.0e15 || ceiled > 4.0e15 {
		return errors.new_literal(err_overflow, .invalid_input, 'ddsketch bin index out of range')
	}
	return i64(ceiled)
}

@[inline]
fn ddsketch_bin_rep_magnitude(ln_gamma f64, ln_one_minus_alpha f64, idx i64) f64 {
	log_rep := f64(idx) * ln_gamma + ln_one_minus_alpha
	if log_rep >= 709.782712893384 {
		return math.max_f64
	}
	if log_rep <= -745.1332191019412 {
		return 0.0
	}
	return math.exp(log_rep)
}

// add incorporates one observation x into d.
// Under NonFinitePolicy.reject, non-finite inputs fail atomically with err_nan_or_inf;
// under NonFinitePolicy.ignore, non-finite inputs are skipped without modifying state.
pub fn (mut d DDSketch) add(x f64) ! {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ddsketch')
	}
	if !math.is_finite(x) {
		if d.non_finite_pol == .reject {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value rejected')
		}
		return
	}
	if d.total_count == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'ddsketch count overflow')
	}

	abs_x := math.abs(x)
	if abs_x <= d.gamma_zero_val {
		d.zero_count++
	} else {
		idx := ddsketch_value_to_bin_index(d.inv_ln_gamma, abs_x)!
		if x > 0.0 {
			mut st := d.pos
			store_add_bin(mut st, idx, 1, d.max_bins_val, d.collapse_pol)
			d.pos = st
		} else {
			mut st := d.neg
			store_add_bin(mut st, idx, 1, d.max_bins_val, d.collapse_pol)
			d.neg = st
		}
	}

	if d.total_count == 0 {
		d.min_val = x
		d.max_val = x
	} else {
		if x < d.min_val {
			d.min_val = x
		}
		if x > d.max_val {
			d.max_val = x
		}
	}
	d.total_count++
}

// merge combines all observations from other into d (error-atomic on mismatch or overflow).
pub fn (mut d DDSketch) merge(other &DDSketch) ! {
	if !d.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ddsketch')
	}
	if d.alpha_val != other.alpha_val || d.gamma_zero_val != other.gamma_zero_val
		|| d.max_bins_val != other.max_bins_val || d.collapse_pol != other.collapse_pol
		|| d.non_finite_pol != other.non_finite_pol {
		return errors.new_literal(err_policy_mismatch, .conflict, 'ddsketch configuration mismatch')
	}
	if d.total_count > max_u64 - other.total_count {
		return errors.new_literal(err_overflow, .invalid_input, 'ddsketch merged count overflow')
	}
	if other.total_count == 0 {
		return
	}
	mut pos_st := d.pos
	store_merge(mut pos_st, other.pos, d.max_bins_val, d.collapse_pol)
	d.pos = pos_st
	mut neg_st := d.neg
	store_merge(mut neg_st, other.neg, d.max_bins_val, d.collapse_pol)
	d.neg = neg_st
	d.zero_count += other.zero_count
	if d.total_count == 0 {
		d.min_val = other.min_val
		d.max_val = other.max_val
	} else {
		if other.min_val < d.min_val {
			d.min_val = other.min_val
		}
		if other.max_val > d.max_val {
			d.max_val = other.max_val
		}
	}
	d.total_count += other.total_count
}

fn (d DDSketch) clamp_to_bounds(val f64) f64 {
	if val < d.min_val {
		return d.min_val
	}
	if val > d.max_val {
		return d.max_val
	}
	return val
}

// quantile_estimate returns the estimated value at rank q in [0.0, 1.0] together with
// whether the rank landed in a collapsed boundary bin (where <= alpha no longer holds).
pub fn (d DDSketch) quantile_estimate(q f64) !DDSketchEstimate {
	if !d.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ddsketch')
	}
	if !math.is_finite(q) || q < 0.0 || q > 1.0 {
		return errors.new_literal(err_out_of_range, .invalid_input, 'quantile q must be in [0.0, 1.0]')
	}
	if d.total_count == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'ddsketch has no samples')
	}

	target := ddsketch_exact_rank(q, d.total_count)

	mut acc := u64(0)
	// 1. Negative store: walk from highest idx (most negative) down to lowest idx.
	if d.neg.count > 0 {
		if target <= d.neg.count {
			active_hi := int(d.neg.max_idx - d.neg.min_idx)
			for i := active_hi; i >= 0; i-- {
				c := d.neg.bins[i]
				if c == 0 {
					continue
				}
				acc += c
				if acc >= target {
					idx := d.neg.min_idx + i64(i)
					est := d.clamp_to_bounds(-ddsketch_bin_rep_magnitude(d.ln_gamma, d.ln_one_minus_alpha,
						idx))
					collapsed := (i == 0 && d.neg.lowest_collapsed)
						|| (i == d.max_bins_val - 1 && d.neg.highest_collapsed)
					return DDSketchEstimate{
						value:               est
						in_collapsed_region: collapsed
					}
				}
			}
		}
		acc += d.neg.count
	}

	// 2. Zero region: exact 0.0 (absolute error <= gamma_zero).
	if d.zero_count > 0 {
		if target - acc <= d.zero_count {
			return DDSketchEstimate{
				value:               0.0
				in_collapsed_region: false
			}
		}
		acc += d.zero_count
	}

	// 3. Positive store: walk from lowest idx up to highest idx.
	if d.pos.count > 0 {
		active_hi := int(d.pos.max_idx - d.pos.min_idx)
		for i := 0; i <= active_hi; i++ {
			c := d.pos.bins[i]
			if c == 0 {
				continue
			}
			acc += c
			if acc >= target {
				idx := d.pos.min_idx + i64(i)
				est := d.clamp_to_bounds(ddsketch_bin_rep_magnitude(d.ln_gamma, d.ln_one_minus_alpha,
					idx))
				collapsed := (i == 0 && d.pos.lowest_collapsed)
					|| (i == d.max_bins_val - 1 && d.pos.highest_collapsed)
				return DDSketchEstimate{
					value:               est
					in_collapsed_region: collapsed
				}
			}
		}
	}

	return DDSketchEstimate{
		value:               d.max_val
		in_collapsed_region: false
	}
}

// quantile returns the estimated value at rank q in [0.0, 1.0].
// Returns exact 0.0 in the zero region |x| <= gamma_zero and relative error <= alpha in
// non-collapsed bins. Use quantile_estimate(q) to inspect collapse-region provenance.
pub fn (d DDSketch) quantile(q f64) !f64 {
	res := d.quantile_estimate(q)!
	return res.value
}

// destroy releases owned bin buffers idempotently under -gc none.
pub fn (mut d DDSketch) destroy() {
	if d.pos.bins.cap > 0 {
		unsafe { d.pos.bins.free() }
	}
	if d.neg.bins.cap > 0 {
		unsafe { d.neg.bins.free() }
	}
	d = DDSketch{}
}
