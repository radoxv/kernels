// Module numeric provides compensated summation (Neumaier Accumulator), fixed-tree pairwise
// reduction, Ogita-Rump-Oishi Dot2 inner products, overflow-safe L2 norms, single-pass
// Welford moments with explicit ddof, and bracketed scalar root finding (bisection / Brent).
// All types are pure value structs; 0 heap allocations.
module numeric

import base.errors
import kernels
import math

// Local stable error codes for module kernels.numeric (20800..20899).
pub const err_invalid_policy = 20801
pub const err_nan_or_inf = 20802
pub const err_empty_input = 20803
pub const err_length_mismatch = 20804
pub const err_invalid_ddof = 20805
pub const err_uninitialized = 20806
pub const err_policy_mismatch = 20807
pub const err_invalid_bracket = 20808
pub const err_invalid_options = 20809
pub const err_max_iters = 20810
pub const err_overflow = 20811

// Accumulator performs Neumaier compensated floating-point summation (0 heap allocations).
// Zero value Accumulator{} is uninitialized (is_valid() == false) and fails closed.
pub struct Accumulator {
	pol         kernels.NanPolicy
	initialized bool
mut:
	sum_val f64
	comp    f64
	n       u64
}

// new_accumulator constructs a validated Accumulator with explicit NanPolicy.
pub fn new_accumulator(policy kernels.NanPolicy) !Accumulator {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	return Accumulator{
		pol:         policy
		initialized: true
	}
}

// is_valid reports whether a was constructed via new_accumulator.
pub fn (a Accumulator) is_valid() bool {
	return a.initialized && a.pol != .unset
}

// count returns the number of samples folded into a.
pub fn (a Accumulator) count() u64 {
	return a.n
}

// policy returns the configured kernels.NanPolicy of a.
pub fn (a Accumulator) policy() kernels.NanPolicy {
	return a.pol
}

struct PairFrame {
	lo int
	hi int
mut:
	stage u8
	left  f64
}

fn neumaier_step(sum_val f64, comp f64, x f64) (f64, f64) {
	if math.is_nan(sum_val) || math.is_nan(x) {
		return math.nan(), 0.0
	}
	if math.is_inf(x, 1) {
		if math.is_inf(sum_val, -1) {
			return math.nan(), 0.0
		}
		return math.inf(1), 0.0
	}
	if math.is_inf(x, -1) {
		if math.is_inf(sum_val, 1) {
			return math.nan(), 0.0
		}
		return math.inf(-1), 0.0
	}
	if !math.is_finite(sum_val) {
		return sum_val, 0.0
	}
	t := sum_val + x
	if !math.is_finite(t) {
		return t, 0.0
	}
	mut next_comp := comp
	if math.abs(sum_val) >= math.abs(x) {
		next_comp += (sum_val - t) + x
	} else {
		next_comp += (x - t) + sum_val
	}
	return t, next_comp
}

// sum returns the compensated sum (sum_val + comp), failing closed on uninitialized a.
pub fn (a Accumulator) sum() !f64 {
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized accumulator')
	}
	if !math.is_finite(a.sum_val) {
		return a.sum_val
	}
	return a.sum_val + a.comp
}

// add folds value into a using Neumaier compensation (error-atomic on .reject non-finite).
pub fn (mut a Accumulator) add(value f64) ! {
	if !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized accumulator')
	}
	if a.n == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'accumulator count overflow')
	}
	if a.pol == .reject && !math.is_finite(value) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
	}
	ns, nc := neumaier_step(a.sum_val, a.comp, value)
	if a.pol == .reject && (!math.is_finite(ns) || !math.is_finite(ns + nc)) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sum under reject policy')
	}
	a.sum_val = ns
	a.comp = nc
	a.n++
}

// merge combines a and other into a new Accumulator, rejecting uninitialized receivers,
// mismatched policies, or u64 count overflow without mutating either input.
pub fn (a Accumulator) merge(other Accumulator) !Accumulator {
	if !a.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized accumulator')
	}
	if a.pol != other.pol {
		return errors.new_literal(err_policy_mismatch, .conflict, 'accumulator nan policy mismatch')
	}
	if a.n > max_u64 - other.n {
		return errors.new_literal(err_overflow, .invalid_input, 'accumulator count overflow')
	}
	if other.n == 0 {
		return a
	}
	if a.n == 0 {
		return other
	}
	s1, c1 := neumaier_step(a.sum_val, a.comp, other.sum_val)
	s2, c2 := neumaier_step(s1, c1, other.comp)
	if a.pol == .reject && (!math.is_finite(s2) || !math.is_finite(s2 + c2)) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite merged sum under reject policy')
	}
	return Accumulator{
		pol:         a.pol
		initialized: true
		sum_val:     s2
		comp:        c2
		n:           a.n + other.n
	}
}

// sum_compensated computes the Neumaier compensated sum over values ([] -> 0.0).
pub fn sum_compensated(values []f64, policy kernels.NanPolicy) !f64 {
	mut acc := new_accumulator(policy)!
	for v in values {
		acc.add(v)!
	}
	return acc.sum()!
}

// sum_pairwise computes a deterministic fixed-leaf pairwise reduction over values ([] -> 0.0).
pub fn sum_pairwise(values []f64, policy kernels.NanPolicy) !f64 {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if policy == .reject {
		for v in values {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	if values.len == 0 {
		return 0.0
	}
	mut stack := [64]PairFrame{}
	mut sp := 1
	stack[0] = PairFrame{
		lo: 0
		hi: values.len
	}
	mut last_val := 0.0
	for sp > 0 {
		top := sp - 1
		len := stack[top].hi - stack[top].lo
		if len <= 16 {
			mut s := 0.0
			for i := stack[top].lo; i < stack[top].hi; i++ {
				s += values[i]
			}
			last_val = s
			sp--
			continue
		}
		if stack[top].stage == 0 {
			stack[top].stage = 1
			mid := stack[top].lo + len / 2
			stack[sp] = PairFrame{
				lo: stack[top].lo
				hi: mid
			}
			sp++
		} else if stack[top].stage == 1 {
			stack[top].left = last_val
			stack[top].stage = 2
			mid := stack[top].lo + len / 2
			stack[sp] = PairFrame{
				lo: mid
				hi: stack[top].hi
			}
			sp++
		} else {
			last_val = stack[top].left + last_val
			sp--
		}
	}
	if policy == .reject && !math.is_finite(last_val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite pairwise sum under reject policy')
	}
	return last_val
}

// dot_compensated computes an Ogita-Rump-Oishi Dot2 compensated inner product using math.fma.
pub fn dot_compensated(a []f64, b []f64, policy kernels.NanPolicy) !f64 {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if a.len != b.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	if policy == .reject {
		for i := 0; i < a.len; i++ {
			if !math.is_finite(a[i]) || !math.is_finite(b[i]) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	if a.len == 0 {
		return 0.0
	}
	mut s := 0.0
	mut c := 0.0
	for i := 0; i < a.len; i++ {
		p := a[i] * b[i]
		if !math.is_finite(p) {
			s, c = neumaier_step(s, c, p)
			continue
		}
		e := math.fma(a[i], b[i], -p)
		if !math.is_finite(s) {
			s, c = neumaier_step(s, c, p)
			continue
		}
		t := s + p
		if !math.is_finite(t) {
			s = t
			c = 0.0
			continue
		}
		v := t - s
		q := (s - (t - v)) + (p - v)
		s = t
		c += q + e
	}
	res := if math.is_finite(s) { s + c } else { s }
	if policy == .reject && !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dot product under reject policy')
	}
	return res
}

// norm_l2 computes the overflow/underflow-safe scaled Euclidean norm of values ([] -> 0.0).
pub fn norm_l2(values []f64, policy kernels.NanPolicy) !f64 {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if values.len == 0 {
		return 0.0
	}
	mut scale := 0.0
	mut ssq := 1.0
	mut has_nan := false
	mut has_inf := false
	for v in values {
		if math.is_nan(v) {
			if policy == .reject {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
			has_nan = true
			continue
		}
		if math.is_inf(v, 0) {
			if policy == .reject {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
			has_inf = true
			continue
		}
		if v == 0.0 {
			continue
		}
		ax := math.abs(v)
		if ax > scale {
			r := scale / ax
			ssq = 1.0 + ssq * r * r
			scale = ax
		} else {
			r := ax / scale
			ssq += r * r
		}
	}
	if has_nan {
		return math.nan()
	}
	if has_inf {
		return math.inf(1)
	}
	if scale == 0.0 {
		return 0.0
	}
	res := scale * math.sqrt(ssq)
	if policy == .reject && !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite norm_l2 under reject policy')
	}
	return res
}

// mean computes the single-pass Welford arithmetic mean of non-empty values.
pub fn mean(values []f64, policy kernels.NanPolicy) !f64 {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if values.len == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'mean requires non-empty input')
	}
	if policy == .reject {
		for v in values {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	mut m := 0.0
	mut k := 0
	for v in values {
		k++
		if !math.is_finite(v) || !math.is_finite(m) {
			m += v
		} else {
			delta := v - m
			if !math.is_finite(delta) {
				m = m * (f64(k - 1) / f64(k)) + v / f64(k)
			} else {
				m += delta / f64(k)
			}
		}
	}
	if policy == .reject && !math.is_finite(m) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite mean under reject policy')
	}
	return m
}

// variance computes the single-pass Welford variance with explicit ddof >= 0 (requires values.len > ddof).
pub fn variance(values []f64, ddof int, policy kernels.NanPolicy) !f64 {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if ddof < 0 || values.len <= ddof {
		return errors.new_literal(err_invalid_ddof, .invalid_input, 'invalid ddof for sample length')
	}
	if policy == .reject {
		for v in values {
			if !math.is_finite(v) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	mut m := 0.0
	mut m2 := 0.0
	mut k := 0
	for v in values {
		k++
		delta := v - m
		if math.is_finite(v) && math.is_finite(m) && !math.is_finite(delta) {
			m = m * (f64(k - 1) / f64(k)) + v / f64(k)
		} else {
			m += delta / f64(k)
		}
		delta2 := v - m
		m2 += delta * delta2
	}
	mut res := m2 / f64(values.len - ddof)
	if res == 0.0 || (res < 0.0 && math.is_finite(res)) {
		res = 0.0
	}
	if policy == .reject && !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite variance under reject policy')
	}
	return res
}

// std_dev computes the square root of Welford variance with explicit ddof >= 0.
pub fn std_dev(values []f64, ddof int, policy kernels.NanPolicy) !f64 {
	v := variance(values, ddof, policy)!
	return math.sqrt(v)
}

// covariance computes the single-pass Welford sample/population covariance with explicit ddof >= 0.
pub fn covariance(x []f64, y []f64, ddof int, policy kernels.NanPolicy) !f64 {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	if x.len != y.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'slice length mismatch')
	}
	if ddof < 0 || x.len <= ddof {
		return errors.new_literal(err_invalid_ddof, .invalid_input, 'invalid ddof for sample length')
	}
	if policy == .reject {
		for i := 0; i < x.len; i++ {
			if !math.is_finite(x[i]) || !math.is_finite(y[i]) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	mut mx := 0.0
	mut my := 0.0
	mut c := 0.0
	mut k := 0
	for i := 0; i < x.len; i++ {
		k++
		dx := x[i] - mx
		if math.is_finite(x[i]) && math.is_finite(mx) && !math.is_finite(dx) {
			mx = mx * (f64(k - 1) / f64(k)) + x[i] / f64(k)
		} else {
			mx += dx / f64(k)
		}
		dy := y[i] - my
		if math.is_finite(y[i]) && math.is_finite(my) && !math.is_finite(dy) {
			my = my * (f64(k - 1) / f64(k)) + y[i] / f64(k)
		} else {
			my += dy / f64(k)
		}
		c += dx * (y[i] - my)
	}
	res := c / f64(x.len - ddof)
	if policy == .reject && !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite covariance under reject policy')
	}
	return res
}

// RootFn is a non-boxed scalar objective callback taking (x, user_ctx) with 0 closure heap allocs.
pub type RootFn = fn (f64, voidptr) f64

// RootMethod selects the bracketed scalar root finder. Zero value .unset fails closed.
pub enum RootMethod {
	unset
	bisection
	brent
}

// Bracket holds the initial search interval [low, high] for root finding.
pub struct Bracket {
pub:
	low  f64
	high f64
}

// RootOptions configures scalar root-finding method, tolerances, and iteration cap.
pub struct RootOptions {
pub:
	method    RootMethod
	abs_tol   f64
	rel_tol   f64
	max_iters int
}

// validate verifies non-unset method, positive finite abs_tol, non-negative finite rel_tol, and max_iters > 0.
pub fn (o RootOptions) validate() ! {
	if o.method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset root method')
	}
	if !math.is_finite(o.abs_tol) || o.abs_tol <= 0.0 || !math.is_finite(o.rel_tol)
		|| o.rel_tol < 0.0 || o.max_iters <= 0 {
		return errors.new_literal(err_invalid_options, .invalid_input, 'invalid root options')
	}
}

// RootResult holds the converged root, residual, iteration count, and final bracket width.
pub struct RootResult {
pub:
	root          f64
	f_val         f64
	iterations    int
	bracket_width f64
	converged     bool
}

fn safe_mid(a f64, b f64) f64 {
	d := b - a
	if math.is_finite(d) {
		return a + 0.5 * d
	}
	return 0.5 * a + 0.5 * b
}

fn safe_width(a f64, b f64) f64 {
	return math.abs(b - a)
}

// root locates a zero of f(x, ctx) within bracket under explicit opts (bisection or Brent).
pub fn root(f RootFn, ctx voidptr, bracket Bracket, opts RootOptions) !RootResult {
	opts.validate()!
	if f == unsafe { nil } || !math.is_finite(bracket.low) || !math.is_finite(bracket.high)
		|| bracket.low >= bracket.high {
		return errors.new_literal(err_invalid_bracket, .invalid_input, 'invalid root bracket or nil callback')
	}
	fa := f(bracket.low, ctx)
	fb := f(bracket.high, ctx)
	if !math.is_finite(fa) || !math.is_finite(fb) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite endpoint evaluation')
	}
	if fa == 0.0 {
		return RootResult{
			root:          bracket.low
			f_val:         0.0
			iterations:    0
			bracket_width: 0.0
			converged:     true
		}
	}
	if fb == 0.0 {
		return RootResult{
			root:          bracket.high
			f_val:         0.0
			iterations:    0
			bracket_width: 0.0
			converged:     true
		}
	}
	if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
		return errors.new_literal(err_invalid_bracket, .invalid_input, 'bracket endpoints have same sign')
	}
	if opts.method == .bisection {
		mut a := bracket.low
		mut b := bracket.high
		mut f_a := fa
		for iter := 1; iter <= opts.max_iters; iter++ {
			m := safe_mid(a, b)
			fm := f(m, ctx)
			if !math.is_finite(fm) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite function evaluation')
			}
			width := safe_width(a, b)
			if fm == 0.0 || math.abs(fm) <= opts.abs_tol
				|| width <= opts.abs_tol + opts.rel_tol * math.abs(m) || m == a || m == b {
				return RootResult{
					root:          m
					f_val:         fm
					iterations:    iter
					bracket_width: width
					converged:     true
				}
			}
			if (f_a > 0.0 && fm > 0.0) || (f_a < 0.0 && fm < 0.0) {
				a = m
				f_a = fm
			} else {
				b = m
			}
		}
		return errors.new_literal(err_max_iters, .limit_exceeded, 'root finder exceeded max_iters')
	}

	// Brent-Dekker method
	mut a := bracket.low
	mut b := bracket.high
	mut c := bracket.low
	mut f_a := fa
	mut f_b := fb
	mut f_c := fa
	mut d := b - a
	mut e := d
	for iter := 1; iter <= opts.max_iters; iter++ {
		if (f_b > 0.0 && f_c > 0.0) || (f_b < 0.0 && f_c < 0.0) {
			c = a
			f_c = f_a
			d = b - a
			e = d
		}
		if math.abs(f_c) < math.abs(f_b) {
			a = b
			b = c
			c = a
			f_a = f_b
			f_b = f_c
			f_c = f_a
		}
		tol1 := 2.0 * 2.220446049250313e-16 * math.abs(b) + 0.5 * opts.abs_tol
		mid_pt := safe_mid(b, c)
		xm := mid_pt - b
		width := safe_width(b, c)
		if f_b == 0.0 || math.abs(f_b) <= opts.abs_tol
			|| width <= opts.abs_tol + opts.rel_tol * math.abs(b) || mid_pt == b || mid_pt == c {
			return RootResult{
				root:          b
				f_val:         f_b
				iterations:    iter - 1
				bracket_width: width
				converged:     true
			}
		}
		if math.abs(e) >= tol1 && math.abs(f_a) > math.abs(f_b) {
			s := f_b / f_a
			mut p := 0.0
			mut q := 0.0
			if a == c {
				p = 2.0 * xm * s
				q = 1.0 - s
			} else {
				q_r := f_a / f_c
				r := f_b / f_c
				p = s * (2.0 * xm * q_r * (q_r - r) - (b - a) * (r - 1.0))
				q = (q_r - 1.0) * (r - 1.0) * (s - 1.0)
			}
			if p > 0.0 {
				q = -q
			}
			p = math.abs(p)
			min1 := 3.0 * xm * q - math.abs(tol1 * q)
			min2 := math.abs(e * q)
			if math.is_finite(p) && math.is_finite(q) && q != 0.0
				&& 2.0 * p < if min1 < min2 { min1 } else { min2 } {
				e = d
				d = p / q
			} else {
				d = xm
				e = d
			}
		} else {
			d = xm
			e = d
		}
		a = b
		f_a = f_b
		if math.abs(d) > tol1 {
			b += d
		} else if math.abs(xm) > tol1 {
			b += if xm >= 0.0 { tol1 } else { -tol1 }
		} else {
			b = mid_pt
		}
		f_b = f(b, ctx)
		if !math.is_finite(f_b) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite function evaluation')
		}
		new_width := safe_width(b, c)
		new_mid := safe_mid(b, c)
		if f_b == 0.0 || math.abs(f_b) <= opts.abs_tol
			|| new_width <= opts.abs_tol + opts.rel_tol * math.abs(b) || new_mid == b
			|| new_mid == c {
			return RootResult{
				root:          b
				f_val:         f_b
				iterations:    iter
				bracket_width: new_width
				converged:     true
			}
		}
	}
	return errors.new_literal(err_max_iters, .limit_exceeded, 'root finder exceeded max_iters')
}
