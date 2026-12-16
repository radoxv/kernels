// Module stats provides online Chan/Welford Moments with parallel merge, explicit-edge
// Histograms, deterministic bounded KLL QuantileSketches, and Householder QR least-squares
// regression with explicit rank diagnostics. Heap-owning containers expose idempotent destroy().
module stats

import base.errors
import kernels
import kernels.random
import math

// Local stable error codes for module kernels.stats (20900..20999).
pub const err_invalid_policy = 20901
pub const err_uninitialized = 20902
pub const err_nan_or_inf = 20903
pub const err_empty_input = 20904
pub const err_invalid_ddof = 20905
pub const err_policy_mismatch = 20906
pub const err_invalid_edges = 20907
pub const err_out_of_range = 20908
pub const err_invalid_config = 20909
pub const err_length_mismatch = 20910
pub const err_rank_deficient = 20911
pub const err_overflow = 20912

// Explicit capacity bounds for QuantileSketch.
pub const min_quantile_k = 8
pub const max_quantile_k = 4096

// Moments tracks online count, mean, M2 sum of squared deviations, min, and max (0 heap allocs).
// Zero value Moments{} is uninitialized (is_valid() == false) and fails closed.
pub struct Moments {
	pol         kernels.NanPolicy
	initialized bool
mut:
	n        u64
	mean_val f64
	m2_val   f64
	min_val  f64
	max_val  f64
}

// new_moments constructs an empty initialized Moments accumulator with explicit NanPolicy.
pub fn new_moments(policy kernels.NanPolicy) !Moments {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan policy')
	}
	return Moments{
		pol:         policy
		initialized: true
	}
}

// is_valid reports whether m was constructed via new_moments or merge.
pub fn (m Moments) is_valid() bool {
	return m.initialized && m.pol != .unset
}

// count returns the number of observed samples.
pub fn (m Moments) count() u64 {
	return m.n
}

// policy returns the configured kernels.NanPolicy.
pub fn (m Moments) policy() kernels.NanPolicy {
	return m.pol
}

// add incorporates one observation x using Welford's online update (error-atomic on .reject non-finite).
pub fn (mut m Moments) add(x f64) ! {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized moments')
	}
	if m.n == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'moments count overflow')
	}
	if m.pol == .reject && !math.is_finite(x) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value rejected')
	}
	if m.n == 0 {
		m.n = 1
		m.mean_val = x
		m.m2_val = 0.0
		m.min_val = x
		m.max_val = x
		return
	}
	new_n := m.n + 1
	delta := x - m.mean_val
	new_mean := if math.is_finite(x) && math.is_finite(m.mean_val) && !math.is_finite(delta) {
		m.mean_val * (f64(m.n) / f64(new_n)) + x / f64(new_n)
	} else {
		m.mean_val + delta / f64(new_n)
	}
	delta2 := x - new_mean
	new_m2 := m.m2_val + delta * delta2
	if m.pol == .reject && (!math.is_finite(new_mean) || !math.is_finite(new_m2)) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'moments overflowed to non-finite')
	}
	m.n = new_n
	m.mean_val = new_mean
	m.m2_val = new_m2
	if math.is_nan(x) || math.is_nan(m.min_val) {
		m.min_val = math.nan()
	} else if x < m.min_val {
		m.min_val = x
	}
	if math.is_nan(x) || math.is_nan(m.max_val) {
		m.max_val = math.nan()
	} else if x > m.max_val {
		m.max_val = x
	}
}

// merge combines m and other via exact parallel Chan/Pebay formulas.
pub fn (m Moments) merge(other Moments) !Moments {
	if !m.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized moments')
	}
	if m.pol != other.pol {
		return errors.new_literal(err_policy_mismatch, .conflict, 'moments policy mismatch')
	}
	if m.n > max_u64 - other.n {
		return errors.new_literal(err_overflow, .invalid_input, 'moments count overflow')
	}
	if m.n == 0 {
		return other
	}
	if other.n == 0 {
		return m
	}
	total := m.n + other.n
	delta := other.mean_val - m.mean_val
	p := f64(m.n) / f64(total)
	q := f64(other.n) / f64(total)
	new_mean := if math.is_finite(m.mean_val) && math.is_finite(other.mean_val)
		&& !math.is_finite(delta) {
		m.mean_val * p + other.mean_val * q
	} else {
		m.mean_val + delta * q
	}
	cross := if m.n <= other.n {
		scaled := delta * p
		(scaled * delta) * f64(other.n)
	} else {
		scaled := delta * q
		(scaled * delta) * f64(m.n)
	}
	new_m2 := m.m2_val + other.m2_val + cross
	new_min := if math.is_nan(m.min_val) || math.is_nan(other.min_val) {
		math.nan()
	} else if other.min_val < m.min_val {
		other.min_val
	} else {
		m.min_val
	}
	new_max := if math.is_nan(m.max_val) || math.is_nan(other.max_val) {
		math.nan()
	} else if other.max_val > m.max_val {
		other.max_val
	} else {
		m.max_val
	}
	if m.pol == .reject && (!math.is_finite(new_mean) || !math.is_finite(new_m2)) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'merged moments overflowed to non-finite')
	}
	return Moments{
		pol:         m.pol
		initialized: true
		n:           total
		mean_val:    new_mean
		m2_val:      new_m2
		min_val:     new_min
		max_val:     new_max
	}
}

// mean returns the online sample mean (err_empty_input when count == 0).
pub fn (m Moments) mean() !f64 {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized moments')
	}
	if m.n == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'moments has no samples')
	}
	return m.mean_val
}

// min returns the minimum observed value (err_empty_input when count == 0).
pub fn (m Moments) min() !f64 {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized moments')
	}
	if m.n == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'moments has no samples')
	}
	return m.min_val
}

// max returns the maximum observed value (err_empty_input when count == 0).
pub fn (m Moments) max() !f64 {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized moments')
	}
	if m.n == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'moments has no samples')
	}
	return m.max_val
}

// variance returns the variance with explicit ddof >= 0 (requires count > ddof).
pub fn (m Moments) variance(ddof int) !f64 {
	if !m.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized moments')
	}
	if ddof < 0 || m.n <= u64(ddof) {
		return errors.new_literal(err_invalid_ddof, .invalid_input, 'invalid ddof for sample count')
	}
	denom := f64(m.n - u64(ddof))
	v := m.m2_val / denom
	if v < 0.0 {
		return 0.0
	}
	return v
}

// std_dev returns sqrt(variance(ddof)).
pub fn (m Moments) std_dev(ddof int) !f64 {
	v := m.variance(ddof)!
	return math.sqrt(v)
}

// OutOfRangePolicy controls Histogram behaviour for samples outside [edges[0], edges[last]).
// Zero value .unset fails closed.
pub enum OutOfRangePolicy {
	unset
	count_extremes
	reject
}

// Histogram counts finite observations in half-open bins [edges[i], edges[i+1]).
// Non-finite observations (NaN / +-Inf) are unconditionally rejected with err_nan_or_inf.
// Single-owner heap container; do not copy after construction; call destroy() idempotently under -gc none.
pub struct Histogram {
	oor_pol     OutOfRangePolicy
	initialized bool
mut:
	edges       []f64
	counts      []u64
	under_count u64
	over_count  u64
	total_count u64
}

// new_histogram constructs a Histogram from strictly increasing finite edges (len >= 2).
pub fn new_histogram(edges []f64, out_of_range OutOfRangePolicy) !Histogram {
	if out_of_range == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset histogram out-of-range policy')
	}
	if edges.len < 2 {
		return errors.new_literal(err_invalid_edges, .invalid_input, 'histogram requires at least 2 edges')
	}
	for i in 0 .. edges.len {
		if !math.is_finite(edges[i]) {
			return errors.new_literal(err_invalid_edges, .invalid_input, 'histogram edges must be finite')
		}
		if i > 0 && !(edges[i - 1] < edges[i]) {
			return errors.new_literal(err_invalid_edges, .invalid_input, 'histogram edges must be strictly increasing')
		}
	}
	mut edges_copy := []f64{len: edges.len}
	for i in 0 .. edges.len {
		edges_copy[i] = edges[i]
	}
	counts := []u64{len: edges.len - 1}
	return Histogram{
		oor_pol:     out_of_range
		initialized: true
		edges:       edges_copy
		counts:      counts
	}
}

// is_valid reports whether h is initialized and not destroyed.
pub fn (h Histogram) is_valid() bool {
	return h.initialized && h.edges.len >= 2 && h.counts.len == h.edges.len - 1
}

// bucket_count returns the number of interior half-open bins (edges.len - 1).
pub fn (h Histogram) bucket_count() int {
	return h.counts.len
}

// underflow returns the count of observations strictly below edges[0].
pub fn (h Histogram) underflow() u64 {
	return h.under_count
}

// overflow returns the count of observations >= edges[last].
pub fn (h Histogram) overflow() u64 {
	return h.over_count
}

// total returns the total number of accepted observations (underflow + sum(bins) + overflow).
pub fn (h Histogram) total() u64 {
	return h.total_count
}

// bin_count returns the count in bin index (0 <= index < bucket_count()).
pub fn (h Histogram) bin_count(index int) !u64 {
	if !h.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized histogram')
	}
	if index < 0 || index >= h.counts.len {
		return errors.new_literal(err_out_of_range, .invalid_input, 'bin index out of range')
	}
	return h.counts[index]
}

// observe records one value x into h (0 heap allocations, error-atomic).
pub fn (mut h Histogram) observe(x f64) ! {
	if !h.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized histogram')
	}
	if !math.is_finite(x) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite histogram sample rejected')
	}
	if h.total_count == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'histogram total count overflow')
	}
	if x < h.edges[0] {
		if h.oor_pol == .reject {
			return errors.new_literal(err_out_of_range, .invalid_input, 'sample below histogram range')
		}
		if h.under_count == max_u64 {
			return errors.new_literal(err_overflow, .invalid_input, 'histogram underflow count overflow')
		}
		h.under_count++
		h.total_count++
		return
	}
	if x >= h.edges[h.edges.len - 1] {
		if h.oor_pol == .reject {
			return errors.new_literal(err_out_of_range, .invalid_input, 'sample above histogram range')
		}
		if h.over_count == max_u64 {
			return errors.new_literal(err_overflow, .invalid_input, 'histogram overflow count overflow')
		}
		h.over_count++
		h.total_count++
		return
	}
	mut lo := 0
	mut hi := h.counts.len - 1
	for lo < hi {
		mid := lo + (hi - lo) / 2
		if x < h.edges[mid + 1] {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	if h.counts[lo] == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'histogram bin count overflow')
	}
	h.counts[lo]++
	h.total_count++
}

// merge adds counts from other into h after verifying identical policies, edges, and u64 count bounds.
pub fn (mut h Histogram) merge(other &Histogram) ! {
	if !h.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized histogram')
	}
	if h.oor_pol != other.oor_pol {
		return errors.new_literal(err_policy_mismatch, .conflict, 'histogram policy mismatch')
	}
	if h.edges.len != other.edges.len {
		return errors.new_literal(err_policy_mismatch, .conflict, 'histogram edge length mismatch')
	}
	for i in 0 .. h.edges.len {
		if math.f64_bits(h.edges[i]) != math.f64_bits(other.edges[i]) {
			return errors.new_literal(err_policy_mismatch, .conflict, 'histogram edge mismatch')
		}
	}
	if h.total_count > max_u64 - other.total_count {
		return errors.new_literal(err_overflow, .invalid_input, 'histogram total count overflow')
	}
	if h.under_count > max_u64 - other.under_count {
		return errors.new_literal(err_overflow, .invalid_input, 'histogram underflow count overflow')
	}
	if h.over_count > max_u64 - other.over_count {
		return errors.new_literal(err_overflow, .invalid_input, 'histogram overflow count overflow')
	}
	for i in 0 .. h.counts.len {
		if h.counts[i] > max_u64 - other.counts[i] {
			return errors.new_literal(err_overflow, .invalid_input, 'histogram bin count overflow')
		}
	}
	h.total_count += other.total_count
	h.under_count += other.under_count
	h.over_count += other.over_count
	for i in 0 .. h.counts.len {
		h.counts[i] += other.counts[i]
	}
}

// destroy releases owned edge and count slices idempotently under -gc none.
pub fn (mut h Histogram) destroy() {
	if h.edges.cap > 0 {
		unsafe { h.edges.free() }
	}
	if h.counts.cap > 0 {
		unsafe { h.counts.free() }
	}
	h = Histogram{}
}

// QuantileConfig configures a deterministic bounded KLL QuantileSketch.
// Non-finite values are unconditionally rejected (NaN has no total order).
pub struct QuantileConfig {
pub:
	k    int
	seed u64
}

// QuantileSketch estimates order statistics with deterministic KLL compaction.
// Single-owner heap container; do not copy after construction; call destroy() idempotently under -gc none.
pub struct QuantileSketch {
	k           int
	initialized bool
mut:
	n         u64
	compacted bool
	rng_seed  u64
	rng_step  u64
	levels    [][]f64
}

const kll_max_levels = 64

struct WeightedItem {
	val    f64
	weight u64
}

fn sift_down_f64(mut a []f64, start int, end int) {
	mut root := start
	for root * 2 + 1 <= end {
		mut child := root * 2 + 1
		mut swap_idx := root
		if a[swap_idx] < a[child] {
			swap_idx = child
		}
		if child + 1 <= end && a[swap_idx] < a[child + 1] {
			swap_idx = child + 1
		}
		if swap_idx == root {
			return
		}
		tmp := a[root]
		a[root] = a[swap_idx]
		a[swap_idx] = tmp
		root = swap_idx
	}
}

fn sort_f64_in_place(mut a []f64) {
	if a.len <= 1 {
		return
	}
	mut start := (a.len - 2) / 2
	for start >= 0 {
		sift_down_f64(mut a, start, a.len - 1)
		start--
	}
	mut end := a.len - 1
	for end > 0 {
		tmp := a[end]
		a[end] = a[0]
		a[0] = tmp
		end--
		sift_down_f64(mut a, 0, end)
	}
}

fn sift_down_weighted(mut a []WeightedItem, start int, end int) {
	mut root := start
	for root * 2 + 1 <= end {
		mut child := root * 2 + 1
		mut swap_idx := root
		if a[swap_idx].val < a[child].val {
			swap_idx = child
		}
		if child + 1 <= end && a[swap_idx].val < a[child + 1].val {
			swap_idx = child + 1
		}
		if swap_idx == root {
			return
		}
		tmp := a[root]
		a[root] = a[swap_idx]
		a[swap_idx] = tmp
		root = swap_idx
	}
}

fn sort_weighted_in_place(mut a []WeightedItem) {
	if a.len <= 1 {
		return
	}
	mut start := (a.len - 2) / 2
	for start >= 0 {
		sift_down_weighted(mut a, start, a.len - 1)
		start--
	}
	mut end := a.len - 1
	for end > 0 {
		tmp := a[end]
		a[end] = a[0]
		a[0] = tmp
		end--
		sift_down_weighted(mut a, 0, end)
	}
}

fn ensure_level_cap(mut q QuantileSketch, lvl int, needed_cap int) {
	if q.levels[lvl].cap >= needed_cap {
		return
	}
	mut new_cap := if q.levels[lvl].cap > 0 { q.levels[lvl].cap * 2 } else { needed_cap }
	if new_cap < needed_cap {
		new_cap = needed_cap
	}
	mut next_buf := []f64{len: q.levels[lvl].len, cap: new_cap}
	for i in 0 .. q.levels[lvl].len {
		next_buf[i] = q.levels[lvl][i]
	}
	if q.levels[lvl].cap > 0 {
		unsafe { q.levels[lvl].free() }
	}
	q.levels[lvl] = next_buf
}

fn kll_active_top(levels [][]f64) int {
	mut top := 0
	for i in 0 .. levels.len {
		if levels[i].len > 0 {
			top = i
		}
	}
	return top
}

fn kll_level_cap(k int, active_top int, lvl int) int {
	if lvl >= active_top {
		return k
	}
	dist := active_top - lvl
	mut c := f64(k)
	for _ in 0 .. dist {
		c *= (2.0 / 3.0)
	}
	if !math.is_finite(c) || c <= 4.0 {
		return 4
	}
	mut ci := int(math.ceil(c))
	if ci < 4 {
		ci = 4
	}
	if ci % 2 != 0 {
		ci++
	}
	return ci
}

fn kll_compact_if_needed(mut q QuantileSketch) ! {
	mut lvl := 0
	for lvl < kll_max_levels - 1 {
		top := kll_active_top(q.levels)
		cap_lvl := kll_level_cap(q.k, top, lvl)
		if q.levels[lvl].len <= cap_lvl {
			lvl++
			continue
		}
		sort_f64_in_place(mut q.levels[lvl])
		cur_len := q.levels[lvl].len
		even_len := cur_len - (cur_len & 1)
		q.rng_step++
		mut rng := random.seeded(random.Seed{ lo: q.rng_seed, hi: q.rng_step }, .xoshiro256ss_v1)!
		odd := rng.next_bool()!
		start := if odd { 1 } else { 0 }
		promoted := even_len / 2
		ensure_level_cap(mut q, lvl + 1, q.levels[lvl + 1].len + promoted)
		mut idx := start
		for idx < even_len {
			q.levels[lvl + 1] << q.levels[lvl][idx]
			idx += 2
		}
		if (cur_len & 1) != 0 {
			q.levels[lvl][0] = q.levels[lvl][cur_len - 1]
			for q.levels[lvl].len > 1 {
				q.levels[lvl].pop()
			}
		} else {
			q.levels[lvl].clear()
		}
		q.compacted = true
		lvl++
	}
}

// new_quantile_sketch constructs a bounded QuantileSketch (requires min_quantile_k <= k <= max_quantile_k).
pub fn new_quantile_sketch(cfg QuantileConfig) !QuantileSketch {
	if cfg.k < min_quantile_k || cfg.k > max_quantile_k {
		return errors.new_literal(err_invalid_config, .invalid_input, 'quantile k out of bounds')
	}
	mut levels := [][]f64{len: kll_max_levels}
	levels[0] = []f64{cap: cfg.k + 2}
	return QuantileSketch{
		k:           cfg.k
		initialized: true
		rng_seed:    cfg.seed
		levels:      levels
	}
}

// is_valid reports whether q is initialized and not destroyed.
pub fn (q QuantileSketch) is_valid() bool {
	return q.initialized && q.k >= min_quantile_k
}

// is_exact reports whether q has not yet compacted (exact sorted order statistics).
pub fn (q QuantileSketch) is_exact() bool {
	return q.is_valid() && !q.compacted
}

// count returns the total number of observed samples.
pub fn (q QuantileSketch) count() u64 {
	return q.n
}

// capacity_k returns the configured KLL parameter k.
pub fn (q QuantileSketch) capacity_k() int {
	return q.k
}

// nominal_rank_error returns 0.0 while exact (uncompacted), and the nominal KLL probabilistic
// rank-error scale 1.65 / f64(k) (~99% confidence on independent streams) once compacted.
// This is a nominal probabilistic scale, not a deterministic worst-case bound on adversarial inputs.
pub fn (q QuantileSketch) nominal_rank_error() f64 {
	if !q.is_valid() || !q.compacted {
		return 0.0
	}
	return 1.65 / f64(q.k)
}

// observe records one finite observation x into q (error-atomic on non-finite or u64 overflow).
pub fn (mut q QuantileSketch) observe(x f64) ! {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantile sketch')
	}
	if !math.is_finite(x) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite quantile sample rejected')
	}
	if q.n == max_u64 {
		return errors.new_literal(err_overflow, .invalid_input, 'quantile sketch count overflow')
	}
	ensure_level_cap(mut q, 0, q.levels[0].len + 1)
	q.levels[0] << x
	q.n++
	kll_compact_if_needed(mut q)!
}

// merge folds other into q after verifying compatible k and u64 count bounds.
pub fn (mut q QuantileSketch) merge(other &QuantileSketch) ! {
	if !q.is_valid() || !other.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantile sketch')
	}
	if q.k != other.k {
		return errors.new_literal(err_policy_mismatch, .conflict, 'quantile sketch k mismatch')
	}
	if q.n > max_u64 - other.n {
		return errors.new_literal(err_overflow, .invalid_input, 'quantile sketch count overflow')
	}
	if other.n == 0 {
		return
	}
	for lvl in 0 .. other.levels.len {
		other_len := other.levels[lvl].len
		if other_len == 0 {
			continue
		}
		ensure_level_cap(mut q, lvl, q.levels[lvl].len + other_len)
		for i in 0 .. other_len {
			q.levels[lvl] << other.levels[lvl][i]
		}
	}
	q.n += other.n
	if other.compacted {
		q.compacted = true
	}
	kll_compact_if_needed(mut q)!
}

// estimate returns the estimated value at quantile in [0.0, 1.0].
pub fn (q QuantileSketch) estimate(quantile f64) !f64 {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantile sketch')
	}
	if !math.is_finite(quantile) || quantile < 0.0 || quantile > 1.0 {
		return errors.new_literal(err_out_of_range, .invalid_input, 'quantile must be in [0, 1]')
	}
	if q.n == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'quantile sketch is empty')
	}
	mut total_items := 0
	for lvl in 0 .. q.levels.len {
		total_items += q.levels[lvl].len
	}
	if total_items == 0 {
		return errors.new_literal(err_empty_input, .invalid_input, 'quantile sketch has no retained items')
	}
	mut items := []WeightedItem{cap: total_items}
	defer {
		unsafe { items.free() }
	}
	mut total_weight := u64(0)
	for lvl in 0 .. q.levels.len {
		w := u64(1) << u64(lvl)
		for i in 0 .. q.levels[lvl].len {
			items << WeightedItem{
				val:    q.levels[lvl][i]
				weight: w
			}
			total_weight += w
		}
	}
	sort_weighted_in_place(mut items)
	if quantile == 0.0 {
		return items[0].val
	}
	if quantile == 1.0 {
		return items[items.len - 1].val
	}
	target_f := math.ceil(quantile * f64(total_weight))
	mut target := u64(1)
	if math.is_finite(target_f) && target_f >= 1.0 {
		if target_f >= f64(total_weight) {
			target = total_weight
		} else {
			target = u64(target_f)
		}
	}
	mut cum := u64(0)
	for i in 0 .. items.len {
		cum += items[i].weight
		if cum >= target {
			return items[i].val
		}
	}
	return items[items.len - 1].val
}

// destroy frees every inner compactor level slice before freeing levels idempotently under -gc none.
pub fn (mut q QuantileSketch) destroy() {
	for i in 0 .. q.levels.len {
		if q.levels[i].cap > 0 {
			unsafe { q.levels[i].free() }
		}
	}
	if q.levels.cap > 0 {
		unsafe { q.levels.free() }
	}
	q = QuantileSketch{}
}

// RankPolicy controls OLS handling of rank-deficient design matrices. Zero value .unset fails closed.
pub enum RankPolicy {
	unset
	require_full_rank
	diagnose_rank
}

// FitOptions configures column-pivoted Householder QR regression rank tolerance and policy.
// Non-finite regression inputs are unconditionally rejected with err_nan_or_inf.
pub struct FitOptions {
pub:
	rank_tol    f64
	rank_policy RankPolicy
}

// validate verifies non-unset rank_policy and finite non-negative rank_tol.
pub fn (o FitOptions) validate() ! {
	if o.rank_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset rank policy')
	}
	if !math.is_finite(o.rank_tol) || o.rank_tol < 0.0 {
		return errors.new_literal(err_invalid_config, .invalid_input, 'invalid rank tolerance')
	}
}

// LinearFit holds simple 1D OLS (y ~= intercept + slope * x) coefficients and pivoted QR diagnostics.
// diag_ratio is |R_max| / |R_min| when full rank (0.0 when rank-deficient), a lower bound on kappa_2.
pub struct LinearFit {
pub:
	intercept    f64
	slope        f64
	rank         int
	is_full_rank bool
	r_diag_min   f64
	r_diag_max   f64
	diag_ratio   f64
	residual_l2  f64
	r_squared    f64
}

fn scaled_slice_norm(values []f64) f64 {
	mut scale := 0.0
	mut ssq := 1.0
	mut has_nonzero := false
	for val in values {
		v := math.abs(val)
		if v == 0.0 {
			continue
		}
		if !math.is_finite(v) {
			return math.inf(1)
		}
		if !has_nonzero {
			scale = v
			ssq = 1.0
			has_nonzero = true
		} else if scale < v {
			r := scale / v
			ssq = 1.0 + ssq * r * r
			scale = v
		} else {
			r := v / scale
			ssq += r * r
		}
	}
	if !has_nonzero {
		return 0.0
	}
	return scale * math.sqrt(ssq)
}

fn safe_mean(values []f64) f64 {
	mut m := 0.0
	mut k := 0
	for v in values {
		k++
		delta := v - m
		if math.is_finite(v) && math.is_finite(m) && !math.is_finite(delta) {
			m = m * (f64(k - 1) / f64(k)) + v / f64(k)
		} else {
			m += delta / f64(k)
		}
	}
	return m
}

fn scaled_subcol_norm(a []f64, rows int, cols int, col int, start_row int) f64 {
	mut scale := 0.0
	mut ssq := 1.0
	mut has_nonzero := false
	for i in start_row .. rows {
		v := math.abs(a[i * cols + col])
		if v == 0.0 {
			continue
		}
		if !has_nonzero {
			scale = v
			ssq = 1.0
			has_nonzero = true
		} else if scale < v {
			r := scale / v
			ssq = 1.0 + ssq * r * r
			scale = v
		} else {
			r := v / scale
			ssq += r * r
		}
	}
	if !has_nonzero {
		return 0.0
	}
	return scale * math.sqrt(ssq)
}

// fit_linear fits a 1D linear regression via column-pivoted Householder QR with explicit rank diagnostics.
pub fn fit_linear(x []f64, y []f64, opts FitOptions) !LinearFit {
	opts.validate()!
	if x.len != y.len {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'x and y lengths differ')
	}
	if x.len < 2 {
		return errors.new_literal(err_empty_input, .invalid_input, 'fit_linear requires at least 2 observations')
	}
	mut design := []f64{len: x.len * 2}
	defer {
		unsafe { design.free() }
	}
	for i in 0 .. x.len {
		design[i * 2] = 1.0
		design[i * 2 + 1] = x[i]
	}
	mut ols := fit_ols(design, x.len, 2, y, opts)!
	defer {
		ols.destroy()
	}
	intercept := ols.coeff_at(0)!
	slope := ols.coeff_at(1)!
	return LinearFit{
		intercept:    intercept
		slope:        slope
		rank:         ols.rank
		is_full_rank: ols.is_full_rank
		r_diag_min:   ols.r_diag_min
		r_diag_max:   ols.r_diag_max
		diag_ratio:   ols.diag_ratio
		residual_l2:  ols.residual_l2
		r_squared:    ols.r_squared
	}
}

// OlsFit holds multi-column pivoted Householder QR least-squares coefficients and rank diagnostics.
// Under RankPolicy.diagnose_rank, returns the basic (pivoted) solution with deficient pivoted columns set to 0.0.
// Single-owner heap container; do not copy after construction; call destroy() idempotently under -gc none.
pub struct OlsFit {
	valid bool
pub:
	rank         int
	cols         int
	is_full_rank bool
	r_diag_min   f64
	r_diag_max   f64
	diag_ratio   f64
	residual_l2  f64
	r_squared    f64
mut:
	coeffs []f64
}

// is_valid reports whether f is initialized and not destroyed.
pub fn (f OlsFit) is_valid() bool {
	return f.valid && f.coeffs.len == f.cols
}

// coeff_count returns the number of fitted coefficients.
pub fn (f OlsFit) coeff_count() int {
	return f.coeffs.len
}

// coeff_at returns the fitted coefficient at index (0 <= index < cols).
pub fn (f OlsFit) coeff_at(index int) !f64 {
	if !f.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized ols fit')
	}
	if index < 0 || index >= f.coeffs.len {
		return errors.new_literal(err_out_of_range, .invalid_input, 'coefficient index out of range')
	}
	return f.coeffs[index]
}

// destroy releases the owned coefficient slice idempotently under -gc none.
pub fn (mut f OlsFit) destroy() {
	if f.coeffs.cap > 0 {
		unsafe { f.coeffs.free() }
	}
	f = OlsFit{}
}

fn check_design_len(design_len int, rows int, cols int) ! {
	if rows > max_int / cols || design_len != rows * cols {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'design or y length mismatch')
	}
}

// fit_ols fits a row-major rows x cols design matrix against y via Householder QR.
pub fn fit_ols(design []f64, rows int, cols int, y []f64, opts FitOptions) !OlsFit {
	opts.validate()!
	if cols <= 0 || rows <= 0 || rows < cols {
		return errors.new_literal(err_empty_input, .invalid_input, 'invalid design dimensions')
	}
	if y.len != rows {
		return errors.new_literal(err_length_mismatch, .invalid_input, 'design or y length mismatch')
	}
	check_design_len(design.len, rows, cols)!
	for i in 0 .. design.len {
		if !math.is_finite(design[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in design matrix')
		}
	}
	for i in 0 .. y.len {
		if !math.is_finite(y[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value in y')
		}
	}
	mut a := []f64{len: rows * cols}
	mut rhs := []f64{len: rows}
	mut perm := []int{len: cols}
	defer {
		unsafe {
			a.free()
			rhs.free()
			perm.free()
		}
	}
	for i in 0 .. a.len {
		a[i] = design[i]
	}
	for i in 0 .. rows {
		rhs[i] = y[i]
	}
	for j in 0 .. cols {
		perm[j] = j
	}
	mut u_vec := []f64{len: rows}
	defer {
		unsafe { u_vec.free() }
	}
	for k in 0 .. cols {
		mut best_col := k
		mut best_norm := scaled_subcol_norm(a, rows, cols, k, k)
		for j in (k + 1) .. cols {
			nrm := scaled_subcol_norm(a, rows, cols, j, k)
			if nrm > best_norm {
				best_norm = nrm
				best_col = j
			}
		}
		if best_col != k {
			for i in 0 .. rows {
				tmp := a[i * cols + k]
				a[i * cols + k] = a[i * cols + best_col]
				a[i * cols + best_col] = tmp
			}
			tmp_p := perm[k]
			perm[k] = perm[best_col]
			perm[best_col] = tmp_p
		}
		mut col_scale := 0.0
		for i in k .. rows {
			av := math.abs(a[i * cols + k])
			if av > col_scale {
				col_scale = av
			}
		}
		if col_scale == 0.0 {
			continue
		}
		mut sum_sq := 0.0
		for i in k .. rows {
			si := a[i * cols + k] / col_scale
			u_vec[i - k] = si
			sum_sq += si * si
		}
		norm_s := math.sqrt(sum_sq)
		sk := u_vec[0]
		alpha_s := if sk >= 0.0 { -norm_s } else { norm_s }
		r_kk := alpha_s * col_scale
		if !math.is_finite(r_kk) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'qr diagonal overflowed to non-finite')
		}
		u_vec[0] = sk - alpha_s
		mut v_sq := 0.0
		for idx in 0 .. (rows - k) {
			v_sq += u_vec[idx] * u_vec[idx]
		}
		v_norm := math.sqrt(v_sq)
		if v_norm > 0.0 {
			for idx in 0 .. (rows - k) {
				u_vec[idx] /= v_norm
			}
		}
		a[k * cols + k] = r_kk
		for i in (k + 1) .. rows {
			a[i * cols + k] = 0.0
		}
		for j in (k + 1) .. cols {
			mut max_abs_j := 0.0
			for i in k .. rows {
				av := math.abs(a[i * cols + j])
				if av > max_abs_j {
					max_abs_j = av
				}
			}
			if max_abs_j == 0.0 {
				continue
			}
			mut dot_s := 0.0
			for i in k .. rows {
				dot_s += u_vec[i - k] * (a[i * cols + j] / max_abs_j)
			}
			factor := 2.0 * dot_s
			for i in k .. rows {
				a[i * cols + j] -= (factor * u_vec[i - k]) * max_abs_j
				if !math.is_finite(a[i * cols + j]) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'qr update overflowed to non-finite')
				}
			}
		}
		mut max_abs_rhs := 0.0
		for i in k .. rows {
			av := math.abs(rhs[i])
			if av > max_abs_rhs {
				max_abs_rhs = av
			}
		}
		if max_abs_rhs > 0.0 {
			mut rhs_dot_s := 0.0
			for i in k .. rows {
				rhs_dot_s += u_vec[i - k] * (rhs[i] / max_abs_rhs)
			}
			rhs_factor := 2.0 * rhs_dot_s
			for i in k .. rows {
				rhs[i] -= (rhs_factor * u_vec[i - k]) * max_abs_rhs
				if !math.is_finite(rhs[i]) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'qr rhs update overflowed to non-finite')
				}
			}
		}
	}
	mut r_diag_max := 0.0
	mut r_diag_min := math.abs(a[0])
	for j in 0 .. cols {
		d := math.abs(a[j * cols + j])
		if d > r_diag_max {
			r_diag_max = d
		}
		if d < r_diag_min {
			r_diag_min = d
		}
	}
	threshold := opts.rank_tol * r_diag_max
	mut rank := 0
	if r_diag_max > 0.0 {
		for j in 0 .. cols {
			if math.abs(a[j * cols + j]) > threshold {
				rank++
			} else {
				break
			}
		}
	}
	is_full_rank := rank == cols
	if !is_full_rank && opts.rank_policy == .require_full_rank {
		return errors.new_literal(err_rank_deficient, .invalid_input, 'design matrix is rank deficient')
	}
	mut z := []f64{len: cols}
	defer {
		unsafe { z.free() }
	}
	for j := rank - 1; j >= 0; j-- {
		mut s := rhs[j]
		for c in (j + 1) .. rank {
			s -= a[j * cols + c] * z[c]
		}
		z[j] = s / a[j * cols + j]
	}
	mut coeffs := []f64{len: cols}
	mut committed := false
	defer {
		if !committed {
			unsafe { coeffs.free() }
		}
	}
	for j in 0 .. cols {
		coeffs[perm[j]] = z[j]
	}
	for j in 0 .. cols {
		if !math.is_finite(coeffs[j]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite ols coefficient')
		}
	}
	mut res := []f64{len: rows}
	defer {
		unsafe { res.free() }
	}
	for i in 0 .. rows {
		mut pred := 0.0
		for j in 0 .. cols {
			pred += design[i * cols + j] * coeffs[j]
		}
		res[i] = y[i] - pred
		if !math.is_finite(res[i]) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite ols residual')
		}
	}
	residual_l2 := scaled_slice_norm(res)
	if !math.is_finite(residual_l2) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite residual norm')
	}
	mut y_is_const := true
	for i in 1 .. rows {
		if y[i] != y[0] {
			y_is_const = false
			break
		}
	}
	mut r_squared := 0.0
	if y_is_const {
		const_tol := 1e-12 * math.abs(y[0]) * math.sqrt(f64(rows))
		r_squared = if residual_l2 <= const_tol { 1.0 } else { 0.0 }
	} else {
		y_mean := safe_mean(y)
		mut dy_buf := []f64{len: rows}
		defer {
			unsafe { dy_buf.free() }
		}
		for i in 0 .. rows {
			dy_buf[i] = y[i] - y_mean
		}
		sst_norm := scaled_slice_norm(dy_buf)
		if !math.is_finite(sst_norm) || sst_norm == 0.0 {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite total sum of squares norm')
		}
		ratio := residual_l2 / sst_norm
		r_squared = 1.0 - ratio * ratio
	}
	diag_ratio := if is_full_rank && r_diag_min > 0.0 { r_diag_max / r_diag_min } else { 0.0 }
	if !math.is_finite(r_diag_min) || !math.is_finite(r_diag_max)
		|| !math.is_finite(diag_ratio) || !math.is_finite(r_squared) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite ols diagnostics')
	}
	committed = true
	return OlsFit{
		valid:        true
		rank:         rank
		cols:         cols
		is_full_rank: is_full_rank
		r_diag_min:   r_diag_min
		r_diag_max:   r_diag_max
		diag_ratio:   diag_ratio
		residual_l2:  residual_l2
		r_squared:    r_squared
		coeffs:       coeffs
	}
}
