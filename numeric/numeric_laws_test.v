module numeric

import math

fn oracle_pairwise(xs []f64, lo int, hi int) f64 {
	len := hi - lo
	if len <= 16 {
		mut s := 0.0
		for i := lo; i < hi; i++ {
			s += xs[i]
		}
		return s
	}
	mid := lo + len / 2
	return oracle_pairwise(xs, lo, mid) + oracle_pairwise(xs, mid, hi)
}

fn oracle_two_pass_variance(xs []f64, ddof int) f64 {
	mut sum := 0.0
	for x in xs {
		sum += x
	}
	m := sum / f64(xs.len)
	mut ss := 0.0
	for x in xs {
		d := x - m
		ss += d * d
	}
	return ss / f64(xs.len - ddof)
}

fn test_law_pairwise_midpoint_matches_recursive_oracle() ! {
	lengths := [0, 1, 15, 16, 17, 32, 33, 64, 65, 129]
	defer {
		unsafe {
			lengths.free()
		}
	}
	mut seed := u64(0x123456789abcdef0)
	for n in lengths {
		seed = check_pairwise_midpoint(n, seed)!
	}
}

fn check_pairwise_midpoint(n int, start_seed u64) !u64 {
	mut xs := []f64{len: n}
	defer {
		unsafe {
			xs.free()
		}
	}
	mut seed := start_seed
	for i := 0; i < n; i++ {
		seed = seed * u64(6364136223846793005) + u64(1442695040888963407)
		xs[i] = f64(i64(seed >> 32)) * 1e-7
	}
	got := sum_pairwise(xs, .reject)!
	want := if n == 0 { 0.0 } else { oracle_pairwise(xs, 0, n) }
	assert math.f64_bits(got) == math.f64_bits(want)
	return seed
}

fn test_law_accumulator_merge_associativity() ! {
	mut xs := []f64{len: 50}
	for i := 0; i < 50; i++ {
		xs[i] = f64(i + 1) * 0.125
	}
	defer {
		unsafe {
			xs.free()
		}
	}
	mut left := new_accumulator(.reject)!
	mut right := new_accumulator(.reject)!
	mut direct := new_accumulator(.reject)!
	for i := 0; i < 50; i++ {
		direct.add(xs[i])!
		if i < 25 {
			left.add(xs[i])!
		} else {
			right.add(xs[i])!
		}
	}
	merged := left.merge(right)!
	assert merged.count() == 50
	assert left.count() == 25
	assert right.count() == 25
	assert math.abs(merged.sum()! - direct.sum()!) < 1e-14
}

fn test_law_welford_matches_two_pass_oracle() ! {
	xs := [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0, 1e9 + 5.0]
	defer {
		unsafe {
			xs.free()
		}
	}
	for ddof := 0; ddof <= 2; ddof++ {
		got := variance(xs, ddof, .reject)!
		want := oracle_two_pass_variance(xs, ddof)
		assert math.abs(got - want) < 1e-10
	}
}
