module random

import math

fn test_law_chi_squared_uniformity_non_power_of_two() {
	algos := [Algorithm.pcg32_v1, Algorithm.xoshiro256ss_v1]!
	for algo in algos {
		mut rng := seeded(Seed{ lo: 1337, hi: 7331 }, algo) or {
			unsafe { err.free() }
			assert false
			return
		}
		bound := u64(7)
		draws := 14000
		mut counts := [7]int{}
		for _ in 0 .. draws {
			v := rng.next_u64_bounded(bound) or {
				unsafe { err.free() }
				assert false
				return
			}
			assert v < bound
			counts[int(v)]++
		}
		expected := f64(draws) / f64(bound)
		mut chi2 := 0.0
		for c in counts {
			diff := f64(c) - expected
			chi2 += (diff * diff) / expected
		}
		// 6 degrees of freedom: p < 0.0001 threshold is ~27.86
		assert chi2 < 27.86
	}
}

fn test_law_lemire_rejection_and_bounded_range() {
	mut rng := seeded(seed_from_u64(987654321), .pcg32_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	// Non-power-of-two large prime bound triggers Lemire rejection path
	bound := u64(1000003)
	for _ in 0 .. 5000 {
		v := rng.next_u64_bounded(bound) or {
			unsafe { err.free() }
			assert false
			return
		}
		assert v < bound
	}

	// Verify range_i64 spans negative and positive halves across [min_i64, max_i64)
	mut seen_neg := false
	mut seen_pos := false
	for _ in 0 .. 200 {
		v := rng.range_i64(min_i64, max_i64) or {
			unsafe { err.free() }
			assert false
			return
		}
		if v < 0 {
			seen_neg = true
		} else {
			seen_pos = true
		}
	}
	assert seen_neg && seen_pos
}

fn run_law_unit_f64_and_shuffle() ! {
	mut rng_box := [seeded(seed_from_u64(424242), .xoshiro256ss_v1)!]
	defer {
		unsafe { rng_box.free() }
	}
	for _ in 0 .. 1000 {
		u := rng_box[0].next_f64_unit()!
		assert math.is_finite(u) && u >= 0.0 && u < 1.0
	}

	mut arr := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
	defer {
		unsafe { arr.free() }
	}
	rng_box[0].shuffle(mut arr)!
	mut seen := [10]bool{}
	for x in arr {
		assert x >= 0 && x < 10
		assert !seen[x]
		seen[x] = true
	}
}

fn test_law_unit_f64_and_shuffle_multiset_preservation() {
	run_law_unit_f64_and_shuffle() or {
		unsafe { err.free() }
		assert false
	}
}

fn run_law_sample_indices_uniform_ordered() ! {
	mut rng_box := [seeded(seed_from_u64(2026), .xoshiro256ss_v1)!]
	mut out := []int{len: 8}
	defer {
		unsafe {
			rng_box.free()
			out.free()
		}
	}
	mut non_monotonic := false
	for _ in 0 .. 50 {
		rng_box[0].sample_indices_into(20, mut out)!
		for i := 0; i < out.len; i++ {
			assert out[i] >= 0 && out[i] < 20
			if i > 0 && out[i] < out[i - 1] {
				non_monotonic = true
			}
			for j := i + 1; j < out.len; j++ {
				assert out[i] != out[j]
			}
		}
	}
	assert non_monotonic

	// Full population sample_indices_into (out.len == population) is a valid permutation
	mut perm := []int{len: 12}
	defer {
		unsafe { perm.free() }
	}
	rng_box[0].sample_indices_into(12, mut perm)!
	mut seen := [12]bool{}
	for x in perm {
		assert x >= 0 && x < 12
		assert !seen[x]
		seen[x] = true
	}
}

fn test_law_sample_indices_uniform_ordered() {
	run_law_sample_indices_uniform_ordered() or {
		unsafe { err.free() }
		assert false
	}
}
