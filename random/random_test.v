module random

import math

fn test_pcg32_v1_golden_vectors() {
	mut rng := seeded(Seed{ lo: 42, hi: 54 }, .pcg32_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert rng.is_valid()
	assert rng.algorithm() == .pcg32_v1

	u0 := rng.next_u32() or {
		unsafe { err.free() }
		assert false
		return
	}
	u1 := rng.next_u32() or {
		unsafe { err.free() }
		assert false
		return
	}
	u2 := rng.next_u32() or {
		unsafe { err.free() }
		assert false
		return
	}
	u3 := rng.next_u32() or {
		unsafe { err.free() }
		assert false
		return
	}
	assert u0 == u32(0xa15c02b7)
	assert u1 == u32(0x7b47f409)
	assert u2 == u32(0xba1d3330)
	assert u3 == u32(0x83d2f293)
}

fn test_pcg32_v1_u64_and_split_golden_vectors() {
	mut rng := seeded(Seed{ lo: 42, hi: 54 }, .pcg32_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	first_u64 := rng.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	assert first_u64 == u64(0xa15c02b77b47f409)

	mut child := rng.split() or {
		unsafe { err.free() }
		assert false
		return
	}
	child_u64 := child.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	parent_u64 := rng.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	assert child_u64 == u64(0x005a4e2b53082025)
	assert parent_u64 == u64(0xbfc6a3ad812fff6d)
}

fn test_xoshiro256ss_v1_golden_and_split_vectors() {
	mut rng := seeded(Seed{ lo: 42, hi: 7 }, .xoshiro256ss_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert rng.is_valid()
	assert rng.algorithm() == .xoshiro256ss_v1

	u0 := rng.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	u1 := rng.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	assert u0 == u64(0x550fdc7b78596512)
	assert u1 == u64(0x6bdb06f064437691)

	mut child := rng.split() or {
		unsafe { err.free() }
		assert false
		return
	}
	child_u64 := child.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	parent_u64 := rng.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	assert child_u64 == u64(0x859c7b3d02552990)
	assert parent_u64 == u64(0x82240187a6a5673e)
}

fn test_fail_closed_validation_and_error_atomicity() {
	if _ := seeded(seed_from_u64(42), .unset) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_algorithm
	}

	mut uninit_box := [Rng{}]
	assert !uninit_box[0].is_valid()
	if _ := uninit_box[0].next_u64() {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_uninitialized
	}
	if _ := uninit_box[0].next_u32() {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_uninitialized
	}
	if _ := uninit_box[0].split() {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_uninitialized
	}
	mut items := [1, 2, 3]
	uninit_box[0].shuffle(mut items) or {
		code := err.code()
		unsafe { err.free() }
		assert code == err_uninitialized
	}
	unsafe { uninit_box.free() }
	assert items[0] == 1 && items[1] == 2 && items[2] == 3
	unsafe { items.free() }

	// Error atomicity: bounded(0) does not advance state
	mut r1 := seeded(seed_from_u64(99), .xoshiro256ss_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	mut r2 := seeded(seed_from_u64(99), .xoshiro256ss_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	if _ := r1.next_u64_bounded(0) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_bound
	}
	a1 := r1.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	a2 := r2.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	assert a1 == a2

	// Error atomicity: normal invalid sigma preserves cached spare & state
	mut n1 := seeded(seed_from_u64(77), .pcg32_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	mut n2 := seeded(seed_from_u64(77), .pcg32_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	// First call populates spare
	v1_a := n1.normal(0.0, 1.0) or {
		unsafe { err.free() }
		assert false
		return
	}
	v2_a := n2.normal(0.0, 1.0) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert v1_a == v2_a
	if _ := n1.normal(0.0, -1.0) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_param
	}
	if _ := n1.normal(math.nan(), 1.0) {
		assert false
	} else {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_param
	}
	v1_b := n1.normal(0.0, 1.0) or {
		unsafe { err.free() }
		assert false
		return
	}
	v2_b := n2.normal(0.0, 1.0) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert v1_b == v2_b
}

fn test_distributions_and_sampling() {
	rng_init := seeded(seed_from_u64(2026), .xoshiro256ss_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	mut rng_box := [rng_init]

	// bound == 1 consumes 0 draws
	mut rng_copy := rng_box[0]
	b1 := rng_box[0].next_u64_bounded(1) or {
		unsafe { err.free() }
		unsafe { rng_box.free() }
		assert false
		return
	}
	assert b1 == 0
	assert rng_box[0].next_u64() or {
		unsafe { err.free() }
		unsafe { rng_box.free() }
		assert false
		return
	} == rng_copy.next_u64() or {
		unsafe { err.free() }
		unsafe { rng_box.free() }
		assert false
		return
	}

	// range_i64 full span [min_i64, max_i64)
	for _ in 0 .. 100 {
		v := rng_box[0].range_i64(min_i64, max_i64) or {
			unsafe { err.free() }
			unsafe { rng_box.free() }
			assert false
			return
		}
		assert v >= min_i64 && v < max_i64
	}

	// uniform_f64 wide span & adjacent f64s
	for _ in 0 .. 50 {
		u := rng_box[0].uniform_f64(-1e308, 1e308) or {
			unsafe { err.free() }
			unsafe { rng_box.free() }
			assert false
			return
		}
		assert math.is_finite(u) && u >= -1e308 && u < 1e308
	}
	adj_lo := 1.0
	adj_hi := math.nextafter(1.0, 2.0)
	for _ in 0 .. 20 {
		u := rng_box[0].uniform_f64(adj_lo, adj_hi) or {
			unsafe { err.free() }
			unsafe { rng_box.free() }
			assert false
			return
		}
		assert u == adj_lo
	}

	// exponential & bernoulli
	for _ in 0 .. 20 {
		e := rng_box[0].exponential(2.5) or {
			unsafe { err.free() }
			unsafe { rng_box.free() }
			assert false
			return
		}
		assert math.is_finite(e) && e >= 0.0
		assert !(rng_box[0].bernoulli(0.0) or {
			unsafe { err.free() }
			unsafe { rng_box.free() }
			assert false
			return
		})
		assert rng_box[0].bernoulli(1.0) or {
			unsafe { err.free() }
			unsafe { rng_box.free() }
			assert false
			return
		}
	}

	// sample_indices_into distinctness and error atomicity
	mut out := []int{len: 8, init: -1}
	rng_box[0].sample_indices_into(20, mut out) or {
		unsafe { err.free() }
		unsafe { out.free() }
		unsafe { rng_box.free() }
		assert false
		return
	}
	for i := 0; i < out.len; i++ {
		assert out[i] >= 0 && out[i] < 20
		for j := i + 1; j < out.len; j++ {
			assert out[i] != out[j]
		}
	}
	unsafe { out.free() }
	mut small_out := [10, 20, 30, 40, 50, 60]
	rng_box[0].sample_indices_into(5, mut small_out) or {
		code := err.code()
		unsafe { err.free() }
		assert code == err_invalid_sample_size
	}
	unsafe { rng_box.free() }
	assert small_out[0] == 10 && small_out[5] == 60
	unsafe { small_out.free() }
}

fn worker_sum(r_init Rng, count int) u64 {
	mut r := r_init
	mut acc := u64(0)
	for _ in 0 .. count {
		v := r.next_u64() or {
			unsafe { err.free() }
			return 0
		}
		acc ^= v
	}
	return acc
}

fn test_concurrent_split_streams_tsan() {
	mut root := seeded(Seed{ lo: 12345, hi: 67890 }, .xoshiro256ss_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	c0 := root.split() or {
		unsafe { err.free() }
		assert false
		return
	}
	c1 := root.split() or {
		unsafe { err.free() }
		assert false
		return
	}
	c2 := root.split() or {
		unsafe { err.free() }
		assert false
		return
	}
	c3 := root.split() or {
		unsafe { err.free() }
		assert false
		return
	}
	t0 := spawn worker_sum(c0, 1000)
	t1 := spawn worker_sum(c1, 1000)
	t2 := spawn worker_sum(c2, 1000)
	t3 := spawn worker_sum(c3, 1000)
	s0 := t0.wait()
	s1 := t1.wait()
	s2 := t2.wait()
	s3 := t3.wait()
	assert s0 != s1 && s1 != s2 && s2 != s3 && s0 != s3
}

fn test_phase4_lemire_rejection_regression() {
	mut r := seeded(seed_from_u64(1), .pcg32_v1) or {
		unsafe { err.free() }
		assert false
		return
	}
	b := r.next_u64_bounded((u64(1) << 63) + 1) or {
		unsafe { err.free() }
		assert false
		return
	}
	assert b == u64(0x69a84e9a85c997a5)
	next := r.next_u64() or {
		unsafe { err.free() }
		assert false
		return
	}
	assert next == u64(0x8aa467768c532036)
}
