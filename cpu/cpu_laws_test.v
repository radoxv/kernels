module cpu

fn test_law_isa_os_gating_all_combinations() {
	all_bits := known_feature_mask | (u64(1) << 63)
	for os_avx in [false, true] {
		for os_512 in [false, true] {
			f := synthetic_features(.amd64, all_bits, os_avx, os_512)
			assert (f.bits() & ~known_feature_mask) == 0
			assert !f.is_host_verified()
			if !os_avx {
				assert !f.has(.avx)
				assert !f.has(.avx2)
				assert !f.has(.fma)
				assert !f.has(.f16c)
				assert !f.has(.avx512f)
				assert !f.has(.avx512dq)
				assert !f.has(.avx512bw)
				assert !f.has(.avx512vl)
				assert !f.has(.avx512vnni)
			} else {
				assert f.has(.avx)
				assert f.has(.avx2)
				assert f.has(.fma)
				assert f.has(.f16c)
				assert f.has(.avx512f) == os_512
				assert f.has(.avx512dq) == os_512
				assert f.has(.avx512bw) == os_512
				assert f.has(.avx512vl) == os_512
				assert f.has(.avx512vnni) == os_512
			}
			assert !f.supports_mask(u64(1) << 50)
		}
	}
}

fn test_law_choose_kernel_deterministic_tie_break() ! {
	candidates := [
		KernelCandidate{
			id:            30
			name:          'scalar_hi_id'
			required_mask: 0
			priority:      5
		},
		KernelCandidate{
			id:            10
			name:          'scalar_lo_id'
			required_mask: 0
			priority:      5
		},
		KernelCandidate{
			id:            20
			name:          'sse42_same_prio'
			required_mask: feature_bit(.sse42)
			priority:      5
		},
		KernelCandidate{
			id:            5
			name:          'avx2_hi_prio'
			required_mask: feature_bit(.avx2)
			priority:      10
		},
	]
	defer {
		unsafe {
			candidates.free()
		}
	}

	f_sse := synthetic_features(.amd64, feature_bit(.sse42), false, false)
	c_sse := choose_kernel(f_sse, candidates, .best_available)!
	assert c_sse.id == 10 && c_sse.used_fallback

	f_avx2 := synthetic_features(.amd64, feature_bit(.sse42) | feature_bit(.avx2), true,
		false)
	c_avx2 := choose_kernel(f_avx2, candidates, .best_available)!
	assert c_avx2.id == 5 && !c_avx2.used_fallback

	c_scalar := choose_kernel(f_avx2, candidates, .force_scalar)!
	assert c_scalar.id == 10 && c_scalar.used_fallback
}

fn test_law_host_dispatch_mask_invariants() {
	sc := simd_compiled()
	dm := host_dispatch_mask()
	f := features()
	assert (dm & ~known_feature_mask) == 0
	assert f.supports_mask(dm)
	if sc {
		assert dm == f.bits()
		assert f.arch() == .amd64
	} else {
		assert dm == 0
	}
}
