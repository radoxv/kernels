module cpu

import base.errors
import os

fn C.kernels_parse_u64_dec(s &char, out &u64) i32
fn C.kernels_parse_cache_size(s &char, out &u64) i32

fn probe_worker(iters int) {
	candidates := [
		KernelCandidate{
			id:            1
			name:          'scalar'
			required_mask: 0
			priority:      1
		},
		KernelCandidate{
			id:            2
			name:          'avx2'
			required_mask: feature_bit(.avx2)
			priority:      10
		},
	]
	defer {
		unsafe {
			candidates.free()
		}
	}
	for _ in 0 .. iters {
		f := features()
		sc := simd_compiled()
		dm := host_dispatch_mask()
		t := topology()
		c := cache_info()
		assert f.is_host_verified()
		assert f.pointer_bits() == 32 || f.pointer_bits() == 64
		if sc {
			assert f.arch() == .amd64
			assert dm == f.bits()
		} else {
			assert dm == 0
		}
		assert t.logical_cores >= 1
		if t.physical_known {
			assert t.physical_cores >= 1 && t.physical_cores <= t.logical_cores
		}
		if ls := c.line_size() {
			assert ls >= 16 && (ls & (ls - 1)) == 0
		}
		if choice := choose_kernel(f, candidates, .best_available) {
			assert choice.id == 1 || choice.id == 2
		} else {
			errors.destroy_error(err)
			assert false
			return
		}
	}
}

fn test_host_features_and_topology() {
	f := features()
	assert f.is_host_verified()
	assert f.pointer_bits() == 32 || f.pointer_bits() == 64
	if f.has(.avx) || f.has(.avx2) || f.has(.fma) {
		assert f.os_avx_state()
	}
	if f.has(.avx512f) {
		assert f.os_avx512_state() && f.has(.avx2)
	}

	t := topology()
	assert t.logical_cores >= 1
	if t.physical_known {
		assert t.physical_cores >= 1 && t.physical_cores <= t.logical_cores
	} else {
		assert t.physical_cores == 0
	}

	c := cache_info()
	if ls := c.line_size() {
		assert ls >= 16 && (ls & (ls - 1)) == 0
	}
	if l1 := c.l1d() {
		assert l1 > 0
	}
	if l2 := c.l2() {
		assert l2 > 0
	}
	if l3 := c.l3() {
		assert l3 > 0
	}
}

fn test_synthetic_features_osxsave_gating() {
	raw := feature_bit(.sse42) | feature_bit(.avx) | feature_bit(.avx2) | feature_bit(.fma) | feature_bit(.avx512f)
	gated_off := synthetic_features(.amd64, raw, false, true)
	assert !gated_off.is_host_verified()
	assert gated_off.arch() == .amd64
	assert gated_off.has(.sse42)
	assert !gated_off.has(.avx)
	assert !gated_off.has(.avx2)
	assert !gated_off.has(.fma)
	assert !gated_off.has(.avx512f)

	gated_on := synthetic_features(.amd64, raw, true, false)
	assert gated_on.has(.avx)
	assert gated_on.has(.avx2)
	assert gated_on.has(.fma)
	assert !gated_on.has(.avx512f)

	no_avx2 := synthetic_features(.amd64, feature_bit(.avx512f) | feature_bit(.avx), true,
		true)
	assert no_avx2.has(.avx)
	assert !no_avx2.has(.avx512f)
}

fn test_choose_kernel_selection_and_errors() ! {
	candidates := [
		KernelCandidate{
			id:            1
			name:          'scalar'
			required_mask: 0
			priority:      1
		},
		KernelCandidate{
			id:            2
			name:          'avx2'
			required_mask: feature_bit(.avx2)
			priority:      10
		},
		KernelCandidate{
			id:            3
			name:          'avx512'
			required_mask: feature_bit(.avx512f)
			priority:      20
		},
	]
	defer {
		unsafe {
			candidates.free()
		}
	}

	f_avx2 := synthetic_features(.amd64, feature_bit(.avx2), true, false)
	c1 := choose_kernel(f_avx2, candidates, .best_available)!
	assert c1.id == 2 && c1.index == 1 && !c1.used_fallback

	f_no_os := synthetic_features(.amd64, feature_bit(.avx2) | feature_bit(.avx512f),
		false, false)
	c2 := choose_kernel(f_no_os, candidates, .best_available)!
	assert c2.id == 1 && c2.index == 0 && c2.used_fallback

	c3 := choose_kernel(f_avx2, candidates, .force_scalar)!
	assert c3.id == 1 && c3.used_fallback

	if _ := choose_kernel(f_avx2, candidates, .unset) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		assert errors.category_of(err) == .invalid_input
		errors.destroy_error(err)
	}

	empty := []KernelCandidate{}
	defer {
		unsafe {
			empty.free()
		}
	}
	if _ := choose_kernel(f_avx2, empty, .best_available) {
		assert false
	} else {
		assert errors.code_of(err) == err_empty_candidates
		errors.destroy_error(err)
	}

	no_fallback := [
		KernelCandidate{
			id:            10
			name:          'avx2'
			required_mask: feature_bit(.avx2)
			priority:      5
		},
	]
	defer {
		unsafe {
			no_fallback.free()
		}
	}
	if _ := choose_kernel(f_avx2, no_fallback, .best_available) {
		assert false
	} else {
		assert errors.code_of(err) == err_no_scalar_fallback
		errors.destroy_error(err)
	}

	bad_name := [
		KernelCandidate{
			id:            1
			name:          ''
			required_mask: 0
			priority:      1
		},
	]
	defer {
		unsafe {
			bad_name.free()
		}
	}
	if _ := choose_kernel(f_avx2, bad_name, .best_available) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_candidate
		errors.destroy_error(err)
	}

	bad_mask := [
		KernelCandidate{
			id:            1
			name:          'scalar'
			required_mask: 0
			priority:      1
		},
		KernelCandidate{
			id:            2
			name:          'bogus'
			required_mask: u64(1) << 60
			priority:      5
		},
	]
	defer {
		unsafe {
			bad_mask.free()
		}
	}
	if _ := choose_kernel(f_avx2, bad_mask, .best_available) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_candidate
		errors.destroy_error(err)
	}

	dup_ids := [
		KernelCandidate{
			id:            7
			name:          'scalar_a'
			required_mask: 0
			priority:      1
		},
		KernelCandidate{
			id:            7
			name:          'scalar_b'
			required_mask: 0
			priority:      2
		},
	]
	defer {
		unsafe {
			dup_ids.free()
		}
	}
	if _ := choose_kernel(f_avx2, dup_ids, .best_available) {
		assert false
	} else {
		assert errors.code_of(err) == err_duplicate_candidate
		assert errors.category_of(err) == .conflict
		errors.destroy_error(err)
	}
}

fn cpuinfo_has_flag(buf []u8, n int, flag string) bool {
	if flag == '' || n <= 0 {
		return false
	}
	mut line_start := 0
	for line_start < n {
		mut line_end := line_start
		for line_end < n && buf[line_end] != `\n` {
			line_end++
		}
		if line_end - line_start >= 5 && buf[line_start] == `f` && buf[line_start + 1] == `l`
			&& buf[line_start + 2] == `a` && buf[line_start + 3] == `g`
			&& buf[line_start + 4] == `s` {
			mut colon := line_start + 5
			for colon < line_end && buf[colon] != `:` {
				colon++
			}
			if colon < line_end {
				mut pos := colon + 1
				for pos < line_end {
					for pos < line_end && (buf[pos] == ` ` || buf[pos] == `\t`) {
						pos++
					}
					tok_start := pos
					for pos < line_end && buf[pos] != ` ` && buf[pos] != `\t` {
						pos++
					}
					if pos - tok_start == flag.len {
						mut matched := true
						for k := 0; k < flag.len; k++ {
							if buf[tok_start + k] != flag[k] {
								matched = false
								break
							}
						}
						if matched {
							return true
						}
					}
				}
			}
			return false
		}
		line_start = line_end + 1
	}
	return false
}

fn test_host_arch_and_cpuinfo_crosscheck() {
	f := features()
	$if amd64 {
		assert f.arch() == .amd64
	} $else $if arm64 {
		assert f.arch() == .arm64
	}
	$if linux && amd64 {
		if mut file := os.open('/proc/cpuinfo') {
			defer {
				file.close()
			}
			mut buf := []u8{len: 8192}
			defer {
				unsafe {
					buf.free()
				}
			}
			if n := file.read(mut buf) {
				assert f.has(.sse42) == cpuinfo_has_flag(buf, n, 'sse4_2')
				assert f.has(.popcnt) == cpuinfo_has_flag(buf, n, 'popcnt')
			} else {
				unsafe {
					err.free()
				}
			}
		} else {
			unsafe {
				err.free()
			}
		}
	}
}

fn test_concurrent_host_probes_tsan() {
	t0 := spawn probe_worker(200)
	t1 := spawn probe_worker(200)
	t2 := spawn probe_worker(200)
	t3 := spawn probe_worker(200)
	t0.wait()
	t1.wait()
	t2.wait()
	t3.wait()
}

struct DispatchRaceResult {
	simd bool
	mask u64
	bits u64
}

fn dispatch_race_worker(iters int) DispatchRaceResult {
	first_simd := simd_compiled()
	first_mask := host_dispatch_mask()
	first_bits := features().bits()
	for _ in 0 .. iters {
		sc := simd_compiled()
		dm := host_dispatch_mask()
		fb := features().bits()
		assert sc == first_simd
		assert dm == first_mask
		assert fb == first_bits
	}
	return DispatchRaceResult{
		simd: first_simd
		mask: first_mask
		bits: first_bits
	}
}

fn test_simd_compiled_and_host_dispatch_mask() {
	sc := simd_compiled()
	dm := host_dispatch_mask()
	f := features()
	if !sc {
		assert dm == 0
	} else {
		assert dm == f.bits()
		assert f.arch() == .amd64
	}
	assert simd_compiled() == sc
	assert host_dispatch_mask() == dm
}

fn test_concurrent_dispatch_cache_tsan() {
	t0 := spawn dispatch_race_worker(200)
	t1 := spawn dispatch_race_worker(200)
	t2 := spawn dispatch_race_worker(200)
	t3 := spawn dispatch_race_worker(200)
	r0 := t0.wait()
	r1 := t1.wait()
	r2 := t2.wait()
	r3 := t3.wait()
	assert r0.simd == r1.simd && r1.simd == r2.simd && r2.simd == r3.simd
	assert r0.mask == r1.mask && r1.mask == r2.mask && r2.mask == r3.mask
	assert r0.bits == r1.bits && r1.bits == r2.bits && r2.bits == r3.bits
	if r0.simd {
		assert r0.mask == r0.bits
	} else {
		assert r0.mask == 0
	}
}

fn test_linux_sysfs_parsers_bounds_and_errno_preservation() {
	$if linux {
		mut out := u64(0xdeadbeef)
		saved_errno := C.errno
		C.errno = 42

		// Reject overflow, ERANGE, bad suffix, empty, leading sign, and nil without mutating out or clobbering errno.
		assert C.kernels_parse_u64_dec(c'99999999999999999999999999999', &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42
		assert C.kernels_parse_u64_dec(c'-1', &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42
		assert C.kernels_parse_u64_dec(c'123abc', &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42
		assert C.kernels_parse_u64_dec(unsafe { nil }, &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42

		assert C.kernels_parse_cache_size(c'18446744073709551615K', &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42
		assert C.kernels_parse_cache_size(c'99999999999999999999999999999', &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42
		assert C.kernels_parse_cache_size(c'32Kjunk', &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42
		assert C.kernels_parse_cache_size(c'32KB', &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42
		assert C.kernels_parse_cache_size(c'32T', &out) == 0
		assert out == u64(0xdeadbeef) && C.errno == 42

		// Valid decimal and unit-suffixed values parse cleanly and preserve errno.
		assert C.kernels_parse_u64_dec(c'18446744073709551615', &out) == 1
		assert out == max_u64 && C.errno == 42
		assert C.kernels_parse_cache_size(c'32K', &out) == 1
		assert out == u64(32 * 1024) && C.errno == 42
		assert C.kernels_parse_cache_size(c'16M', &out) == 1
		assert out == u64(16 * 1024 * 1024) && C.errno == 42
		assert C.kernels_parse_cache_size(c'1G', &out) == 1
		assert out == u64(1024 * 1024 * 1024) && C.errno == 42
		assert C.kernels_parse_cache_size(c'65536', &out) == 1
		assert out == u64(65536) && C.errno == 42

		C.errno = saved_errno
	}
}

fn test_extended_x86_features_and_cached_snapshot() {
	// Verify OS XSAVE (XCR0 0x06 / 0xE6) and hierarchy gating for f16c and AVX-512 sub-extensions.
	all_ext := feature_bit(.sse42) | feature_bit(.avx) | feature_bit(.avx2) | feature_bit(.fma) | feature_bit(.f16c) | feature_bit(.avx512f) | feature_bit(.avx512dq) | feature_bit(.avx512bw) | feature_bit(.avx512vl) | feature_bit(.avx512vnni)

	no_os_avx := synthetic_features(.amd64, all_ext, false, true)
	assert no_os_avx.has(.sse42)
	assert !no_os_avx.has(.f16c)
	assert !no_os_avx.has(.avx512f)
	assert !no_os_avx.has(.avx512dq)
	assert !no_os_avx.has(.avx512bw)
	assert !no_os_avx.has(.avx512vl)
	assert !no_os_avx.has(.avx512vnni)

	avx_only := synthetic_features(.amd64, all_ext, true, false)
	assert avx_only.has(.avx2)
	assert avx_only.has(.f16c)
	assert !avx_only.has(.avx512f)
	assert !avx_only.has(.avx512dq)
	assert !avx_only.has(.avx512bw)
	assert !avx_only.has(.avx512vl)
	assert !avx_only.has(.avx512vnni)

	// f16c also requires avx hardware bit in addition to os_avx_state.
	f16c_no_avx := synthetic_features(.amd64, feature_bit(.f16c), true, false)
	assert !f16c_no_avx.has(.f16c)

	// Sub-extensions require avx512f in addition to os_avx512_state and avx2.
	no_512f := synthetic_features(.amd64, feature_bit(.avx) | feature_bit(.avx2) | feature_bit(.avx512dq) | feature_bit(.avx512bw) | feature_bit(.avx512vl) | feature_bit(.avx512vnni),
		true, true)
	assert no_512f.has(.avx2)
	assert !no_512f.has(.avx512f)
	assert !no_512f.has(.avx512dq)
	assert !no_512f.has(.avx512bw)
	assert !no_512f.has(.avx512vl)
	assert !no_512f.has(.avx512vnni)

	full_512 := synthetic_features(.amd64, all_ext, true, true)
	assert full_512.has(.f16c)
	assert full_512.has(.avx512f)
	assert full_512.has(.avx512dq)
	assert full_512.has(.avx512bw)
	assert full_512.has(.avx512vl)
	assert full_512.has(.avx512vnni)

	// Lock-free cached snapshot parity with features() on host.
	f := features()
	fb := host_feature_bits()
	assert fb == f.bits()
	assert host_has(.f16c) == f.has(.f16c)
	assert host_has(.avx512dq) == f.has(.avx512dq)
	assert host_has(.avx512bw) == f.has(.avx512bw)
	assert host_has(.avx512vl) == f.has(.avx512vl)
	assert host_has(.avx512vnni) == f.has(.avx512vnni)
	if f.has(.f16c) {
		assert f.os_avx_state()
	}
	if f.has(.avx512dq) || f.has(.avx512bw) || f.has(.avx512vl) || f.has(.avx512vnni) {
		assert f.os_avx512_state() && f.has(.avx512f) && f.has(.avx2)
	}
}
