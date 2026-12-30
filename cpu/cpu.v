// Module cpu provides host CPU architecture, hardware+OS verified ISA feature detection,
// logical vs physical topology discovery, probed cache geometry, and deterministic
// feature dispatch with mandatory scalar fallback. Uses a single lock-free atomic ISA cache on GCC/Clang builds (stateless on TCC/MSVC).
module cpu

import base.errors
import runtime

#include "@DIR/cpu_probe.h"

@[typedef]
struct C.kernels_cpu_probe_result_t {
mut:
	arch_id          u32
	os_avx_state     u32
	os_avx512_state  u32
	feature_bits     u64
	line_size_bytes  u32
	line_size_probed u32
	physical_cores   u32
	physical_known   u32
	l1d_bytes        u64
	l2_bytes         u64
	l3_bytes         u64
	is_uniform       u32
	uniform_known    u32
}

fn C.kernels_cpu_probe_isa_cached(out &C.kernels_cpu_probe_result_t)
fn C.kernels_cpu_probe_topology_cache(out &C.kernels_cpu_probe_result_t)
fn C.kernels_cpu_simd_compiled() u32
fn C.kernels_cpu_host_feature_bits() u64
fn C.kernels_cpu_host_dispatch_mask() u64

// Local stable error codes for module kernels.cpu (20100..20199).
pub const err_invalid_policy = 20101
pub const err_empty_candidates = 20102
pub const err_no_scalar_fallback = 20103
pub const err_invalid_candidate = 20104
pub const err_duplicate_candidate = 20105

// Arch identifies the target CPU architecture family.
pub enum Arch {
	unknown
	amd64
	arm64
	x86
	riscv64
	other
}

// Feature enumerates individual verified hardware+OS ISA capabilities.
pub enum Feature {
	sse42
	popcnt
	avx
	avx2
	fma
	bmi1
	bmi2
	avx512f
	pclmul
	aes
	neon
	crc32
	sve
	f16c
	avx512dq
	avx512bw
	avx512vl
	avx512vnni
}

// known_feature_mask is the bitmask OR of all valid Feature bits.
pub const known_feature_mask = u64((u64(1) << 18) - 1)

// feature_bit returns the deterministic single-bit mask for f.
pub fn feature_bit(f Feature) u64 {
	return u64(1) << u64(int(f))
}

// Features holds verified hardware+OS CPU capabilities (0 heap allocations).
// Private fields prevent callers from forging unverified ISA/OS feature combinations.
pub struct Features {
	arch_val   Arch
	bits_val   u64
	os_avx     bool
	os_avx512  bool
	little_end bool
	ptr_bits   int
	host_ver   bool
}

// arch returns the CPU architecture family.
pub fn (f Features) arch() Arch {
	return f.arch_val
}

// bits returns the verified usable Feature bitmask.
pub fn (f Features) bits() u64 {
	return f.bits_val
}

// os_avx_state reports whether OS XCR0 enables XMM+YMM register saving.
pub fn (f Features) os_avx_state() bool {
	return f.os_avx
}

// os_avx512_state reports whether OS XCR0 enables opmask+ZMM register saving.
pub fn (f Features) os_avx512_state() bool {
	return f.os_avx512
}

// is_little_endian reports whether the target uses little-endian byte order.
pub fn (f Features) is_little_endian() bool {
	return f.little_end
}

// pointer_bits returns the pointer width in bits (32 or 64).
pub fn (f Features) pointer_bits() int {
	return f.ptr_bits
}

// is_host_verified reports whether f came from host probing (true) vs synthetic_features (false).
pub fn (f Features) is_host_verified() bool {
	return f.host_ver
}

// has reports whether feature feat is verified as usable on both hardware and OS.
pub fn (f Features) has(feat Feature) bool {
	return (f.bits_val & feature_bit(feat)) != 0
}

// supports_mask reports whether mask uses only known feature bits and every bit is present in f.
pub fn (f Features) supports_mask(mask u64) bool {
	return (mask & ~known_feature_mask) == 0 && (f.bits_val & mask) == mask
}

fn arch_from_id(id u32) Arch {
	return match id {
		1 { .amd64 }
		2 { .arm64 }
		3 { .x86 }
		4 { .riscv64 }
		5 { .other }
		else { .unknown }
	}
}

fn sanitize_feature_bits(raw_bits u64, os_avx_state bool, os_avx512_state bool) u64 {
	mut bits := raw_bits & known_feature_mask
	avx512_sub_mask := feature_bit(.avx512dq) | feature_bit(.avx512bw) | feature_bit(.avx512vl) | feature_bit(.avx512vnni)
	avx512_all_mask := feature_bit(.avx512f) | avx512_sub_mask
	if !os_avx_state {
		bits &= ~(feature_bit(.avx) | feature_bit(.avx2) | feature_bit(.fma) | feature_bit(.f16c) | avx512_all_mask)
	}
	if (bits & feature_bit(.avx)) == 0 {
		bits &= ~feature_bit(.f16c)
	}
	if !os_avx512_state || (bits & feature_bit(.avx2)) == 0 {
		bits &= ~avx512_all_mask
	}
	if (bits & feature_bit(.avx512f)) == 0 {
		bits &= ~avx512_sub_mask
	}
	return bits
}

// features probes the host CPU ISA and OS register-save state (CPUID/OSXSAVE/XCR0 or HWCAP/sysctl).
// Uses a lock-free atomic cache under GCC/Clang and probes statelessly under TCC/MSVC; 0 heap allocations.
pub fn features() Features {
	mut raw := C.kernels_cpu_probe_result_t{}
	C.kernels_cpu_probe_isa_cached(&raw)
	avx_ok := raw.os_avx_state != 0
	avx512_ok := avx_ok && raw.os_avx512_state != 0
	return Features{
		arch_val:   arch_from_id(raw.arch_id)
		bits_val:   sanitize_feature_bits(raw.feature_bits, avx_ok, avx512_ok)
		os_avx:     avx_ok
		os_avx512:  avx512_ok
		little_end: runtime.is_little_endian()
		ptr_bits:   if runtime.is_64bit() { 64 } else { 32 }
		host_ver:   true
	}
}

// simd_compiled reports whether native x86-64 SIMD kernels are compiled in
// (true on native x86-64 under GCC/Clang; false under TCC, MSVC, or non-x86-64).
pub fn simd_compiled() bool {
	return C.kernels_cpu_simd_compiled() != 0
}

// host_feature_bits returns the verified host hardware+OS Feature bitmask from the lock-free
// atomic ISA snapshot cache (0 heap allocations, no CPUID on hot paths under GCC/Clang).
pub fn host_feature_bits() u64 {
	return C.kernels_cpu_host_feature_bits() & known_feature_mask
}

// host_has reports whether feat is set in the lock-free cached host feature snapshot
// (0 heap allocations, no CPUID on hot paths under GCC/Clang).
pub fn host_has(feat Feature) bool {
	return (host_feature_bits() & feature_bit(feat)) != 0
}

// host_dispatch_mask returns the verified host ISA feature bitmask for kernel dispatch
// via a lock-free atomic cache (0 heap allocations). Always returns 0 when !simd_compiled().
pub fn host_dispatch_mask() u64 {
	return C.kernels_cpu_host_dispatch_mask() & known_feature_mask
}

// synthetic_features constructs a sanitized Features value for cross-architecture testing,
// enforcing OSXSAVE gating invariants (AVX/AVX2/FMA require os_avx_state; AVX-512 requires os_avx512_state and avx2).
// Always marks is_host_verified() == false.
pub fn synthetic_features(arch Arch, raw_bits u64, os_avx_state bool, os_avx512_state bool) Features {
	avx512_ok := os_avx_state && os_avx512_state
	return Features{
		arch_val:   arch
		bits_val:   sanitize_feature_bits(raw_bits, os_avx_state, avx512_ok)
		os_avx:     os_avx_state
		os_avx512:  avx512_ok
		little_end: runtime.is_little_endian()
		ptr_bits:   if runtime.is_64bit() { 64 } else { 32 }
		host_ver:   false
	}
}

// Topology reports host logical and physical core counts without conflating SMT threads with physical cores.
pub struct Topology {
pub:
	logical_cores  int
	physical_cores int
	physical_known bool
	is_uniform     bool
	uniform_known  bool
}

// topology probes logical/physical core counts and uniformity from OS/sysfs/Win32 APIs.
pub fn topology() Topology {
	mut raw := C.kernels_cpu_probe_result_t{}
	C.kernels_cpu_probe_topology_cache(&raw)
	logical := if runtime.nr_cpus() > 0 { runtime.nr_cpus() } else { 1 }
	phys_known := raw.physical_known != 0 && raw.physical_cores > 0
	mut phys := if phys_known { int(raw.physical_cores) } else { 0 }
	if phys_known && phys > logical {
		phys = logical
	}
	unif_known := raw.uniform_known != 0
	return Topology{
		logical_cores:  logical
		physical_cores: phys
		physical_known: phys_known
		is_uniform:     unif_known && raw.is_uniform != 0
		uniform_known:  unif_known
	}
}

// CacheInfo reports probed CPU cache-line and cache-level sizes without hard-coding defaults.
pub struct CacheInfo {
pub:
	line_size_bytes  u32
	l1d_bytes        u64
	l2_bytes         u64
	l3_bytes         u64
	line_size_probed bool
}

// line_size returns the probed cache line size in bytes, or none when unprobed.
pub fn (c CacheInfo) line_size() ?u32 {
	if !c.line_size_probed {
		return none
	}
	return c.line_size_bytes
}

// l1d returns the probed L1 data cache size in bytes, or none when unknown.
pub fn (c CacheInfo) l1d() ?u64 {
	if c.l1d_bytes == 0 {
		return none
	}
	return c.l1d_bytes
}

// l2 returns the probed L2 cache size in bytes, or none when unknown.
pub fn (c CacheInfo) l2() ?u64 {
	if c.l2_bytes == 0 {
		return none
	}
	return c.l2_bytes
}

// l3 returns the probed L3 cache size in bytes, or none when unknown.
pub fn (c CacheInfo) l3() ?u64 {
	if c.l3_bytes == 0 {
		return none
	}
	return c.l3_bytes
}

// cache_info probes CPU cache geometry from OS/sysfs/CPUID/Win32 APIs.
pub fn cache_info() CacheInfo {
	mut raw := C.kernels_cpu_probe_result_t{}
	C.kernels_cpu_probe_topology_cache(&raw)
	probed := raw.line_size_probed != 0 && raw.line_size_bytes >= 16
		&& (raw.line_size_bytes & (raw.line_size_bytes - 1)) == 0
	return CacheInfo{
		line_size_bytes:  if probed { raw.line_size_bytes } else { 0 }
		l1d_bytes:        raw.l1d_bytes
		l2_bytes:         raw.l2_bytes
		l3_bytes:         raw.l3_bytes
		line_size_probed: probed
	}
}

// DispatchPolicy controls kernel dispatch selection. Zero value .unset fails closed.
pub enum DispatchPolicy {
	unset
	best_available
	force_scalar
}

// KernelCandidate describes an implementation candidate for feature-gated dispatch.
// required_mask == 0 denotes a portable scalar fallback.
pub struct KernelCandidate {
pub:
	id            int
	name          string
	required_mask u64
	priority      int
}

// DispatchChoice is a value-only dispatch selection result (0 borrowed strings, 0 heap allocs).
pub struct DispatchChoice {
pub:
	id            int
	index         int
	required_mask u64
	priority      int
	used_fallback bool
}

// choose_kernel deterministically selects the highest-priority eligible candidate for f.
// Time O(n^2) for duplicate-id validation; 0 heap allocations.
// Fails closed on .unset policy, empty list, invalid/duplicate candidates, or missing scalar fallback.
pub fn choose_kernel(f Features, candidates []KernelCandidate, policy DispatchPolicy) !DispatchChoice {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset dispatch policy')
	}
	if candidates.len == 0 {
		return errors.new_literal(err_empty_candidates, .invalid_input, 'empty candidate list')
	}
	mut has_scalar := false
	for i := 0; i < candidates.len; i++ {
		c := candidates[i]
		if c.name.len == 0 || (c.required_mask & ~known_feature_mask) != 0 {
			return errors.new_literal(err_invalid_candidate, .invalid_input, 'invalid kernel candidate')
		}
		for j := i + 1; j < candidates.len; j++ {
			if candidates[j].id == c.id {
				return errors.new_literal(err_duplicate_candidate, .conflict, 'duplicate candidate id')
			}
		}
		if c.required_mask == 0 {
			has_scalar = true
		}
	}
	if !has_scalar {
		return errors.new_literal(err_no_scalar_fallback, .invalid_input, 'no scalar fallback candidate')
	}
	mut best_idx := -1
	for i := 0; i < candidates.len; i++ {
		c := candidates[i]
		eligible := if policy == .force_scalar {
			c.required_mask == 0
		} else {
			f.supports_mask(c.required_mask)
		}
		if !eligible {
			continue
		}
		if best_idx == -1 || c.priority > candidates[best_idx].priority
			|| (c.priority == candidates[best_idx].priority && c.id < candidates[best_idx].id) {
			best_idx = i
		}
	}
	chosen := candidates[best_idx]
	return DispatchChoice{
		id:            chosen.id
		index:         best_idx
		required_mask: chosen.required_mask
		priority:      chosen.priority
		used_fallback: chosen.required_mask == 0
	}
}
