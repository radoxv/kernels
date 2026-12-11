# Module `kernels.cpu` (P1 — Layer 0)

- **Import:** `import kernels.cpu`
- **Files:** `cpu/cpu.v`, `cpu/cpu_probe.h` (`module cpu`)
- **Runtime imports:** `base.errors`, `runtime` (vlib)
- **Canonical owner of:** `Arch`, `Feature`, `Features`, `Topology`, `CacheInfo`, `DispatchPolicy`, `KernelCandidate`, `DispatchChoice`, `features()`, `simd_compiled()`, `host_dispatch_mask()`, `topology()`, `cache_info()`, `choose_kernel()`.

Detects host CPU architecture, hardware ISA capabilities verified against OS
register-save state (CPUID + OSXSAVE/XCR0 on native x86-64 excluding ARM64EC,
HWCAP/sysctl on ARM64), logical vs physical core topology, probed cache-line
geometry, and deterministic feature dispatch with mandatory scalar fallback.
Uses **zero translation-unit-wide ISA compiler flags** (`ffi-isa-header-hazard`).
On GCC/Clang builds, `features()` and `host_dispatch_mask()` read an idempotent
single-word lock-free relaxed-atomic ISA cache (populated once from
`kernels_cpu_probe_isa`, assuming a homogeneous ISA across cores the process may
run on; verified race-free under `make tsan`, 0 syscalls / 0 heap allocations).
On TCC and MSVC builds, `features()` remains uncached and `host_dispatch_mask()`
returns `0` immediately without executing `cpuid`. `topology()` and
`cache_info()` call the separate OS topology/cache probe
(`kernels_cpu_probe_topology_cache`, which may use bounded OS file descriptors
or temporary Win32 buffers freed before return).

## Error Codes (`20100..20199`)

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `20101` | `.invalid_input` | `.unset` `DispatchPolicy` |
| `err_empty_candidates` | `20102` | `.invalid_input` | Empty candidate list passed to `choose_kernel` |
| `err_no_scalar_fallback` | `20103` | `.invalid_input` | Candidate list contains no scalar fallback (`required_mask == 0`) |
| `err_invalid_candidate` | `20104` | `.invalid_input` | Candidate has empty `name` or unknown feature bits |
| `err_duplicate_candidate` | `20105` | `.conflict` | Duplicate candidate `id` in `choose_kernel` |

## Public Types

### `Arch`
- `pub enum Arch { unknown, amd64, arm64, x86, riscv64, other }`

### `Feature` & Feature Bitmask Constants
- `pub enum Feature { sse42, popcnt, avx, avx2, fma, bmi1, bmi2, avx512f, pclmul, aes, neon, crc32, sve }`
- Bitmask helpers: `pub fn feature_bit(f Feature) u64` — deterministic 1-bit mask for `f`.
- `pub const known_feature_mask` — OR of all valid `Feature` bits.

### `Features` (opaque value struct, 0 heap allocs)
Private fields prevent callers from constructing forged unverified ISA/OS
combinations via struct literals:
- Accessors: `arch() Arch`, `bits() u64`, `os_avx_state() bool`, `os_avx512_state() bool`, `is_little_endian() bool`, `pointer_bits() int`, `is_host_verified() bool`.
- Predicates:
  - `pub fn (f Features) has(feat Feature) bool`
  - `pub fn (f Features) supports_mask(mask u64) bool` — checks `(mask & ~known_feature_mask) == 0 && (f.bits() & mask) == mask`.
- Constructor / probes:
  - `pub fn features() Features` — probes host hardware + OS state via `cpu_probe.h` (`CPUID` + `OSXSAVE` + `XGETBV(0)` on native x86-64; `getauxval(AT_HWCAP)` on Linux arm64; `sysctlbyname` on macOS) and marks `is_host_verified() == true`. Never reports `avx`/`avx2`/`fma` unless `os_avx_state() == true`; never reports `avx512f` unless `os_avx512_state() == true && has(.avx2)`. On GCC/Clang builds the verified probe word is cached atomically in a single `uint64_t` for a single relaxed-atomic load on hot paths.
  - `pub fn simd_compiled() bool` — reports whether x86-64 hardware SIMD kernels were compiled into this binary (`true` on native x86-64 GCC/Clang builds; `false` under TCC, MSVC, or non-x86-64 targets).
  - `pub fn host_dispatch_mask() u64` — returns `0` immediately when `!simd_compiled()`, otherwise returns the verified host ISA feature bitmask (with OSXSAVE and `avx` prerequisites already verified) from the lock-free atomic cache for per-operation kernel dispatch.
  - `pub fn synthetic_features(arch Arch, raw_bits u64, os_avx_state bool, os_avx512_state bool) Features` — constructs a sanitized `Features` value for deterministic cross-architecture testing (strips AVX/FMA bits when `!os_avx_state`, strips AVX-512 bits when `!os_avx512_state || !avx2`, masks unknown bits) and marks `is_host_verified() == false`.

### `Topology` (value struct, 0 heap allocs)
```v
pub struct Topology {
pub:
	logical_cores  int  // always >= 1
	physical_cores int  // 0 when physical_known == false; otherwise 1 <= physical_cores <= logical_cores
	physical_known bool // true iff OS/sysfs/Win32 reported physical core count
	is_uniform     bool // false when hybrid/heterogeneous or unknown uniformity
	uniform_known  bool // true iff uniformity was explicitly determined
}
```
- `pub fn topology() Topology` — probes logical cores (`runtime.nr_cpus()` clamped `>= 1`), physical cores (Linux `/sys/devices/system/cpu/cpu*/topology/core_id` + `physical_package_id`, macOS `hw.physicalcpu`, Windows `GetLogicalProcessorInformationEx`), and uniformity (Linux heterogeneous frequency/capacity check or unknown). Never silently equates `physical_cores` with `logical_cores` when unknown.

### `CacheInfo` (value struct, 0 heap allocs)
```v
pub struct CacheInfo {
pub:
	line_size_bytes  u32  // 0 when line_size_probed == false; power of two >= 16 when probed
	l1d_bytes        u64  // 0 if unknown
	l2_bytes         u64  // 0 if unknown
	l3_bytes         u64  // 0 if unknown
	line_size_probed bool // true iff OS/sysfs/CPUID/Win32 reported actual line size
}
```
- `pub fn cache_info() CacheInfo` — probes cache geometry via Linux sysfs (`coherency_line_size` / `size`), macOS `hw.cachelinesize`, Windows `GetLogicalProcessorInformationEx` (guarded for non-TCC Win7+ targets), or x86-64 CPUID leaf `0x01` CLFLUSH line size fallback. Never hard-codes 64 bytes when unprobed.
- `pub fn (c CacheInfo) line_size() ?u32` — returns `c.line_size_bytes` when `c.line_size_probed`, or `none` when unavailable.
- `pub fn (c CacheInfo) l1d() ?u64`, `l2() ?u64`, `l3() ?u64` — return probed cache level size in bytes, or `none` when unavailable (`0`).

### Feature Dispatch (`DispatchPolicy`, `KernelCandidate`, `DispatchChoice`, `choose_kernel`)
- `pub enum DispatchPolicy { unset, best_available, force_scalar }` — zero value `.unset` fails closed with `err_invalid_policy`.
- `pub struct KernelCandidate { pub: id int, name string, required_mask u64, priority int }` — caller retains ownership of `name`.
- `pub struct DispatchChoice { pub: id int, index int, required_mask u64, priority int, used_fallback bool }` — value-only selection result (0 borrowed strings, 0 heap allocs).
- `pub fn choose_kernel(f Features, candidates []KernelCandidate, policy DispatchPolicy) !DispatchChoice`
  - Validates: `policy != .unset`, `candidates.len > 0`, every candidate has `name != ''`, valid `(required_mask & ~known_feature_mask) == 0`, unique `id`, and at least one candidate has `required_mask == 0` (mandatory scalar fallback!).
  - Under `.force_scalar`: selects the highest-`priority` candidate among those with `required_mask == 0` (ties broken deterministically by smallest `id`), with `used_fallback: true`.
  - Under `.best_available`: selects the highest-`priority` candidate whose `f.supports_mask(c.required_mask)` is true (ties broken deterministically by smallest `id`), guaranteeing selection of a scalar fallback when no accelerated candidate matches.
  - Time O(n²) for duplicate-`id` validation; 0 heap allocations.
