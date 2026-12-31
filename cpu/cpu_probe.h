#ifndef RADOXV_KERNELS_CPU_PROBE_H
#define RADOXV_KERNELS_CPU_PROBE_H

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include <limits.h>

#ifdef _MSC_VER
#include <intrin.h>
#endif

#if defined(__linux__)
#include <dirent.h>
#endif

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef KERNELS_HWCAP_ASIMD
#define KERNELS_HWCAP_ASIMD (1ULL << 1)
#endif
#endif

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#define KERNELS_NATIVE_X86_64 1
#else
#define KERNELS_NATIVE_X86_64 0
#endif

#if KERNELS_NATIVE_X86_64 && !defined(__TINYC__) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__))
#define KERNELS_HAVE_X86_64_SIMD 1
#else
#define KERNELS_HAVE_X86_64_SIMD 0
#endif

/* Portable ABI struct populated by kernels_cpu_probe_host (fixed-width integers only). */
typedef struct {
	uint32_t arch_id;         /* 0=unknown, 1=amd64, 2=arm64, 3=x86, 4=riscv64, 5=other */
	uint32_t os_avx_state;    /* 1 iff OS XCR0 enables XMM+YMM */
	uint32_t os_avx512_state; /* 1 iff OS XCR0 enables opmask+ZMM */
	uint64_t feature_bits;    /* verified hardware+OS Feature bitmask */
	uint32_t line_size_bytes; /* 0 if unprobed */
	uint32_t line_size_probed;
	uint32_t physical_cores;  /* 0 if unknown */
	uint32_t physical_known;
	uint64_t l1d_bytes;       /* 0 if unknown */
	uint64_t l2_bytes;        /* 0 if unknown */
	uint64_t l3_bytes;        /* 0 if unknown */
	uint32_t is_uniform;      /* 1 iff uniform and uniform_known == 1 */
	uint32_t uniform_known;   /* 1 iff uniformity was explicitly determined */
} kernels_cpu_probe_result_t;

#if KERNELS_NATIVE_X86_64 || defined(__i386__) || defined(_M_IX86)
static inline void kernels_cpuidex(uint32_t leaf, uint32_t subleaf, uint32_t *eax, uint32_t *ebx, uint32_t *ecx, uint32_t *edx) {
#ifdef _MSC_VER
	int regs[4] = {0, 0, 0, 0};
	__cpuidex(regs, (int)leaf, (int)subleaf);
	*eax = (uint32_t)regs[0];
	*ebx = (uint32_t)regs[1];
	*ecx = (uint32_t)regs[2];
	*edx = (uint32_t)regs[3];
#else
	uint32_t a = 0, b = 0, c = 0, d = 0;
	__asm__ __volatile__(
		"cpuid"
		: "=a"(a), "=b"(b), "=c"(c), "=d"(d)
		: "a"(leaf), "c"(subleaf)
	);
	*eax = a;
	*ebx = b;
	*ecx = c;
	*edx = d;
#endif
}

static inline uint64_t kernels_xgetbv0(void) {
#ifdef _MSC_VER
	return (uint64_t)_xgetbv(0);
#else
	uint32_t lo = 0, hi = 0;
	__asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0u));
	return ((uint64_t)hi << 32) | (uint64_t)lo;
#endif
}
#endif

#if defined(__linux__)
static inline int kernels_read_sysfs_line(const char *path, char *buf, size_t buf_cap) {
	if (!path || !buf || buf_cap == 0u || buf_cap > (size_t)INT_MAX) {
		return 0;
	}
	FILE *f = fopen(path, "r");
	if (!f) {
		return 0;
	}
	if (!fgets(buf, (int)buf_cap, f)) {
		fclose(f);
		return 0;
	}
	fclose(f);
	size_t n = strlen(buf);
	while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
		buf[--n] = '\0';
	}
	return n > 0;
}

static inline int kernels_parse_u64_dec(const char *s, uint64_t *out) {
	if (!s || !out || s[0] < '0' || s[0] > '9') {
		return 0;
	}
	int saved_errno = errno;
	errno = 0;
	char *end = NULL;
	unsigned long long v = strtoull(s, &end, 10);
	int parse_errno = errno;
	errno = saved_errno;
	if (parse_errno == ERANGE || end == s || *end != '\0') {
		return 0;
	}
	*out = (uint64_t)v;
	return 1;
}

static inline int kernels_parse_cache_size(const char *s, uint64_t *out) {
	if (!s || !out || s[0] < '0' || s[0] > '9') {
		return 0;
	}
	int saved_errno = errno;
	errno = 0;
	char *end = NULL;
	unsigned long long v = strtoull(s, &end, 10);
	int parse_errno = errno;
	errno = saved_errno;
	if (parse_errno == ERANGE || end == s) {
		return 0;
	}
	uint64_t mult = 1ull;
	if (*end == 'K' || *end == 'k') {
		if (end[1] != '\0') {
			return 0;
		}
		mult = 1024ull;
	} else if (*end == 'M' || *end == 'm') {
		if (end[1] != '\0') {
			return 0;
		}
		mult = 1024ull * 1024ull;
	} else if (*end == 'G' || *end == 'g') {
		if (end[1] != '\0') {
			return 0;
		}
		mult = 1024ull * 1024ull * 1024ull;
	} else if (*end != '\0') {
		return 0;
	}
	uint64_t u = (uint64_t)v;
	if (u > UINT64_MAX / mult) {
		return 0;
	}
	*out = u * mult;
	return 1;
}

static inline void kernels_probe_linux_sysfs(kernels_cpu_probe_result_t *out) {
	char path[384];
	char buf[64];

	/* Probe cache hierarchy from cpu0. */
	for (uint32_t idx = 0; idx < 16u; idx++) {
		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%u/level", idx);
		if (!kernels_read_sysfs_line(path, buf, sizeof(buf))) {
			break;
		}
		uint64_t level = 0;
		if (!kernels_parse_u64_dec(buf, &level)) {
			continue;
		}
		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%u/type", idx);
		char ctype[64] = {0};
		if (!kernels_read_sysfs_line(path, ctype, sizeof(ctype))) {
			continue;
		}
		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%u/coherency_line_size", idx);
		if (kernels_read_sysfs_line(path, buf, sizeof(buf))) {
			uint64_t ls = 0;
			if (kernels_parse_u64_dec(buf, &ls) && ls >= 16ull && ls <= 4096ull && (ls & (ls - 1ull)) == 0ull) {
				if (!out->line_size_probed || (level == 1ull && ctype[0] == 'D')) {
					out->line_size_bytes = (uint32_t)ls;
					out->line_size_probed = 1u;
				}
			}
		}
		snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%u/size", idx);
		if (kernels_read_sysfs_line(path, buf, sizeof(buf))) {
			uint64_t sz = 0;
			if (kernels_parse_cache_size(buf, &sz) && sz > 0ull) {
				if (level == 1ull && ctype[0] == 'D' && out->l1d_bytes == 0ull) {
					out->l1d_bytes = sz;
				} else if (level == 2ull && (ctype[0] == 'U' || ctype[0] == 'D') && out->l2_bytes == 0ull) {
					out->l2_bytes = sz;
				} else if (level == 3ull && (ctype[0] == 'U' || ctype[0] == 'D') && out->l3_bytes == 0ull) {
					out->l3_bytes = sz;
				}
			}
		}
	}

	/* Probe physical core topology and uniformity across enumerated CPUs (handles sparse/offline IDs). */
	DIR *dir = opendir("/sys/devices/system/cpu");
	if (!dir) {
		return;
	}
	struct {
		uint64_t pkg;
		uint64_t core;
	} seen[1024];
	uint32_t seen_count = 0u;
	int topology_truncated = 0;
	uint32_t total_cpu_dirs = 0u;
	uint32_t online_cpus = 0u;
	uint64_t first_cap = 0ull;
	uint32_t cap_seen_vals = 0u;
	int cap_any_diff = 0;
	uint64_t first_freq = 0ull;
	uint32_t freq_seen_vals = 0u;
	int freq_any_diff = 0;

	struct dirent *ent = NULL;
	while ((ent = readdir(dir)) != NULL) {
		const char *name = ent->d_name;
		if (strncmp(name, "cpu", 3) != 0 || name[3] < '0' || name[3] > '9') {
			continue;
		}
		size_t k = 4u;
		while (name[k] >= '0' && name[k] <= '9') {
			k++;
		}
		if (name[k] != '\0' || k > 32u) {
			continue;
		}
		total_cpu_dirs++;

		snprintf(path, sizeof(path), "/sys/devices/system/cpu/%s/topology/core_id", name);
		if (kernels_read_sysfs_line(path, buf, sizeof(buf))) {
			uint64_t core_id = 0ull;
			uint64_t pkg_id = 0ull;
			int core_ok = kernels_parse_u64_dec(buf, &core_id);
			snprintf(path, sizeof(path), "/sys/devices/system/cpu/%s/topology/physical_package_id", name);
			int pkg_ok = kernels_read_sysfs_line(path, buf, sizeof(buf)) && kernels_parse_u64_dec(buf, &pkg_id);
			if (core_ok && pkg_ok) {
				online_cpus++;
				int dup = 0;
				for (uint32_t j = 0; j < seen_count; j++) {
					if (seen[j].pkg == pkg_id && seen[j].core == core_id) {
						dup = 1;
						break;
					}
				}
				if (!dup) {
					if (seen_count < 1024u) {
						seen[seen_count].pkg = pkg_id;
						seen[seen_count].core = core_id;
						seen_count++;
					} else {
						topology_truncated = 1;
					}
				}
			}
		}

		snprintf(path, sizeof(path), "/sys/devices/system/cpu/%s/cpu_capacity", name);
		if (kernels_read_sysfs_line(path, buf, sizeof(buf))) {
			uint64_t cap = 0ull;
			if (kernels_parse_u64_dec(buf, &cap)) {
				if (cap_seen_vals == 0u) {
					first_cap = cap;
				} else if (cap != first_cap) {
					cap_any_diff = 1;
				}
				cap_seen_vals++;
			}
		}

		snprintf(path, sizeof(path), "/sys/devices/system/cpu/%s/cpufreq/cpuinfo_max_freq", name);
		if (kernels_read_sysfs_line(path, buf, sizeof(buf))) {
			uint64_t freq = 0ull;
			if (kernels_parse_u64_dec(buf, &freq)) {
				if (freq_seen_vals == 0u) {
					first_freq = freq;
				} else if (freq != first_freq) {
					freq_any_diff = 1;
				}
				freq_seen_vals++;
			}
		}
	}
	closedir(dir);

	if (online_cpus > 0u && seen_count > 0u && !topology_truncated) {
		out->physical_cores = seen_count;
		out->physical_known = 1u;
	}
	if (cap_any_diff || freq_any_diff) {
		out->uniform_known = 1u;
		out->is_uniform = 0u;
	} else if (cap_seen_vals > 0u && cap_seen_vals == total_cpu_dirs) {
		out->uniform_known = 1u;
		out->is_uniform = 1u;
	} else if (freq_seen_vals > 0u && freq_seen_vals == total_cpu_dirs) {
		out->uniform_known = 1u;
		out->is_uniform = 1u;
	} else {
		out->uniform_known = 0u;
		out->is_uniform = 0u;
	}
}
#endif

static inline void kernels_cpu_probe_isa(kernels_cpu_probe_result_t *out) {
	if (!out) {
		return;
	}
	memset(out, 0, sizeof(*out));

#if KERNELS_NATIVE_X86_64
	out->arch_id = 1u;
#elif defined(__aarch64__) || defined(_M_ARM64)
	out->arch_id = 2u;
#elif defined(__i386__) || defined(_M_IX86)
	out->arch_id = 3u;
#elif defined(__riscv) && (__riscv_xlen == 64)
	out->arch_id = 4u;
#else
	out->arch_id = 5u;
#endif

#if KERNELS_NATIVE_X86_64
	{
		uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
		kernels_cpuidex(0u, 0u, &eax, &ebx, &ecx, &edx);
		uint32_t max_leaf = eax;
		uint64_t bits = 0ull;

		if (max_leaf >= 1u) {
			kernels_cpuidex(1u, 0u, &eax, &ebx, &ecx, &edx);
			if ((ecx & (1u << 20)) != 0u) bits |= (1ull << 0); /* sse42 */
			if ((ecx & (1u << 23)) != 0u) bits |= (1ull << 1); /* popcnt */
			if ((ecx & (1u << 1)) != 0u)  bits |= (1ull << 8); /* pclmul */
			if ((ecx & (1u << 25)) != 0u) bits |= (1ull << 9); /* aes */

			uint32_t xsave_osxsave = ((ecx & ((1u << 26) | (1u << 27))) == ((1u << 26) | (1u << 27))) ? 1u : 0u;
			uint32_t hw_avx  = (ecx & (1u << 28)) != 0u;
			uint32_t hw_fma  = (ecx & (1u << 12)) != 0u;
			uint32_t hw_f16c = (ecx & (1u << 29)) != 0u;

			if (xsave_osxsave) {
				uint64_t xcr0 = kernels_xgetbv0();
				if ((xcr0 & 0x6ull) == 0x6ull) {
					out->os_avx_state = 1u;
					if ((xcr0 & 0xe6ull) == 0xe6ull) {
						out->os_avx512_state = 1u;
					}
				}
			}

			if (out->os_avx_state && hw_avx) {
				bits |= (1ull << 2); /* avx */
				if (hw_fma)  bits |= (1ull << 4);  /* fma */
				if (hw_f16c) bits |= (1ull << 13); /* f16c */
			}
		}

		if (max_leaf >= 7u) {
			kernels_cpuidex(7u, 0u, &eax, &ebx, &ecx, &edx);
			if ((ebx & (1u << 3)) != 0u) bits |= (1ull << 5); /* bmi1 */
			if ((ebx & (1u << 8)) != 0u) bits |= (1ull << 6); /* bmi2 */
			if (out->os_avx_state && (bits & (1ull << 2)) != 0ull && (ebx & (1u << 5)) != 0u) {
				bits |= (1ull << 3); /* avx2 */
			}
			if (out->os_avx512_state && (bits & (1ull << 3)) != 0ull && (ebx & (1u << 16)) != 0u) {
				bits |= (1ull << 7); /* avx512f */
				if ((ebx & (1u << 17)) != 0u) bits |= (1ull << 14); /* avx512dq */
				if ((ebx & (1u << 30)) != 0u) bits |= (1ull << 15); /* avx512bw */
				if ((ebx & (1u << 31)) != 0u) bits |= (1ull << 16); /* avx512vl */
				if ((ecx & (1u << 11)) != 0u) bits |= (1ull << 17); /* avx512vnni */
			}
		}

		out->feature_bits = bits;
	}
#endif

#if defined(__linux__) && defined(__aarch64__)
	{
		unsigned long hwcap = getauxval(AT_HWCAP);
		uint64_t bits = 0ull;
		if (((uint64_t)hwcap & KERNELS_HWCAP_ASIMD) != 0ull) bits |= (1ull << 10); /* neon */
		/* HWCAP_AES = 1<<3, HWCAP_CRC32 = 1<<7, HWCAP_SVE = 1<<22 on Linux arm64 */
		if ((hwcap & (1ul << 3)) != 0ul)  bits |= (1ull << 9);  /* aes */
		if ((hwcap & (1ul << 7)) != 0ul)  bits |= (1ull << 11); /* crc32 */
		if ((hwcap & (1ul << 22)) != 0ul) bits |= (1ull << 12); /* sve */
		out->feature_bits = bits;
	}
#elif defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
	{
		int val = 0;
		size_t sz = sizeof(val);
		out->feature_bits |= (1ull << 10); /* neon */
		if (sysctlbyname("hw.optional.arm.FEAT_AES", &val, &sz, NULL, 0) == 0 && val > 0) {
			out->feature_bits |= (1ull << 9);
		}
		val = 0; sz = sizeof(val);
		if (sysctlbyname("hw.optional.armv8_crc32", &val, &sz, NULL, 0) == 0 && val > 0) {
			out->feature_bits |= (1ull << 11);
		}
	}
#elif defined(_WIN32) && (defined(_M_ARM64) || defined(__aarch64__))
	{
		out->arch_id = 2u;
		uint64_t bits = 0ull;
#ifdef PF_ARM_NEON_INSTRUCTIONS_AVAILABLE
		if (IsProcessorFeaturePresent(PF_ARM_NEON_INSTRUCTIONS_AVAILABLE)) {
			bits |= (1ull << 10); /* neon */
		}
#endif
#ifdef PF_ARM_V8_INSTRUCTIONS_AVAILABLE
		if (IsProcessorFeaturePresent(PF_ARM_V8_INSTRUCTIONS_AVAILABLE)) {
			bits |= (1ull << 10); /* ARMv8 baseline includes ASIMD/NEON */
		}
#endif
		out->feature_bits = bits;
	}
#endif
}

static inline void kernels_cpu_probe_topology_cache(kernels_cpu_probe_result_t *out) {
	if (!out) {
		return;
	}
	memset(out, 0, sizeof(*out));

#if KERNELS_NATIVE_X86_64 && !defined(_WIN32)
	{
		uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
		kernels_cpuidex(0u, 0u, &eax, &ebx, &ecx, &edx);
		if (eax >= 1u) {
			kernels_cpuidex(1u, 0u, &eax, &ebx, &ecx, &edx);
			if ((edx & (1u << 19)) != 0u) {
				uint32_t clflush = ((ebx >> 8) & 0xffu) * 8u;
				if (clflush >= 16u && (clflush & (clflush - 1u)) == 0u) {
					out->line_size_bytes = clflush;
					out->line_size_probed = 1u;
				}
			}
		}
	}
#endif

#if defined(__linux__)
	kernels_probe_linux_sysfs(out);
#elif defined(__APPLE__)
	{
		int val = 0;
		size_t sz = sizeof(val);
		if (sysctlbyname("hw.physicalcpu", &val, &sz, NULL, 0) == 0 && val > 0) {
			out->physical_cores = (uint32_t)val;
			out->physical_known = 1u;
		}
		uint64_t uval = 0;
		sz = sizeof(uval);
		if (sysctlbyname("hw.cachelinesize", &uval, &sz, NULL, 0) == 0 && uval >= 16ull && (uval & (uval - 1ull)) == 0ull) {
			out->line_size_bytes = (uint32_t)uval;
			out->line_size_probed = 1u;
		}
		uval = 0; sz = sizeof(uval);
		if (sysctlbyname("hw.l1dcachesize", &uval, &sz, NULL, 0) == 0) out->l1d_bytes = uval;
		uval = 0; sz = sizeof(uval);
		if (sysctlbyname("hw.l2cachesize", &uval, &sz, NULL, 0) == 0) out->l2_bytes = uval;
		uval = 0; sz = sizeof(uval);
		if (sysctlbyname("hw.l3cachesize", &uval, &sz, NULL, 0) == 0) out->l3_bytes = uval;
	}
#elif defined(_WIN32) && !defined(__TINYC__) && defined(_WIN32_WINNT) && (_WIN32_WINNT >= 0x0601)
	{
		DWORD len = 0;
		GetLogicalProcessorInformationEx(RelationAll, NULL, &len);
		if (len > 0 && len <= 65536) {
			uint8_t *buf = (uint8_t *)malloc(len);
			if (buf) {
				if (GetLogicalProcessorInformationEx(RelationAll, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
					uint32_t phys = 0;
					DWORD offset = 0;
					const DWORD hdr_size = (DWORD)(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size) + sizeof(DWORD));
					const DWORD cache_rec_size = (DWORD)(offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache) + sizeof(CACHE_RELATIONSHIP));
					while (offset <= len && (len - offset) >= hdr_size) {
						PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + offset);
						if (info->Size < hdr_size || info->Size > (len - offset)) {
							break;
						}
						if (info->Relationship == RelationProcessorCore) {
							phys++;
						} else if (info->Relationship == RelationCache && info->Size >= cache_rec_size) {
							CACHE_RELATIONSHIP *c = &info->Cache;
							if (c->LineSize >= 16 && (c->LineSize & (c->LineSize - 1)) == 0) {
								if (!out->line_size_probed || (c->Level == 1 && c->Type == CacheData)) {
									out->line_size_bytes = (uint32_t)c->LineSize;
									out->line_size_probed = 1u;
								}
							}
							if (c->Level == 1 && c->Type == CacheData && out->l1d_bytes == 0) {
								out->l1d_bytes = (uint64_t)c->CacheSize;
							} else if (c->Level == 2 && out->l2_bytes == 0) {
								out->l2_bytes = (uint64_t)c->CacheSize;
							} else if (c->Level == 3 && out->l3_bytes == 0) {
								out->l3_bytes = (uint64_t)c->CacheSize;
							}
						}
						offset += info->Size;
					}
					if (phys > 0) {
						out->physical_cores = phys;
						out->physical_known = 1u;
					}
				}
				free(buf);
			}
		}
	}
#endif
}

static inline uint32_t kernels_cpu_simd_compiled(void) {
	return (uint32_t)KERNELS_HAVE_X86_64_SIMD;
}

#if !defined(__TINYC__) && !defined(_MSC_VER) && (defined(__GNUC__) || defined(__clang__)) && defined(__GCC_ATOMIC_LLONG_LOCK_FREE) && (__GCC_ATOMIC_LLONG_LOCK_FREE == 2)
#define KERNELS_CPU_HAVE_LOCKFREE_ISA_CACHE 1
#else
#define KERNELS_CPU_HAVE_LOCKFREE_ISA_CACHE 0
#endif

#if KERNELS_CPU_HAVE_LOCKFREE_ISA_CACHE
static uint64_t kernels_cpu_isa_cache_word = 0ull;

static inline uint64_t kernels_cpu_isa_cache_load_or_init(kernels_cpu_probe_result_t *out_opt) {
	uint64_t w = __atomic_load_n(&kernels_cpu_isa_cache_word, __ATOMIC_RELAXED);
	if (w != 0ull) {
		if (out_opt) {
			memset(out_opt, 0, sizeof(*out_opt));
			out_opt->feature_bits = w & 0x00ffffffffffffffull;
			out_opt->arch_id = (uint32_t)((w >> 56) & 0xfull);
			out_opt->os_avx_state = (uint32_t)((w >> 60) & 1ull);
			out_opt->os_avx512_state = (uint32_t)((w >> 61) & 1ull);
		}
		return w;
	}
	kernels_cpu_probe_result_t tmp;
	kernels_cpu_probe_result_t *target = out_opt ? out_opt : &tmp;
	kernels_cpu_probe_isa(target);
	w = (target->feature_bits & 0x00ffffffffffffffull)
		| (((uint64_t)(target->arch_id & 0xfu)) << 56)
		| (target->os_avx_state ? (1ull << 60) : 0ull)
		| (target->os_avx512_state ? (1ull << 61) : 0ull)
		| (1ull << 63);
	__atomic_store_n(&kernels_cpu_isa_cache_word, w, __ATOMIC_RELAXED);
	return w;
}
#endif

static inline void kernels_cpu_probe_isa_cached(kernels_cpu_probe_result_t *out) {
	if (!out) {
		return;
	}
#if KERNELS_CPU_HAVE_LOCKFREE_ISA_CACHE
	(void)kernels_cpu_isa_cache_load_or_init(out);
#else
	kernels_cpu_probe_isa(out);
#endif
}

static inline uint64_t kernels_cpu_host_feature_bits(void) {
#if KERNELS_CPU_HAVE_LOCKFREE_ISA_CACHE
	uint64_t w = kernels_cpu_isa_cache_load_or_init(NULL);
	return w & 0x00ffffffffffffffull;
#else
	kernels_cpu_probe_result_t tmp;
	kernels_cpu_probe_isa(&tmp);
	return tmp.feature_bits & 0x00ffffffffffffffull;
#endif
}

static inline uint64_t kernels_cpu_host_dispatch_mask(void) {
#if KERNELS_HAVE_X86_64_SIMD
	return kernels_cpu_host_feature_bits();
#else
	return 0ull;
#endif
}

static inline void kernels_cpu_probe_host(kernels_cpu_probe_result_t *out) {
	if (!out) {
		return;
	}
	kernels_cpu_probe_result_t isa;
	kernels_cpu_probe_isa(&isa);
	kernels_cpu_probe_topology_cache(out);
	out->arch_id = isa.arch_id;
	out->os_avx_state = isa.os_avx_state;
	out->os_avx512_state = isa.os_avx512_state;
	out->feature_bits = isa.feature_bits;
}

#endif
