#ifndef RADOXV_KERNELS_F64_SIMD_H
#define RADOXV_KERNELS_F64_SIMD_H

#include <stdint.h>

#if !defined(__TINYC__) && !defined(_MSC_VER) && !defined(_M_ARM64EC) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define KERNELS_CORE_HAVE_X86_64_SIMD 1
#include <immintrin.h>
#if defined(__clang__)
#define KERNELS_CORE_NO_FMA_ATTR
#else
#define KERNELS_CORE_NO_FMA_ATTR , optimize("fp-contract=off")
#endif
#else
#define KERNELS_CORE_HAVE_X86_64_SIMD 0
#endif

#if KERNELS_CORE_HAVE_X86_64_SIMD

static __attribute__((noinline, unused, target("avx2") KERNELS_CORE_NO_FMA_ATTR))
uint32_t kernels_core_simd_all_finite_avx2(const double *a, uint64_t n) {
	if (n == 0ull) {
		return 1u;
	}
	if (!a) {
		return 0u;
	}
	const __m256i exp_mask = _mm256_set1_epi64x((long long)0x7ff0000000000000ULL);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d v = _mm256_loadu_pd(a + i);
		__m256i vi = _mm256_castpd_si256(v);
		__m256i bad = _mm256_cmpeq_epi64(_mm256_and_si256(vi, exp_mask), exp_mask);
		if (_mm256_movemask_epi8(bad) != 0) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 4ull;
	}
	for (; i < n; i++) {
		uint64_t bits = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(a[i])));
		if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
			_mm256_zeroupper();
			return 0u;
		}
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline, unused, target("avx2") KERNELS_CORE_NO_FMA_ATTR))
double kernels_core_simd_sum_approx_avx2(const double *a, uint64_t n) {
	if (n == 0ull || !a) {
		return 0.0;
	}
	__m256d acc = _mm256_setzero_pd();
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		acc = _mm256_add_pd(acc, _mm256_loadu_pd(a + i));
		i += 4ull;
	}
	double lanes[4];
	_mm256_storeu_pd(lanes, acc);
	double tail = 0.0;
	for (; i < n; i++) {
		tail += a[i];
	}
	double res = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail;
	_mm256_zeroupper();
	return res;
}

static __attribute__((noinline, unused, target("fma")))
double kernels_core_simd_dot_strict_fma(const double *a, const double *b, uint64_t n) {
	if (n == 0ull || !a || !b) {
		return 0.0;
	}
	__m128d acc = _mm_setzero_pd();
	for (uint64_t i = 0ull; i < n; i++) {
		acc = _mm_fmadd_sd(_mm_load_sd(a + i), _mm_load_sd(b + i), acc);
	}
	return _mm_cvtsd_f64(acc);
}

static __attribute__((noinline, unused, target("avx2,fma")))
double kernels_core_simd_dot_approx_avx2_fma(const double *a, const double *b, uint64_t n) {
	if (n == 0ull || !a || !b) {
		return 0.0;
	}
	__m256d acc = _mm256_setzero_pd();
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		acc = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), acc);
		i += 4ull;
	}
	double lanes[4];
	_mm256_storeu_pd(lanes, acc);
	__m128d tail = _mm_setzero_pd();
	for (; i < n; i++) {
		tail = _mm_fmadd_sd(_mm_load_sd(a + i), _mm_load_sd(b + i), tail);
	}
	double res = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + _mm_cvtsd_f64(tail);
	_mm256_zeroupper();
	return res;
}

static __attribute__((noinline, unused, target("avx2") KERNELS_CORE_NO_FMA_ATTR))
uint32_t kernels_core_simd_add_preflight_avx2(const double *a, const double *b, uint64_t n) {
	if (n == 0ull) {
		return 1u;
	}
	if (!a || !b) {
		return 0u;
	}
	const __m256i exp_mask = _mm256_set1_epi64x((long long)0x7ff0000000000000ULL);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d va = _mm256_loadu_pd(a + i);
		__m256d vb = _mm256_loadu_pd(b + i);
		__m256d vs = _mm256_add_pd(va, vb);
		__m256i bad_a = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(va), exp_mask), exp_mask);
		__m256i bad_b = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vb), exp_mask), exp_mask);
		__m256i bad_s = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vs), exp_mask), exp_mask);
		__m256i bad = _mm256_or_si256(_mm256_or_si256(bad_a, bad_b), bad_s);
		if (_mm256_movemask_epi8(bad) != 0) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 4ull;
	}
	for (; i < n; i++) {
		double ai = a[i];
		double bi = b[i];
		double si = ai + bi;
		uint64_t ba = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ai)));
		uint64_t bb = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(bi)));
		uint64_t bs = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(si)));
		if (((ba & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((bb & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((bs & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)) {
			_mm256_zeroupper();
			return 0u;
		}
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline, unused, target("avx2") KERNELS_CORE_NO_FMA_ATTR))
void kernels_core_simd_add_avx2(double *out, const double *a, const double *b, uint64_t n) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d va = _mm256_loadu_pd(a + i);
		__m256d vb = _mm256_loadu_pd(b + i);
		_mm256_storeu_pd(out + i, _mm256_add_pd(va, vb));
		i += 4ull;
	}
	for (; i < n; i++) {
		out[i] = a[i] + b[i];
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, unused, target("avx2") KERNELS_CORE_NO_FMA_ATTR))
uint32_t kernels_core_simd_scale_preflight_avx2(const double *a, double factor, uint64_t n) {
	uint64_t bf = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(factor)));
	if ((bf & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
		return 0u;
	}
	if (n == 0ull) {
		return 1u;
	}
	if (!a) {
		return 0u;
	}
	const __m256i exp_mask = _mm256_set1_epi64x((long long)0x7ff0000000000000ULL);
	const __m256d vf = _mm256_set1_pd(factor);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d va = _mm256_loadu_pd(a + i);
		__m256d vp = _mm256_mul_pd(va, vf);
		__m256i bad_a = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(va), exp_mask), exp_mask);
		__m256i bad_p = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vp), exp_mask), exp_mask);
		__m256i bad = _mm256_or_si256(bad_a, bad_p);
		if (_mm256_movemask_epi8(bad) != 0) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 4ull;
	}
	for (; i < n; i++) {
		double ai = a[i];
		double pi = ai * factor;
		uint64_t ba = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ai)));
		uint64_t bp = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(pi)));
		if (((ba & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((bp & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)) {
			_mm256_zeroupper();
			return 0u;
		}
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline, unused, target("avx2") KERNELS_CORE_NO_FMA_ATTR))
void kernels_core_simd_scale_avx2(double *out, const double *a, double factor, uint64_t n) {
	if (n == 0ull || !out || !a) {
		return;
	}
	const __m256d vf = _mm256_set1_pd(factor);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d va = _mm256_loadu_pd(a + i);
		_mm256_storeu_pd(out + i, _mm256_mul_pd(va, vf));
		i += 4ull;
	}
	for (; i < n; i++) {
		out[i] = a[i] * factor;
	}
	_mm256_zeroupper();
}

#else

static inline uint32_t kernels_core_simd_all_finite_avx2(const double *a, uint64_t n) {
	(void)a;
	(void)n;
	return 0u;
}

static inline double kernels_core_simd_sum_approx_avx2(const double *a, uint64_t n) {
	(void)a;
	(void)n;
	return 0.0;
}

static inline double kernels_core_simd_dot_strict_fma(const double *a, const double *b, uint64_t n) {
	(void)a;
	(void)b;
	(void)n;
	return 0.0;
}

static inline double kernels_core_simd_dot_approx_avx2_fma(const double *a, const double *b, uint64_t n) {
	(void)a;
	(void)b;
	(void)n;
	return 0.0;
}

static inline uint32_t kernels_core_simd_add_preflight_avx2(const double *a, const double *b, uint64_t n) {
	(void)a;
	(void)b;
	(void)n;
	return 0u;
}

static inline void kernels_core_simd_add_avx2(double *out, const double *a, const double *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline uint32_t kernels_core_simd_scale_preflight_avx2(const double *a, double factor, uint64_t n) {
	(void)a;
	(void)factor;
	(void)n;
	return 0u;
}

static inline void kernels_core_simd_scale_avx2(double *out, const double *a, double factor, uint64_t n) {
	(void)out;
	(void)a;
	(void)factor;
	(void)n;
}

#endif

#endif
