#ifndef RADOXV_KERNELS_ARITH_SIMD_H
#define RADOXV_KERNELS_ARITH_SIMD_H

#include <stdint.h>

#if !defined(__TINYC__) && !defined(_MSC_VER) && !defined(_M_ARM64EC) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define KERNELS_ARITH_HAVE_X86_64_SIMD 1
#include <immintrin.h>
#if defined(__clang__)
#define KERNELS_ARITH_NO_FMA_ATTR
#else
#define KERNELS_ARITH_NO_FMA_ATTR , optimize("fp-contract=off")
#endif
#else
#define KERNELS_ARITH_HAVE_X86_64_SIMD 0
#endif

#if KERNELS_ARITH_HAVE_X86_64_SIMD

static __attribute__((noinline, unused, target("avx2,fma")))
uint32_t kernels_arith_simd_axpy_strict_preflight_avx2_fma(const double *y, double a, const double *x, uint64_t n) {
	uint64_t ba = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(a)));
	if ((ba & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
		return 0u;
	}
	if (n == 0ull) {
		return 1u;
	}
	if (!y || !x) {
		return 0u;
	}
	const __m256i exp_mask = _mm256_set1_epi64x((long long)0x7ff0000000000000ULL);
	const __m256d va = _mm256_set1_pd(a);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d vx = _mm256_loadu_pd(x + i);
		__m256d vy = _mm256_loadu_pd(y + i);
		__m256d vr = _mm256_fmadd_pd(va, vx, vy);
		__m256i bad_x = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vx), exp_mask), exp_mask);
		__m256i bad_y = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vy), exp_mask), exp_mask);
		__m256i bad_r = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vr), exp_mask), exp_mask);
		__m256i bad = _mm256_or_si256(_mm256_or_si256(bad_x, bad_y), bad_r);
		if (_mm256_movemask_epi8(bad) != 0) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 4ull;
	}
	for (; i < n; i++) {
		double xi = x[i];
		double yi = y[i];
		double ri = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(xi), _mm_set_sd(yi)));
		uint64_t bx = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(xi)));
		uint64_t by = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(yi)));
		uint64_t br = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ri)));
		if (((bx & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((by & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((br & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)) {
			_mm256_zeroupper();
			return 0u;
		}
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline, unused, target("avx2,fma")))
void kernels_arith_simd_axpy_strict_avx2_fma(double *y, double a, const double *x, uint64_t n) {
	if (n == 0ull || !y || !x) {
		return;
	}
	const __m256d va = _mm256_set1_pd(a);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d vx = _mm256_loadu_pd(x + i);
		__m256d vy = _mm256_loadu_pd(y + i);
		_mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, vx, vy));
		i += 4ull;
	}
	for (; i < n; i++) {
		__m128d vr = _mm_fmadd_sd(_mm_set_sd(a), _mm_load_sd(x + i), _mm_load_sd(y + i));
		_mm_store_sd(y + i, vr);
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, unused, target("avx2") KERNELS_ARITH_NO_FMA_ATTR))
uint32_t kernels_arith_simd_axpy_approx_preflight_avx2(const double *y, double a, const double *x, uint64_t n) {
	uint64_t ba = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(a)));
	if ((ba & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
		return 0u;
	}
	if (n == 0ull) {
		return 1u;
	}
	if (!y || !x) {
		return 0u;
	}
	const __m256i exp_mask = _mm256_set1_epi64x((long long)0x7ff0000000000000ULL);
	const __m256d va = _mm256_set1_pd(a);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d vx = _mm256_loadu_pd(x + i);
		__m256d vy = _mm256_loadu_pd(y + i);
		__m256d vp = _mm256_mul_pd(va, vx);
		__asm__("" : "+x"(vp));
		__m256d vr = _mm256_add_pd(vp, vy);
		__m256i bad_x = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vx), exp_mask), exp_mask);
		__m256i bad_y = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vy), exp_mask), exp_mask);
		__m256i bad_r = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vr), exp_mask), exp_mask);
		__m256i bad = _mm256_or_si256(_mm256_or_si256(bad_x, bad_y), bad_r);
		if (_mm256_movemask_epi8(bad) != 0) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 4ull;
	}
	for (; i < n; i++) {
		double xi = x[i];
		double yi = y[i];
		double prod = a * xi;
		__asm__("" : "+x"(prod));
		double ri = prod + yi;
		uint64_t bx = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(xi)));
		uint64_t by = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(yi)));
		uint64_t br = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ri)));
		if (((bx & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((by & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((br & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)) {
			_mm256_zeroupper();
			return 0u;
		}
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline, unused, target("avx2") KERNELS_ARITH_NO_FMA_ATTR))
void kernels_arith_simd_axpy_approx_avx2(double *y, double a, const double *x, uint64_t n) {
	if (n == 0ull || !y || !x) {
		return;
	}
	const __m256d va = _mm256_set1_pd(a);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d vx = _mm256_loadu_pd(x + i);
		__m256d vy = _mm256_loadu_pd(y + i);
		__m256d vp = _mm256_mul_pd(va, vx);
		__asm__("" : "+x"(vp));
		_mm256_storeu_pd(y + i, _mm256_add_pd(vp, vy));
		i += 4ull;
	}
	for (; i < n; i++) {
		double prod = a * x[i];
		__asm__("" : "+x"(prod));
		y[i] = prod + y[i];
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, unused, target("avx2,fma")))
uint32_t kernels_arith_simd_fma_slice_strict_preflight_avx2_fma(const double *a, const double *b, const double *c, uint64_t n) {
	if (n == 0ull) {
		return 1u;
	}
	if (!a || !b || !c) {
		return 0u;
	}
	const __m256i exp_mask = _mm256_set1_epi64x((long long)0x7ff0000000000000ULL);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d va = _mm256_loadu_pd(a + i);
		__m256d vb = _mm256_loadu_pd(b + i);
		__m256d vc = _mm256_loadu_pd(c + i);
		__m256d vr = _mm256_fmadd_pd(va, vb, vc);
		__m256i bad_a = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(va), exp_mask), exp_mask);
		__m256i bad_b = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vb), exp_mask), exp_mask);
		__m256i bad_c = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vc), exp_mask), exp_mask);
		__m256i bad_r = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vr), exp_mask), exp_mask);
		__m256i bad = _mm256_or_si256(_mm256_or_si256(bad_a, bad_b), _mm256_or_si256(bad_c, bad_r));
		if (_mm256_movemask_epi8(bad) != 0) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 4ull;
	}
	for (; i < n; i++) {
		double ai = a[i];
		double bi = b[i];
		double ci = c[i];
		double ri = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(ai), _mm_set_sd(bi), _mm_set_sd(ci)));
		uint64_t ba = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ai)));
		uint64_t bb = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(bi)));
		uint64_t bc = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ci)));
		uint64_t br = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ri)));
		if (((ba & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((bb & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((bc & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((br & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)) {
			_mm256_zeroupper();
			return 0u;
		}
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline, unused, target("avx2,fma")))
void kernels_arith_simd_fma_slice_strict_avx2_fma(double *out, const double *a, const double *b, const double *c, uint64_t n) {
	if (n == 0ull || !out || !a || !b || !c) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d va = _mm256_loadu_pd(a + i);
		__m256d vb = _mm256_loadu_pd(b + i);
		__m256d vc = _mm256_loadu_pd(c + i);
		_mm256_storeu_pd(out + i, _mm256_fmadd_pd(va, vb, vc));
		i += 4ull;
	}
	for (; i < n; i++) {
		double ai = a[i];
		double bi = b[i];
		double ci = c[i];
		_mm_store_sd(out + i, _mm_fmadd_sd(_mm_set_sd(ai), _mm_set_sd(bi), _mm_set_sd(ci)));
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, unused, target("avx2") KERNELS_ARITH_NO_FMA_ATTR))
uint32_t kernels_arith_simd_fma_slice_approx_preflight_avx2(const double *a, const double *b, const double *c, uint64_t n) {
	if (n == 0ull) {
		return 1u;
	}
	if (!a || !b || !c) {
		return 0u;
	}
	const __m256i exp_mask = _mm256_set1_epi64x((long long)0x7ff0000000000000ULL);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d va = _mm256_loadu_pd(a + i);
		__m256d vb = _mm256_loadu_pd(b + i);
		__m256d vc = _mm256_loadu_pd(c + i);
		__m256d vp = _mm256_mul_pd(va, vb);
		__asm__("" : "+x"(vp));
		__m256d vr = _mm256_add_pd(vp, vc);
		__m256i bad_a = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(va), exp_mask), exp_mask);
		__m256i bad_b = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vb), exp_mask), exp_mask);
		__m256i bad_c = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vc), exp_mask), exp_mask);
		__m256i bad_r = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_castpd_si256(vr), exp_mask), exp_mask);
		__m256i bad = _mm256_or_si256(_mm256_or_si256(bad_a, bad_b), _mm256_or_si256(bad_c, bad_r));
		if (_mm256_movemask_epi8(bad) != 0) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 4ull;
	}
	for (; i < n; i++) {
		double ai = a[i];
		double bi = b[i];
		double ci = c[i];
		double prod = ai * bi;
		__asm__("" : "+x"(prod));
		double ri = prod + ci;
		uint64_t ba = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ai)));
		uint64_t bb = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(bi)));
		uint64_t bc = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ci)));
		uint64_t br = (uint64_t)_mm_cvtsi128_si64(_mm_castpd_si128(_mm_set_sd(ri)));
		if (((ba & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((bb & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((bc & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) ||
			((br & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)) {
			_mm256_zeroupper();
			return 0u;
		}
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline, unused, target("avx2") KERNELS_ARITH_NO_FMA_ATTR))
void kernels_arith_simd_fma_slice_approx_avx2(double *out, const double *a, const double *b, const double *c, uint64_t n) {
	if (n == 0ull || !out || !a || !b || !c) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256d va = _mm256_loadu_pd(a + i);
		__m256d vb = _mm256_loadu_pd(b + i);
		__m256d vc = _mm256_loadu_pd(c + i);
		__m256d vp = _mm256_mul_pd(va, vb);
		__asm__("" : "+x"(vp));
		_mm256_storeu_pd(out + i, _mm256_add_pd(vp, vc));
		i += 4ull;
	}
	for (; i < n; i++) {
		double ai = a[i];
		double bi = b[i];
		double ci = c[i];
		double prod = ai * bi;
		__asm__("" : "+x"(prod));
		out[i] = prod + ci;
	}
	_mm256_zeroupper();
}

#else

static inline uint32_t kernels_arith_simd_axpy_strict_preflight_avx2_fma(const double *y, double a, const double *x, uint64_t n) {
	(void)y;
	(void)a;
	(void)x;
	(void)n;
	return 0u;
}

static inline void kernels_arith_simd_axpy_strict_avx2_fma(double *y, double a, const double *x, uint64_t n) {
	(void)y;
	(void)a;
	(void)x;
	(void)n;
}

static inline uint32_t kernels_arith_simd_axpy_approx_preflight_avx2(const double *y, double a, const double *x, uint64_t n) {
	(void)y;
	(void)a;
	(void)x;
	(void)n;
	return 0u;
}

static inline void kernels_arith_simd_axpy_approx_avx2(double *y, double a, const double *x, uint64_t n) {
	(void)y;
	(void)a;
	(void)x;
	(void)n;
}

static inline uint32_t kernels_arith_simd_fma_slice_strict_preflight_avx2_fma(const double *a, const double *b, const double *c, uint64_t n) {
	(void)a;
	(void)b;
	(void)c;
	(void)n;
	return 0u;
}

static inline void kernels_arith_simd_fma_slice_strict_avx2_fma(double *out, const double *a, const double *b, const double *c, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)c;
	(void)n;
}

static inline uint32_t kernels_arith_simd_fma_slice_approx_preflight_avx2(const double *a, const double *b, const double *c, uint64_t n) {
	(void)a;
	(void)b;
	(void)c;
	(void)n;
	return 0u;
}

static inline void kernels_arith_simd_fma_slice_approx_avx2(double *out, const double *a, const double *b, const double *c, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)c;
	(void)n;
}

#endif

#endif
