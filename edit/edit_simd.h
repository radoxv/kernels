#ifndef RADOXV_KERNELS_EDIT_SIMD_H
#define RADOXV_KERNELS_EDIT_SIMD_H

#include <stdint.h>

#if !defined(__TINYC__) && !defined(_MSC_VER) && !defined(_M_ARM64EC) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define KERNELS_EDIT_HAVE_X86_64_SIMD 1
#include <immintrin.h>
#else
#define KERNELS_EDIT_HAVE_X86_64_SIMD 0
#endif

#if KERNELS_EDIT_HAVE_X86_64_SIMD

static __attribute__((noinline, unused, target("avx2"))) void kernels_edit_simd_myers_step4_shared_avx2(
	const uint64_t *peq,
	uint64_t high_bit,
	const uint8_t *t0,
	const uint8_t *t1,
	const uint8_t *t2,
	const uint8_t *t3,
	uint64_t steps,
	uint64_t *pv_io,
	uint64_t *mv_io,
	int64_t *score_io
) {
	if (steps == 0ull || !peq || !t0 || !t1 || !t2 || !t3 || !pv_io || !mv_io || !score_io) {
		return;
	}
	const __m256i all_ones = _mm256_set1_epi64x(-1ll);
	const __m256i one_v = _mm256_set1_epi64x(1ll);
	const __m256i hb_v = _mm256_set1_epi64x((int64_t)high_bit);

	__m256i pv = _mm256_loadu_si256((const __m256i *)(const void *)pv_io);
	__m256i mv = _mm256_loadu_si256((const __m256i *)(const void *)mv_io);
	__m256i score = _mm256_loadu_si256((const __m256i *)(const void *)score_io);

	for (uint64_t i = 0ull; i < steps; i++) {
		__m256i eq = _mm256_set_epi64x(
			(int64_t)peq[t3[i]],
			(int64_t)peq[t2[i]],
			(int64_t)peq[t1[i]],
			(int64_t)peq[t0[i]]
		);
		__m256i xv = _mm256_or_si256(eq, mv);
		__m256i eq_pv = _mm256_and_si256(eq, pv);
		__m256i xh = _mm256_or_si256(_mm256_xor_si256(_mm256_add_epi64(eq_pv, pv), pv), eq);
		__m256i ph = _mm256_or_si256(mv, _mm256_andnot_si256(_mm256_or_si256(xh, pv), all_ones));
		__m256i mh = _mm256_and_si256(pv, xh);

		__m256i ph_hit = _mm256_cmpeq_epi64(_mm256_and_si256(ph, hb_v), hb_v);
		__m256i mh_hit = _mm256_cmpeq_epi64(_mm256_and_si256(mh, hb_v), hb_v);
		score = _mm256_add_epi64(_mm256_sub_epi64(score, ph_hit), mh_hit);

		ph = _mm256_or_si256(_mm256_slli_epi64(ph, 1), one_v);
		mh = _mm256_slli_epi64(mh, 1);
		pv = _mm256_or_si256(mh, _mm256_andnot_si256(_mm256_or_si256(xv, ph), all_ones));
		mv = _mm256_and_si256(ph, xv);
	}

	_mm256_storeu_si256((__m256i *)(void *)pv_io, pv);
	_mm256_storeu_si256((__m256i *)(void *)mv_io, mv);
	_mm256_storeu_si256((__m256i *)(void *)score_io, score);
	_mm256_zeroupper();
}

static __attribute__((noinline, unused)) void kernels_edit_simd_myers_step2_shared_sse2(
	const uint64_t *peq,
	uint64_t high_bit,
	uint32_t shift_hi,
	const uint8_t *t0,
	const uint8_t *t1,
	uint64_t steps,
	uint64_t *pv_io,
	uint64_t *mv_io,
	int64_t *score_io
) {
	if (steps == 0ull || !peq || !t0 || !t1 || !pv_io || !mv_io || !score_io) {
		return;
	}
	const __m128i all_ones = _mm_set1_epi64x(-1ll);
	const __m128i one_v = _mm_set1_epi64x(1ll);
	const __m128i hb_v = _mm_set1_epi64x((int64_t)high_bit);
	const __m128i sh_v = _mm_cvtsi32_si128((int)shift_hi);

	__m128i pv = _mm_loadu_si128((const __m128i *)(const void *)pv_io);
	__m128i mv = _mm_loadu_si128((const __m128i *)(const void *)mv_io);
	__m128i score = _mm_loadu_si128((const __m128i *)(const void *)score_io);

	for (uint64_t i = 0ull; i < steps; i++) {
		__m128i eq = _mm_set_epi64x((int64_t)peq[t1[i]], (int64_t)peq[t0[i]]);
		__m128i xv = _mm_or_si128(eq, mv);
		__m128i eq_pv = _mm_and_si128(eq, pv);
		__m128i xh = _mm_or_si128(_mm_xor_si128(_mm_add_epi64(eq_pv, pv), pv), eq);
		__m128i ph = _mm_or_si128(mv, _mm_andnot_si128(_mm_or_si128(xh, pv), all_ones));
		__m128i mh = _mm_and_si128(pv, xh);

		__m128i inc = _mm_srl_epi64(_mm_and_si128(ph, hb_v), sh_v);
		__m128i dec = _mm_srl_epi64(_mm_and_si128(mh, hb_v), sh_v);
		score = _mm_sub_epi64(_mm_add_epi64(score, inc), dec);

		ph = _mm_or_si128(_mm_slli_epi64(ph, 1), one_v);
		mh = _mm_slli_epi64(mh, 1);
		pv = _mm_or_si128(mh, _mm_andnot_si128(_mm_or_si128(xv, ph), all_ones));
		mv = _mm_and_si128(ph, xv);
	}

	_mm_storeu_si128((__m128i *)(void *)pv_io, pv);
	_mm_storeu_si128((__m128i *)(void *)mv_io, mv);
	_mm_storeu_si128((__m128i *)(void *)score_io, score);
}

static __attribute__((noinline, unused, target("avx2"))) void kernels_edit_simd_myers_step4_indep_avx2(
	const uint64_t *peq0,
	const uint64_t *peq1,
	const uint64_t *peq2,
	const uint64_t *peq3,
	const uint64_t *high_bits,
	const uint8_t *t0,
	const uint8_t *t1,
	const uint8_t *t2,
	const uint8_t *t3,
	uint64_t steps,
	uint64_t *pv_io,
	uint64_t *mv_io,
	int64_t *score_io
) {
	if (steps == 0ull || !peq0 || !peq1 || !peq2 || !peq3 || !high_bits || !t0 || !t1 || !t2 || !t3 || !pv_io || !mv_io || !score_io) {
		return;
	}
	const __m256i all_ones = _mm256_set1_epi64x(-1ll);
	const __m256i one_v = _mm256_set1_epi64x(1ll);
	const __m256i hb_v = _mm256_loadu_si256((const __m256i *)(const void *)high_bits);

	__m256i pv = _mm256_loadu_si256((const __m256i *)(const void *)pv_io);
	__m256i mv = _mm256_loadu_si256((const __m256i *)(const void *)mv_io);
	__m256i score = _mm256_loadu_si256((const __m256i *)(const void *)score_io);

	for (uint64_t i = 0ull; i < steps; i++) {
		__m256i eq = _mm256_set_epi64x(
			(int64_t)peq3[t3[i]],
			(int64_t)peq2[t2[i]],
			(int64_t)peq1[t1[i]],
			(int64_t)peq0[t0[i]]
		);
		__m256i xv = _mm256_or_si256(eq, mv);
		__m256i eq_pv = _mm256_and_si256(eq, pv);
		__m256i xh = _mm256_or_si256(_mm256_xor_si256(_mm256_add_epi64(eq_pv, pv), pv), eq);
		__m256i ph = _mm256_or_si256(mv, _mm256_andnot_si256(_mm256_or_si256(xh, pv), all_ones));
		__m256i mh = _mm256_and_si256(pv, xh);

		__m256i ph_hit = _mm256_cmpeq_epi64(_mm256_and_si256(ph, hb_v), hb_v);
		__m256i mh_hit = _mm256_cmpeq_epi64(_mm256_and_si256(mh, hb_v), hb_v);
		score = _mm256_add_epi64(_mm256_sub_epi64(score, ph_hit), mh_hit);

		ph = _mm256_or_si256(_mm256_slli_epi64(ph, 1), one_v);
		mh = _mm256_slli_epi64(mh, 1);
		pv = _mm256_or_si256(mh, _mm256_andnot_si256(_mm256_or_si256(xv, ph), all_ones));
		mv = _mm256_and_si256(ph, xv);
	}

	_mm256_storeu_si256((__m256i *)(void *)pv_io, pv);
	_mm256_storeu_si256((__m256i *)(void *)mv_io, mv);
	_mm256_storeu_si256((__m256i *)(void *)score_io, score);
	_mm256_zeroupper();
}

static __attribute__((noinline, unused)) void kernels_edit_simd_myers_step2_indep_sse2(
	const uint64_t *peq0,
	const uint64_t *peq1,
	const uint64_t *high_bits,
	const uint8_t *t0,
	const uint8_t *t1,
	uint64_t steps,
	uint64_t *pv_io,
	uint64_t *mv_io,
	int64_t *score_io
) {
	if (steps == 0ull || !peq0 || !peq1 || !high_bits || !t0 || !t1 || !pv_io || !mv_io || !score_io) {
		return;
	}
	const __m128i all_ones = _mm_set1_epi64x(-1ll);
	const __m128i one_v = _mm_set1_epi64x(1ll);
	const __m128i zero_v = _mm_setzero_si128();
	const __m128i hb_v = _mm_loadu_si128((const __m128i *)(const void *)high_bits);

	__m128i pv = _mm_loadu_si128((const __m128i *)(const void *)pv_io);
	__m128i mv = _mm_loadu_si128((const __m128i *)(const void *)mv_io);
	__m128i score = _mm_loadu_si128((const __m128i *)(const void *)score_io);

	for (uint64_t i = 0ull; i < steps; i++) {
		__m128i eq = _mm_set_epi64x((int64_t)peq1[t1[i]], (int64_t)peq0[t0[i]]);
		__m128i xv = _mm_or_si128(eq, mv);
		__m128i eq_pv = _mm_and_si128(eq, pv);
		__m128i xh = _mm_or_si128(_mm_xor_si128(_mm_add_epi64(eq_pv, pv), pv), eq);
		__m128i ph = _mm_or_si128(mv, _mm_andnot_si128(_mm_or_si128(xh, pv), all_ones));
		__m128i mh = _mm_and_si128(pv, xh);

		/* Pure SSE2 64-bit non-zero test without SSE4.1 PCMPEQQ. */
		__m128i pz32 = _mm_cmpeq_epi32(_mm_and_si128(ph, hb_v), zero_v);
		__m128i pz64 = _mm_and_si128(pz32, _mm_shuffle_epi32(pz32, 0xB1));
		__m128i inc = _mm_andnot_si128(pz64, one_v);

		__m128i mz32 = _mm_cmpeq_epi32(_mm_and_si128(mh, hb_v), zero_v);
		__m128i mz64 = _mm_and_si128(mz32, _mm_shuffle_epi32(mz32, 0xB1));
		__m128i dec = _mm_andnot_si128(mz64, one_v);

		score = _mm_sub_epi64(_mm_add_epi64(score, inc), dec);

		ph = _mm_or_si128(_mm_slli_epi64(ph, 1), one_v);
		mh = _mm_slli_epi64(mh, 1);
		pv = _mm_or_si128(mh, _mm_andnot_si128(_mm_or_si128(xv, ph), all_ones));
		mv = _mm_and_si128(ph, xv);
	}

	_mm_storeu_si128((__m128i *)(void *)pv_io, pv);
	_mm_storeu_si128((__m128i *)(void *)mv_io, mv);
	_mm_storeu_si128((__m128i *)(void *)score_io, score);
}

#else

static inline void kernels_edit_simd_myers_step4_shared_avx2(
	const uint64_t *peq,
	uint64_t high_bit,
	const uint8_t *t0,
	const uint8_t *t1,
	const uint8_t *t2,
	const uint8_t *t3,
	uint64_t steps,
	uint64_t *pv_io,
	uint64_t *mv_io,
	int64_t *score_io
) {
	(void)peq;
	(void)high_bit;
	(void)t0;
	(void)t1;
	(void)t2;
	(void)t3;
	(void)steps;
	(void)pv_io;
	(void)mv_io;
	(void)score_io;
}

static inline void kernels_edit_simd_myers_step2_shared_sse2(
	const uint64_t *peq,
	uint64_t high_bit,
	uint32_t shift_hi,
	const uint8_t *t0,
	const uint8_t *t1,
	uint64_t steps,
	uint64_t *pv_io,
	uint64_t *mv_io,
	int64_t *score_io
) {
	(void)peq;
	(void)high_bit;
	(void)shift_hi;
	(void)t0;
	(void)t1;
	(void)steps;
	(void)pv_io;
	(void)mv_io;
	(void)score_io;
}

static inline void kernels_edit_simd_myers_step4_indep_avx2(
	const uint64_t *peq0,
	const uint64_t *peq1,
	const uint64_t *peq2,
	const uint64_t *peq3,
	const uint64_t *high_bits,
	const uint8_t *t0,
	const uint8_t *t1,
	const uint8_t *t2,
	const uint8_t *t3,
	uint64_t steps,
	uint64_t *pv_io,
	uint64_t *mv_io,
	int64_t *score_io
) {
	(void)peq0;
	(void)peq1;
	(void)peq2;
	(void)peq3;
	(void)high_bits;
	(void)t0;
	(void)t1;
	(void)t2;
	(void)t3;
	(void)steps;
	(void)pv_io;
	(void)mv_io;
	(void)score_io;
}

static inline void kernels_edit_simd_myers_step2_indep_sse2(
	const uint64_t *peq0,
	const uint64_t *peq1,
	const uint64_t *high_bits,
	const uint8_t *t0,
	const uint8_t *t1,
	uint64_t steps,
	uint64_t *pv_io,
	uint64_t *mv_io,
	int64_t *score_io
) {
	(void)peq0;
	(void)peq1;
	(void)high_bits;
	(void)t0;
	(void)t1;
	(void)steps;
	(void)pv_io;
	(void)mv_io;
	(void)score_io;
}

#endif

#endif
