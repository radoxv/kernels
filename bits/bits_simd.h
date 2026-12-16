#ifndef RADOXV_KERNELS_BITS_SIMD_H
#define RADOXV_KERNELS_BITS_SIMD_H

#include <stdint.h>
#include <string.h>

#if !defined(__TINYC__) && !defined(_MSC_VER) && !defined(_M_ARM64EC) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define KERNELS_BITS_HAVE_X86_64_SIMD 1
#include <immintrin.h>
#else
#define KERNELS_BITS_HAVE_X86_64_SIMD 0
#endif

#if KERNELS_BITS_HAVE_X86_64_SIMD

static __attribute__((noinline, unused, target("sse4.2"))) uint32_t kernels_bits_simd_crc32c_sse42(
	uint32_t crc,
	const uint8_t *data,
	uint64_t n
) {
	if (n == 0ull || !data) {
		return crc;
	}
	uint64_t c64 = (uint64_t)crc;
	uint64_t i = 0ull;
	while (n - i >= 8ull) {
		uint64_t w = 0ull;
		memcpy(&w, data + i, 8u);
		c64 = _mm_crc32_u64(c64, w);
		i += 8ull;
	}
	uint32_t c32 = (uint32_t)c64;
	while (i < n) {
		c32 = _mm_crc32_u8(c32, data[i]);
		i++;
	}
	return c32;
}

static __attribute__((noinline, unused, target("popcnt"))) uint64_t kernels_bits_simd_popcount_u64_popcnt(
	const uint64_t *words,
	uint64_t n
) {
	if (n == 0ull || !words) {
		return 0ull;
	}
	uint64_t total = 0ull;
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		total += (uint64_t)_mm_popcnt_u64(words[i])
			+ (uint64_t)_mm_popcnt_u64(words[i + 1ull])
			+ (uint64_t)_mm_popcnt_u64(words[i + 2ull])
			+ (uint64_t)_mm_popcnt_u64(words[i + 3ull]);
		i += 4ull;
	}
	while (i < n) {
		total += (uint64_t)_mm_popcnt_u64(words[i]);
		i++;
	}
	return total;
}

static __attribute__((noinline, unused, target("popcnt"))) uint64_t kernels_bits_simd_popcount_bytes_popcnt(
	const uint8_t *data,
	uint64_t n
) {
	if (n == 0ull || !data) {
		return 0ull;
	}
	uint64_t total = 0ull;
	uint64_t i = 0ull;
	while (n - i >= 8ull) {
		uint64_t w = 0ull;
		memcpy(&w, data + i, 8u);
		total += (uint64_t)_mm_popcnt_u64(w);
		i += 8ull;
	}
	while (i < n) {
		total += (uint64_t)_mm_popcnt_u32((uint32_t)data[i]);
		i++;
	}
	return total;
}

static __attribute__((noinline, unused, target("avx2"))) uint64_t kernels_bits_simd_popcount_bytes_avx2(
	const uint8_t *data,
	uint64_t n
) {
	if (n == 0ull || !data) {
		return 0ull;
	}
	const __m256i lookup = _mm256_setr_epi8(
		0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
		0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
	);
	const __m256i low_mask = _mm256_set1_epi8(0x0f);
	const __m256i zero = _mm256_setzero_si256();
	__m256i acc64 = _mm256_setzero_si256();
	uint64_t i = 0ull;
	/* Each byte contributes <= 8, so <= 31 vectors per chunk keeps acc8 lanes <= 248 (< 256). */
	while (n - i >= 32ull) {
		__m256i acc8 = _mm256_setzero_si256();
		uint32_t k = 0u;
		while (k < 31u && n - i >= 32ull) {
			__m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(data + i));
			__m256i lo = _mm256_and_si256(v, low_mask);
			__m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
			__m256i pop = _mm256_add_epi8(
				_mm256_shuffle_epi8(lookup, lo),
				_mm256_shuffle_epi8(lookup, hi)
			);
			acc8 = _mm256_add_epi8(acc8, pop);
			i += 32ull;
			k++;
		}
		acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(acc8, zero));
	}
	uint64_t lanes[4];
	_mm256_storeu_si256((__m256i *)(void *)lanes, acc64);
	uint64_t total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
	static const uint8_t nibble_pop[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
	while (i < n) {
		uint8_t b = data[i];
		total += (uint64_t)nibble_pop[b & 0x0fu] + (uint64_t)nibble_pop[b >> 4u];
		i++;
	}
	_mm256_zeroupper();
	return total;
}

static __attribute__((noinline, unused, target("avx2"))) void kernels_bits_simd_and_avx2(
	uint64_t *out,
	const uint64_t *a,
	const uint64_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
		__m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
		_mm256_storeu_si256((__m256i *)(void *)(out + i), _mm256_and_si256(va, vb));
		i += 4ull;
	}
	while (i < n) {
		out[i] = a[i] & b[i];
		i++;
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, unused, target("avx2"))) void kernels_bits_simd_or_avx2(
	uint64_t *out,
	const uint64_t *a,
	const uint64_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
		__m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
		_mm256_storeu_si256((__m256i *)(void *)(out + i), _mm256_or_si256(va, vb));
		i += 4ull;
	}
	while (i < n) {
		out[i] = a[i] | b[i];
		i++;
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, unused, target("avx2"))) void kernels_bits_simd_xor_avx2(
	uint64_t *out,
	const uint64_t *a,
	const uint64_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
		__m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
		_mm256_storeu_si256((__m256i *)(void *)(out + i), _mm256_xor_si256(va, vb));
		i += 4ull;
	}
	while (i < n) {
		out[i] = a[i] ^ b[i];
		i++;
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, unused, target("avx2"))) void kernels_bits_simd_not_avx2(
	uint64_t *out,
	const uint64_t *a,
	uint64_t n
) {
	if (n == 0ull || !out || !a) {
		return;
	}
	const __m256i ones = _mm256_set1_epi32(-1);
	uint64_t i = 0ull;
	while (n - i >= 4ull) {
		__m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
		_mm256_storeu_si256((__m256i *)(void *)(out + i), _mm256_xor_si256(va, ones));
		i += 4ull;
	}
	while (i < n) {
		out[i] = ~a[i];
		i++;
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, unused)) void kernels_bits_simd_and_sse2(
	uint64_t *out,
	const uint64_t *a,
	const uint64_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 2ull) {
		__m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
		__m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
		_mm_storeu_si128((__m128i *)(void *)(out + i), _mm_and_si128(va, vb));
		i += 2ull;
	}
	while (i < n) {
		out[i] = a[i] & b[i];
		i++;
	}
}

static __attribute__((noinline, unused)) void kernels_bits_simd_or_sse2(
	uint64_t *out,
	const uint64_t *a,
	const uint64_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 2ull) {
		__m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
		__m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
		_mm_storeu_si128((__m128i *)(void *)(out + i), _mm_or_si128(va, vb));
		i += 2ull;
	}
	while (i < n) {
		out[i] = a[i] | b[i];
		i++;
	}
}

static __attribute__((noinline, unused)) void kernels_bits_simd_xor_sse2(
	uint64_t *out,
	const uint64_t *a,
	const uint64_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 2ull) {
		__m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
		__m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
		_mm_storeu_si128((__m128i *)(void *)(out + i), _mm_xor_si128(va, vb));
		i += 2ull;
	}
	while (i < n) {
		out[i] = a[i] ^ b[i];
		i++;
	}
}

static __attribute__((noinline, unused)) void kernels_bits_simd_not_sse2(
	uint64_t *out,
	const uint64_t *a,
	uint64_t n
) {
	if (n == 0ull || !out || !a) {
		return;
	}
	const __m128i ones = _mm_set1_epi32(-1);
	uint64_t i = 0ull;
	while (n - i >= 2ull) {
		__m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
		_mm_storeu_si128((__m128i *)(void *)(out + i), _mm_xor_si128(va, ones));
		i += 2ull;
	}
	while (i < n) {
		out[i] = ~a[i];
		i++;
	}
}

#else

static inline uint32_t kernels_bits_simd_crc32c_sse42(uint32_t crc, const uint8_t *data, uint64_t n) {
	(void)data;
	(void)n;
	return crc;
}

static inline uint64_t kernels_bits_simd_popcount_u64_popcnt(const uint64_t *words, uint64_t n) {
	(void)words;
	(void)n;
	return 0ull;
}

static inline uint64_t kernels_bits_simd_popcount_bytes_popcnt(const uint8_t *data, uint64_t n) {
	(void)data;
	(void)n;
	return 0ull;
}

static inline uint64_t kernels_bits_simd_popcount_bytes_avx2(const uint8_t *data, uint64_t n) {
	(void)data;
	(void)n;
	return 0ull;
}

static inline void kernels_bits_simd_and_avx2(uint64_t *out, const uint64_t *a, const uint64_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bits_simd_or_avx2(uint64_t *out, const uint64_t *a, const uint64_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bits_simd_xor_avx2(uint64_t *out, const uint64_t *a, const uint64_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bits_simd_not_avx2(uint64_t *out, const uint64_t *a, uint64_t n) {
	(void)out;
	(void)a;
	(void)n;
}

static inline void kernels_bits_simd_and_sse2(uint64_t *out, const uint64_t *a, const uint64_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bits_simd_or_sse2(uint64_t *out, const uint64_t *a, const uint64_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bits_simd_xor_sse2(uint64_t *out, const uint64_t *a, const uint64_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bits_simd_not_sse2(uint64_t *out, const uint64_t *a, uint64_t n) {
	(void)out;
	(void)a;
	(void)n;
}

#endif

#endif
