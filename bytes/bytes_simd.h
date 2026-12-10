#ifndef RADOXV_KERNELS_BYTES_SIMD_H
#define RADOXV_KERNELS_BYTES_SIMD_H

#include <stdint.h>
#include <string.h>

#if !defined(__TINYC__) && !defined(_MSC_VER) && !defined(_M_ARM64EC) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define KERNELS_BYTES_HAVE_X86_64_SIMD 1
#include <immintrin.h>
#else
#define KERNELS_BYTES_HAVE_X86_64_SIMD 0
#endif

#if KERNELS_BYTES_HAVE_X86_64_SIMD

static __attribute__((noinline, target("avx2"))) int64_t kernels_bytes_simd_find_avx2(
	const uint8_t *buf,
	uint64_t n,
	uint8_t target
) {
	if (n == 0ull || !buf) {
		return -1;
	}
	const __m256i needle = _mm256_set1_epi8((char)target);
	uint64_t i = 0ull;
	while (n - i >= 32ull) {
		__m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
		uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, needle));
		if (m != 0u) {
			_mm256_zeroupper();
			return (int64_t)(i + (uint64_t)__builtin_ctz(m));
		}
		i += 32ull;
	}
	while (i < n) {
		if (buf[i] == target) {
			_mm256_zeroupper();
			return (int64_t)i;
		}
		i++;
	}
	_mm256_zeroupper();
	return -1;
}

static __attribute__((noinline)) int64_t kernels_bytes_simd_find_sse2(
	const uint8_t *buf,
	uint64_t n,
	uint8_t target
) {
	if (n == 0ull || !buf) {
		return -1;
	}
	const __m128i needle = _mm_set1_epi8((char)target);
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i v = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
		uint32_t m = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(v, needle));
		if (m != 0u) {
			return (int64_t)(i + (uint64_t)__builtin_ctz(m));
		}
		i += 16ull;
	}
	while (i < n) {
		if (buf[i] == target) {
			return (int64_t)i;
		}
		i++;
	}
	return -1;
}

static __attribute__((noinline, target("avx2"))) uint64_t kernels_bytes_simd_count_avx2(
	const uint8_t *buf,
	uint64_t n,
	uint8_t target
) {
	if (n == 0ull || !buf) {
		return 0ull;
	}
	const __m256i needle = _mm256_set1_epi8((char)target);
	const __m256i zero = _mm256_setzero_si256();
	__m256i acc64 = _mm256_setzero_si256();
	uint64_t i = 0ull;
	/* At most 255 iterations per chunk so uint8_t lane counters never wrap. */
	while (n - i >= 32ull) {
		__m256i acc8 = _mm256_setzero_si256();
		uint32_t k = 0u;
		while (k < 255u && n - i >= 32ull) {
			__m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
			__m256i eq = _mm256_cmpeq_epi8(v, needle);
			acc8 = _mm256_sub_epi8(acc8, eq);
			i += 32ull;
			k++;
		}
		acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(acc8, zero));
	}
	uint64_t lanes[4];
	_mm256_storeu_si256((__m256i *)(void *)lanes, acc64);
	uint64_t total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
	while (i < n) {
		if (buf[i] == target) {
			total++;
		}
		i++;
	}
	_mm256_zeroupper();
	return total;
}

static __attribute__((noinline)) uint64_t kernels_bytes_simd_count_sse2(
	const uint8_t *buf,
	uint64_t n,
	uint8_t target
) {
	if (n == 0ull || !buf) {
		return 0ull;
	}
	const __m128i needle = _mm_set1_epi8((char)target);
	const __m128i zero = _mm_setzero_si128();
	__m128i acc64 = _mm_setzero_si128();
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i acc8 = _mm_setzero_si128();
		uint32_t k = 0u;
		while (k < 255u && n - i >= 16ull) {
			__m128i v = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
			__m128i eq = _mm_cmpeq_epi8(v, needle);
			acc8 = _mm_sub_epi8(acc8, eq);
			i += 16ull;
			k++;
		}
		acc64 = _mm_add_epi64(acc64, _mm_sad_epu8(acc8, zero));
	}
	uint64_t lanes[2];
	_mm_storeu_si128((__m128i *)(void *)lanes, acc64);
	uint64_t total = lanes[0] + lanes[1];
	while (i < n) {
		if (buf[i] == target) {
			total++;
		}
		i++;
	}
	return total;
}

static __attribute__((noinline, target("avx2"))) uint32_t kernels_bytes_simd_is_ascii_avx2(
	const uint8_t *buf,
	uint64_t n
) {
	if (n == 0ull || !buf) {
		return 1u;
	}
	uint64_t i = 0ull;
	while (n - i >= 32ull) {
		__m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
		if (_mm256_movemask_epi8(v) != 0) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 32ull;
	}
	while (i < n) {
		if (buf[i] > 0x7fu) {
			_mm256_zeroupper();
			return 0u;
		}
		i++;
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline)) uint32_t kernels_bytes_simd_is_ascii_sse2(
	const uint8_t *buf,
	uint64_t n
) {
	if (n == 0ull || !buf) {
		return 1u;
	}
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i v = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
		if (_mm_movemask_epi8(v) != 0) {
			return 0u;
		}
		i += 16ull;
	}
	while (i < n) {
		if (buf[i] > 0x7fu) {
			return 0u;
		}
		i++;
	}
	return 1u;
}

static __attribute__((noinline, target("avx2"))) uint64_t kernels_bytes_simd_ascii_prefix_avx2(
	const uint8_t *buf,
	uint64_t n
) {
	if (n == 0ull || !buf) {
		return 0ull;
	}
	uint64_t i = 0ull;
	while (n - i >= 32ull) {
		__m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
		if (_mm256_movemask_epi8(v) != 0) {
			break;
		}
		i += 32ull;
	}
	_mm256_zeroupper();
	return i;
}

static __attribute__((noinline)) uint64_t kernels_bytes_simd_ascii_prefix_sse2(
	const uint8_t *buf,
	uint64_t n
) {
	if (n == 0ull || !buf) {
		return 0ull;
	}
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i v = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
		if (_mm_movemask_epi8(v) != 0) {
			break;
		}
		i += 16ull;
	}
	return i;
}

static __attribute__((noinline, target("avx2"))) uint32_t kernels_bytes_simd_equal_avx2(
	const uint8_t *a,
	const uint8_t *b,
	uint64_t n
) {
	if (n == 0ull) {
		return 1u;
	}
	if (!a || !b) {
		return 0u;
	}
	uint64_t i = 0ull;
	while (n - i >= 32ull) {
		__m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
		__m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
		if ((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb)) != 0xffffffffu) {
			_mm256_zeroupper();
			return 0u;
		}
		i += 32ull;
	}
	while (i < n) {
		if (a[i] != b[i]) {
			_mm256_zeroupper();
			return 0u;
		}
		i++;
	}
	_mm256_zeroupper();
	return 1u;
}

static __attribute__((noinline)) uint32_t kernels_bytes_simd_equal_sse2(
	const uint8_t *a,
	const uint8_t *b,
	uint64_t n
) {
	if (n == 0ull) {
		return 1u;
	}
	if (!a || !b) {
		return 0u;
	}
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
		__m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
		if ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xffffu) {
			return 0u;
		}
		i += 16ull;
	}
	while (i < n) {
		if (a[i] != b[i]) {
			return 0u;
		}
		i++;
	}
	return 1u;
}

static __attribute__((noinline, target("avx2"))) void kernels_bytes_simd_xor_avx2(
	uint8_t *out,
	const uint8_t *a,
	const uint8_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 32ull) {
		__m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
		__m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
		_mm256_storeu_si256((__m256i *)(void *)(out + i), _mm256_xor_si256(va, vb));
		i += 32ull;
	}
	while (i < n) {
		out[i] = a[i] ^ b[i];
		i++;
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, target("avx2"))) void kernels_bytes_simd_and_avx2(
	uint8_t *out,
	const uint8_t *a,
	const uint8_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 32ull) {
		__m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
		__m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
		_mm256_storeu_si256((__m256i *)(void *)(out + i), _mm256_and_si256(va, vb));
		i += 32ull;
	}
	while (i < n) {
		out[i] = a[i] & b[i];
		i++;
	}
	_mm256_zeroupper();
}

static __attribute__((noinline, target("avx2"))) void kernels_bytes_simd_or_avx2(
	uint8_t *out,
	const uint8_t *a,
	const uint8_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 32ull) {
		__m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
		__m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
		_mm256_storeu_si256((__m256i *)(void *)(out + i), _mm256_or_si256(va, vb));
		i += 32ull;
	}
	while (i < n) {
		out[i] = a[i] | b[i];
		i++;
	}
	_mm256_zeroupper();
}

static __attribute__((noinline)) void kernels_bytes_simd_xor_sse2(
	uint8_t *out,
	const uint8_t *a,
	const uint8_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
		__m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
		_mm_storeu_si128((__m128i *)(void *)(out + i), _mm_xor_si128(va, vb));
		i += 16ull;
	}
	while (i < n) {
		out[i] = a[i] ^ b[i];
		i++;
	}
}

static __attribute__((noinline)) void kernels_bytes_simd_and_sse2(
	uint8_t *out,
	const uint8_t *a,
	const uint8_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
		__m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
		_mm_storeu_si128((__m128i *)(void *)(out + i), _mm_and_si128(va, vb));
		i += 16ull;
	}
	while (i < n) {
		out[i] = a[i] & b[i];
		i++;
	}
}

static __attribute__((noinline)) void kernels_bytes_simd_or_sse2(
	uint8_t *out,
	const uint8_t *a,
	const uint8_t *b,
	uint64_t n
) {
	if (n == 0ull || !out || !a || !b) {
		return;
	}
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
		__m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
		_mm_storeu_si128((__m128i *)(void *)(out + i), _mm_or_si128(va, vb));
		i += 16ull;
	}
	while (i < n) {
		out[i] = a[i] | b[i];
		i++;
	}
}

#else

static inline int64_t kernels_bytes_simd_find_avx2(const uint8_t *buf, uint64_t n, uint8_t target) {
	(void)buf;
	(void)n;
	(void)target;
	return -1;
}

static inline int64_t kernels_bytes_simd_find_sse2(const uint8_t *buf, uint64_t n, uint8_t target) {
	(void)buf;
	(void)n;
	(void)target;
	return -1;
}

static inline uint64_t kernels_bytes_simd_count_avx2(const uint8_t *buf, uint64_t n, uint8_t target) {
	(void)buf;
	(void)n;
	(void)target;
	return 0ull;
}

static inline uint64_t kernels_bytes_simd_count_sse2(const uint8_t *buf, uint64_t n, uint8_t target) {
	(void)buf;
	(void)n;
	(void)target;
	return 0ull;
}

static inline uint32_t kernels_bytes_simd_is_ascii_avx2(const uint8_t *buf, uint64_t n) {
	(void)buf;
	(void)n;
	return 0u;
}

static inline uint32_t kernels_bytes_simd_is_ascii_sse2(const uint8_t *buf, uint64_t n) {
	(void)buf;
	(void)n;
	return 0u;
}

static inline uint64_t kernels_bytes_simd_ascii_prefix_avx2(const uint8_t *buf, uint64_t n) {
	(void)buf;
	(void)n;
	return 0ull;
}

static inline uint64_t kernels_bytes_simd_ascii_prefix_sse2(const uint8_t *buf, uint64_t n) {
	(void)buf;
	(void)n;
	return 0ull;
}

static inline uint32_t kernels_bytes_simd_equal_avx2(const uint8_t *a, const uint8_t *b, uint64_t n) {
	(void)a;
	(void)b;
	(void)n;
	return 0u;
}

static inline uint32_t kernels_bytes_simd_equal_sse2(const uint8_t *a, const uint8_t *b, uint64_t n) {
	(void)a;
	(void)b;
	(void)n;
	return 0u;
}

static inline void kernels_bytes_simd_xor_avx2(uint8_t *out, const uint8_t *a, const uint8_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bytes_simd_and_avx2(uint8_t *out, const uint8_t *a, const uint8_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bytes_simd_or_avx2(uint8_t *out, const uint8_t *a, const uint8_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bytes_simd_xor_sse2(uint8_t *out, const uint8_t *a, const uint8_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bytes_simd_and_sse2(uint8_t *out, const uint8_t *a, const uint8_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

static inline void kernels_bytes_simd_or_sse2(uint8_t *out, const uint8_t *a, const uint8_t *b, uint64_t n) {
	(void)out;
	(void)a;
	(void)b;
	(void)n;
}

#endif

#endif
