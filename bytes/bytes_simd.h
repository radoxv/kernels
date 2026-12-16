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

static __attribute__((noinline, unused, target("avx2"))) int64_t kernels_bytes_simd_find_avx2(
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

static __attribute__((noinline, unused)) int64_t kernels_bytes_simd_find_sse2(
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

static __attribute__((noinline, unused, target("avx2"))) uint64_t kernels_bytes_simd_count_avx2(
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

static __attribute__((noinline, unused)) uint64_t kernels_bytes_simd_count_sse2(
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

static __attribute__((noinline, unused, target("avx2"))) uint32_t kernels_bytes_simd_is_ascii_avx2(
	const uint8_t *buf,
	uint64_t n
) {
	if (n == 0ull) {
		return 1u;
	}
	if (!buf) {
		return 0u;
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

static __attribute__((noinline, unused)) uint32_t kernels_bytes_simd_is_ascii_sse2(
	const uint8_t *buf,
	uint64_t n
) {
	if (n == 0ull) {
		return 1u;
	}
	if (!buf) {
		return 0u;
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

static __attribute__((noinline, unused, target("avx2"))) uint64_t kernels_bytes_simd_ascii_prefix_avx2(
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

static __attribute__((noinline, unused)) uint64_t kernels_bytes_simd_ascii_prefix_sse2(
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

/* Keiser-Lemire SIMD UTF-8 lookup-table validation (AVX2 32-byte blocks).
 * Returns a guaranteed-valid UTF-8 codepoint boundary offset <= n so the
 * scalar tail always reports the exact start byte of the first invalid sequence. */
static __attribute__((noinline, unused, target("avx2"))) uint64_t kernels_bytes_simd_utf8_prefix_avx2(
	const uint8_t *buf,
	uint64_t n
) {
	if (n < 32ull || !buf) {
		return 0ull;
	}
	const __m256i zero = _mm256_setzero_si256();
	const __m256i mask_0f = _mm256_set1_epi8(0x0f);
	const __m256i mask_80 = _mm256_set1_epi8((char)0x80);
	const __m256i off_df = _mm256_set1_epi8((char)0xdf);
	const __m256i off_ef = _mm256_set1_epi8((char)0xef);
	const __m256i byte_1_high = _mm256_setr_epi8(
		0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
		(char)0x80, (char)0x80, (char)0x80, (char)0x80,
		0x11, 0x01, 0x0d, 0x61,
		0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
		(char)0x80, (char)0x80, (char)0x80, (char)0x80,
		0x11, 0x01, 0x0d, 0x61
	);
	const __m256i byte_1_low = _mm256_setr_epi8(
		(char)0xb7, (char)0x93, (char)0x83, (char)0x83,
		(char)0xc3, (char)0xe3, (char)0xe3, (char)0xe3,
		(char)0xe3, (char)0xe3, (char)0xe3, (char)0xe3,
		(char)0xe3, (char)0xeb, (char)0xe3, (char)0xe3,
		(char)0xb7, (char)0x93, (char)0x83, (char)0x83,
		(char)0xc3, (char)0xe3, (char)0xe3, (char)0xe3,
		(char)0xe3, (char)0xe3, (char)0xe3, (char)0xe3,
		(char)0xe3, (char)0xeb, (char)0xe3, (char)0xe3
	);
	const __m256i byte_2_high = _mm256_setr_epi8(
		0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
		(char)0xb6, (char)0xd6, (char)0xda, (char)0xda,
		0x01, 0x01, 0x01, 0x01,
		0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
		(char)0xb6, (char)0xd6, (char)0xda, (char)0xda,
		0x01, 0x01, 0x01, 0x01
	);
	const __m256i incomplete_mask = _mm256_setr_epi8(
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xef, (char)0xdf, (char)0xbf
	);
	__m256i prev = zero;
	int prev_incomplete = 0;
	uint64_t i = 0ull;
	while (n - i >= 32ull) {
		__m256i curr = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
		if (_mm256_movemask_epi8(curr) == 0) {
			if (prev_incomplete) {
				break;
			}
			prev = zero;
			i += 32ull;
			while (n - i >= 64ull) {
				__m256i a = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
				__m256i b = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + 32ull));
				if (_mm256_movemask_epi8(_mm256_or_si256(a, b)) != 0) {
					break;
				}
				i += 64ull;
			}
			continue;
		}
		__m256i prev_hi = _mm256_permute2x128_si256(prev, curr, 0x21);
		__m256i prev1 = _mm256_alignr_epi8(curr, prev_hi, 15);
		__m256i prev2 = _mm256_alignr_epi8(curr, prev_hi, 14);
		__m256i prev3 = _mm256_alignr_epi8(curr, prev_hi, 13);

		__m256i p1_hi = _mm256_and_si256(_mm256_srli_epi16(prev1, 4), mask_0f);
		__m256i p1_lo = _mm256_and_si256(prev1, mask_0f);
		__m256i c_hi = _mm256_and_si256(_mm256_srli_epi16(curr, 4), mask_0f);

		__m256i sc = _mm256_and_si256(
			_mm256_and_si256(
				_mm256_shuffle_epi8(byte_1_high, p1_hi),
				_mm256_shuffle_epi8(byte_1_low, p1_lo)
			),
			_mm256_shuffle_epi8(byte_2_high, c_hi)
		);

		__m256i is_3 = _mm256_subs_epu8(prev2, off_df);
		__m256i is_4 = _mm256_subs_epu8(prev3, off_ef);
		__m256i must23 = _mm256_and_si256(
			_mm256_cmpgt_epi8(_mm256_or_si256(is_3, is_4), zero),
			mask_80
		);
		__m256i err = _mm256_xor_si256(sc, must23);
		if (!_mm256_testz_si256(err, err)) {
			break;
		}
		prev = curr;
		__m256i inc = _mm256_subs_epu8(curr, incomplete_mask);
		prev_incomplete = !_mm256_testz_si256(inc, inc);
		i += 32ull;
	}
	_mm256_zeroupper();
	if (i == 0ull) {
		return 0ull;
	}
	if (!prev_incomplete && i == n) {
		return n;
	}
	uint64_t pos = (i >= 3ull) ? (i - 3ull) : 0ull;
	while (pos > 0ull && (buf[pos] & 0xc0u) == 0x80u) {
		pos--;
	}
	return pos;
}

/* Keiser-Lemire SIMD UTF-8 lookup-table validation (SSE4.2 / SSSE3 16-byte blocks). */
static __attribute__((noinline, unused, target("sse4.2"))) uint64_t kernels_bytes_simd_utf8_prefix_sse42(
	const uint8_t *buf,
	uint64_t n
) {
	if (n < 16ull || !buf) {
		return 0ull;
	}
	const __m128i zero = _mm_setzero_si128();
	const __m128i mask_0f = _mm_set1_epi8(0x0f);
	const __m128i mask_80 = _mm_set1_epi8((char)0x80);
	const __m128i off_df = _mm_set1_epi8((char)0xdf);
	const __m128i off_ef = _mm_set1_epi8((char)0xef);
	const __m128i byte_1_high = _mm_setr_epi8(
		0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
		(char)0x80, (char)0x80, (char)0x80, (char)0x80,
		0x11, 0x01, 0x0d, 0x61
	);
	const __m128i byte_1_low = _mm_setr_epi8(
		(char)0xb7, (char)0x93, (char)0x83, (char)0x83,
		(char)0xc3, (char)0xe3, (char)0xe3, (char)0xe3,
		(char)0xe3, (char)0xe3, (char)0xe3, (char)0xe3,
		(char)0xe3, (char)0xeb, (char)0xe3, (char)0xe3
	);
	const __m128i byte_2_high = _mm_setr_epi8(
		0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
		(char)0xb6, (char)0xd6, (char)0xda, (char)0xda,
		0x01, 0x01, 0x01, 0x01
	);
	const __m128i incomplete_mask = _mm_setr_epi8(
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xff, (char)0xff, (char)0xff,
		(char)0xff, (char)0xef, (char)0xdf, (char)0xbf
	);
	__m128i prev = zero;
	int prev_incomplete = 0;
	uint64_t i = 0ull;
	while (n - i >= 16ull) {
		__m128i curr = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
		if (_mm_movemask_epi8(curr) == 0) {
			if (prev_incomplete) {
				break;
			}
			prev = zero;
			i += 16ull;
			continue;
		}
		__m128i prev1 = _mm_alignr_epi8(curr, prev, 15);
		__m128i prev2 = _mm_alignr_epi8(curr, prev, 14);
		__m128i prev3 = _mm_alignr_epi8(curr, prev, 13);

		__m128i p1_hi = _mm_and_si128(_mm_srli_epi16(prev1, 4), mask_0f);
		__m128i p1_lo = _mm_and_si128(prev1, mask_0f);
		__m128i c_hi = _mm_and_si128(_mm_srli_epi16(curr, 4), mask_0f);

		__m128i sc = _mm_and_si128(
			_mm_and_si128(
				_mm_shuffle_epi8(byte_1_high, p1_hi),
				_mm_shuffle_epi8(byte_1_low, p1_lo)
			),
			_mm_shuffle_epi8(byte_2_high, c_hi)
		);

		__m128i is_3 = _mm_subs_epu8(prev2, off_df);
		__m128i is_4 = _mm_subs_epu8(prev3, off_ef);
		__m128i must23 = _mm_and_si128(
			_mm_cmpgt_epi8(_mm_or_si128(is_3, is_4), zero),
			mask_80
		);
		__m128i err = _mm_xor_si128(sc, must23);
		if (!_mm_testz_si128(err, err)) {
			break;
		}
		prev = curr;
		__m128i inc = _mm_subs_epu8(curr, incomplete_mask);
		prev_incomplete = !_mm_testz_si128(inc, inc);
		i += 16ull;
	}
	if (i == 0ull) {
		return 0ull;
	}
	if (!prev_incomplete && i == n) {
		return n;
	}
	uint64_t pos = (i >= 3ull) ? (i - 3ull) : 0ull;
	while (pos > 0ull && (buf[pos] & 0xc0u) == 0x80u) {
		pos--;
	}
	return pos;
}

static __attribute__((noinline, unused, target("avx2"))) int64_t kernels_bytes_simd_find_pair_avx2(
	const uint8_t *buf,
	uint64_t n,
	uint8_t b0,
	uint8_t b1,
	uint64_t off1
) {
	if (!buf || off1 == 0ull || n <= off1) {
		return -1;
	}
	const uint64_t search_len = n - off1;
	const __m256i v_b0 = _mm256_set1_epi8((char)b0);
	const __m256i v_b1 = _mm256_set1_epi8((char)b1);
	uint64_t i = 0ull;
	while (search_len - i >= 32ull) {
		__m256i x0 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i));
		__m256i x1 = _mm256_loadu_si256((const __m256i *)(const void *)(buf + i + off1));
		__m256i eq = _mm256_and_si256(_mm256_cmpeq_epi8(x0, v_b0), _mm256_cmpeq_epi8(x1, v_b1));
		uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
		if (m != 0u) {
			_mm256_zeroupper();
			return (int64_t)(i + (uint64_t)__builtin_ctz(m));
		}
		i += 32ull;
	}
	while (i < search_len) {
		if (buf[i] == b0 && buf[i + off1] == b1) {
			_mm256_zeroupper();
			return (int64_t)i;
		}
		i++;
	}
	_mm256_zeroupper();
	return -1;
}

static __attribute__((noinline, unused)) int64_t kernels_bytes_simd_find_pair_sse2(
	const uint8_t *buf,
	uint64_t n,
	uint8_t b0,
	uint8_t b1,
	uint64_t off1
) {
	if (!buf || off1 == 0ull || n <= off1) {
		return -1;
	}
	const uint64_t search_len = n - off1;
	const __m128i v_b0 = _mm_set1_epi8((char)b0);
	const __m128i v_b1 = _mm_set1_epi8((char)b1);
	uint64_t i = 0ull;
	while (search_len - i >= 16ull) {
		__m128i x0 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i));
		__m128i x1 = _mm_loadu_si128((const __m128i *)(const void *)(buf + i + off1));
		__m128i eq = _mm_and_si128(_mm_cmpeq_epi8(x0, v_b0), _mm_cmpeq_epi8(x1, v_b1));
		uint32_t m = (uint32_t)_mm_movemask_epi8(eq);
		if (m != 0u) {
			return (int64_t)(i + (uint64_t)__builtin_ctz(m));
		}
		i += 16ull;
	}
	while (i < search_len) {
		if (buf[i] == b0 && buf[i + off1] == b1) {
			return (int64_t)i;
		}
		i++;
	}
	return -1;
}

static __attribute__((noinline, unused, target("avx2"))) uint32_t kernels_bytes_simd_equal_avx2(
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

static __attribute__((noinline, unused)) uint32_t kernels_bytes_simd_equal_sse2(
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

static __attribute__((noinline, unused, target("avx2"))) void kernels_bytes_simd_xor_avx2(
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

static __attribute__((noinline, unused, target("avx2"))) void kernels_bytes_simd_and_avx2(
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

static __attribute__((noinline, unused, target("avx2"))) void kernels_bytes_simd_or_avx2(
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

static __attribute__((noinline, unused)) void kernels_bytes_simd_xor_sse2(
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

static __attribute__((noinline, unused)) void kernels_bytes_simd_and_sse2(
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

static __attribute__((noinline, unused)) void kernels_bytes_simd_or_sse2(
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

static inline uint64_t kernels_bytes_simd_utf8_prefix_avx2(const uint8_t *buf, uint64_t n) {
	(void)buf;
	(void)n;
	return 0ull;
}

static inline uint64_t kernels_bytes_simd_utf8_prefix_sse42(const uint8_t *buf, uint64_t n) {
	(void)buf;
	(void)n;
	return 0ull;
}

static inline int64_t kernels_bytes_simd_find_pair_avx2(const uint8_t *buf, uint64_t n, uint8_t b0, uint8_t b1, uint64_t off1) {
	(void)buf;
	(void)n;
	(void)b0;
	(void)b1;
	(void)off1;
	return -1;
}

static inline int64_t kernels_bytes_simd_find_pair_sse2(const uint8_t *buf, uint64_t n, uint8_t b0, uint8_t b1, uint64_t off1) {
	(void)buf;
	(void)n;
	(void)b0;
	(void)b1;
	(void)off1;
	return -1;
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
