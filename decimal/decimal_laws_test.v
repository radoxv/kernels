module decimal

// Simple deterministic SplitMix64 PRNG for reproducible law checks.
struct LawRng {
mut:
	state u64
}

fn (mut r LawRng) next_u64() u64 {
	r.state += 0x9e3779b97f4a7c15
	mut z := r.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

fn (mut r LawRng) next_range_i64(lo i64, hi i64) i64 {
	span := u64(hi - lo) + 1
	return lo + i64(r.next_u64() % span)
}

fn law_parse_format_round_trip_impl() ! {
	mut rng := LawRng{
		state: 0xdec1a12026000001
	}
	for _ in 0 .. 200 {
		m := rng.next_range_i64(-1_000_000_000_000, 1_000_000_000_000)
		s := u8(rng.next_u64() % 19)
		d := from_scaled_i64(m, s)!
		txt := d.format()
		defer {
			unsafe { txt.free() }
		}
		parsed := parse(txt)!
		assert parsed.mantissa() == d.mantissa()
		assert parsed.scale() == d.scale()
		assert parsed.equals_numeric(d)
	}
}

fn test_law_parse_format_round_trip() {
	law_parse_format_round_trip_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn law_add_sub_exact_inverse_and_commutativity_impl() ! {
	mut rng := LawRng{
		state: 0xdec1a12026000002
	}
	ctx := new_context(18, .exact)!
	for _ in 0 .. 200 {
		ma := rng.next_range_i64(-100_000_000, 100_000_000)
		mb := rng.next_range_i64(-100_000_000, 100_000_000)
		sa := u8(rng.next_u64() % 7)
		sb := u8(rng.next_u64() % 7)
		a := from_scaled_i64(ma, sa)!
		b := from_scaled_i64(mb, sb)!
		ab := ctx.add(a, b)!
		ba := ctx.add(b, a)!
		assert ab.equals_numeric(ba)
		back := ctx.sub(ab, b)!
		assert back.equals_numeric(a)
	}
}

fn test_law_add_sub_exact_inverse_and_commutativity() {
	law_add_sub_exact_inverse_and_commutativity_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn law_divide_half_even_error_bound_impl() ! {
	mut rng := LawRng{
		state: 0xdec1a12026000003
	}
	ctx := new_context(4, .half_even)!
	ctx_exact := new_context(18, .exact)!
	// |q * b - a| <= 0.5 * 10^(-4) * |b|
	half_ulp := from_scaled_i64(5, 5)!
	for _ in 0 .. 150 {
		ma := rng.next_range_i64(-1_000_000, 1_000_000)
		mut mb := rng.next_range_i64(-10_000, 10_000)
		if mb == 0 {
			mb = 1
		}
		sa := u8(rng.next_u64() % 4)
		sb := u8(rng.next_u64() % 4)
		a := from_scaled_i64(ma, sa)!
		b := from_scaled_i64(mb, sb)!
		q := ctx.divide(a, b)!
		qb := ctx_exact.mul(q, b)!
		diff := ctx_exact.sub(qb, a)!
		abs_diff := diff.abs()!
		abs_b := b.abs()!
		bound := ctx_exact.mul(half_ulp, abs_b)!
		assert abs_diff.compare(bound) <= 0
	}
}

fn test_law_divide_half_even_error_bound() {
	law_divide_half_even_error_bound_impl() or {
		unsafe { err.free() }
		assert false
	}
}

fn law_money_split_conservation_impl() ! {
	mut rng := LawRng{
		state: 0xdec1a12026000004
	}
	eur := new_currency('EUR')!
	ctx := new_context(2, .exact)!
	mut parts := []Money{len: 16}
	defer {
		unsafe { parts.free() }
	}
	for _ in 0 .. 100 {
		amt_m := rng.next_range_i64(-10_000_000, 10_000_000)
		n := int(rng.next_u64() % 16) + 1
		m := new_money(from_scaled_i64(amt_m, 2)!, eur)!
		mut slice_view := unsafe { parts[..n] }
		m.split_equal_into(mut slice_view)!
		mut total := new_money(from_scaled_i64(0, 2)!, eur)!
		for i in 0 .. n {
			total = total.add(slice_view[i], ctx)!
		}
		assert total.amount().equals_numeric(m.amount())
	}
}

fn test_law_money_split_conservation() {
	law_money_split_conservation_impl() or {
		unsafe { err.free() }
		assert false
	}
}
