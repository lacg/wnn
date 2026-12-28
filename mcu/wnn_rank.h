/* The output layer over RANK tables (scripts/rank_tables.py explains them). Included by wnn_cascade.c when the model
 * header defines WNN_KEY_FORMAT_RANK; replaces encode + address + binary search, same fired cells, same setpoint.
 *
 * A decision: (1) per source, walk its level to the new feature value; every cut crossed adds its weight to (or takes
 * it from) the rank of the neurons wired to it; (2) look up only the neurons whose rank moved; (3) a cell that changed
 * moves its bank's sum by one. Work follows what the vehicle did in the last 10 ms, and is bounded by all cuts crossed
 * at once plus one lookup per neuron. */
#ifndef WNN_RANK_H
#define WNN_RANK_H

static void rank_reset(wnn_rank_t *r)
{
	memset(r, 0, sizeof *r);
	memset(r->dirty, 1, sizeof r->dirty);
}

/* The wires [w, end) of one crossed cut; `up` is a constant at every call, so the loop has no test in it. */
static inline __attribute__((always_inline)) void rank_wires(wnn_rank_t *r, unsigned w, unsigned end, const uint32_t *weights, int up)
{
	uint8_t *dirty = (uint8_t *)r->dirty;
	for (; w < end; w++)
	{
#if WNN_RANK_SMALL
		uint32_t n = wnn_rk_wire_n[w], weight = weights[wnn_rk_wire_w[w]];
#else
		uint32_t n = wnn_rk_wire[w] & 0xffu, weight = wnn_rk_wire[w] >> 8;
		(void)weights;
#endif
		r->rank[n] = up ? r->rank[n] + weight : r->rank[n] - weight;
		dirty[n] = 1;
	}
}

/* One cut crossed: up = 1 passed, 0 fell back. */
static inline __attribute__((always_inline)) void rank_cross(wnn_rank_t *r, unsigned cut, int up)
{
	unsigned w = wnn_rk_wire_off[cut], end = wnn_rk_wire_off[cut + 1];
#if WNN_RANK_SMALL
	/* A wire's weight index is one byte; the cut's last wire_hi wires count from weight 256 on. */
	unsigned hi = end - wnn_rk_wire_hi[cut];
	rank_wires(r, w, hi, wnn_rk_weights, up);
	rank_wires(r, hi, end, &wnn_rk_weights[256], up);
#else
	rank_wires(r, w, end, 0, up);
#endif
}

static __attribute__((noinline)) void rank_up(wnn_rank_t *r, unsigned cut)
{
	rank_cross(r, cut, 1);
}

static __attribute__((noinline)) void rank_down(wnn_rank_t *r, unsigned cut)
{
	rank_cross(r, cut, 0);
}

/* Thermometer level of every source: the number of its cuts with x >= cut (a NaN passes none, as in Rust). */
static void rank_levels(wnn_rank_t *r, const float *features)
{
	for (unsigned s = 0; s < WNN_RANK_SOURCES; s++)
	{
		float x = features[wnn_rk_src[s]];
		unsigned lo = wnn_rk_cut_off[s], n = wnn_rk_cut_off[s + 1] - lo, l = r->level[s];
		const float *cut = &wnn_rk_cuts[lo];
		while (l < n && x >= cut[l]) rank_up(r, lo + l++);
		while (l > 0 && !(x >= cut[l - 1])) rank_down(r, lo + --l);
		r->level[s] = (uint8_t)l;
	}
}

#define WNN_RANK_BITS 19u
#if WNN_RANK_SMALL

static uint32_t rank_peek(uint32_t bit)
{
	const uint32_t *w = &wnn_rk_stream[bit >> 5];
	uint32_t s = bit & 31u;
	return s ? (w[0] << s) | (w[1] >> (32u - s)) : w[0];
}

/* The last block whose first rank is <= rank, then its Elias-gamma gaps up to rank. */
static int rank_present(uint32_t n, uint32_t rank)
{
	const uint32_t mask = (1u << WNN_RANK_BITS) - 1u;
	uint32_t first = wnn_rk_blk_off[n], lo = first, hi = wnn_rk_blk_off[n + 1];
	while (lo < hi)
	{
		uint32_t m = (lo + hi) >> 1;
		if ((wnn_rk_blk[m] & mask) <= rank) lo = m + 1; else hi = m;
	}
	if (lo == first) return 0;
	uint32_t at = wnn_rk_blk[lo - 1], key = at & mask, bit = wnn_rk_key_bit[n] + (at >> WNN_RANK_BITS);
	for (uint32_t i = 1; key < rank && i < WNN_RANK_BLOCK; i++)
	{
		uint32_t v = rank_peek(bit);
		if ((v >> (32u - WNN_RANK_BITS)) == 0u) return 0;   /* end of a short block */
		uint32_t z = (uint32_t)__builtin_clz(v);
		if (z > 15u) key += rank_peek(bit + z) >> (31u - z);
		else key += v >> (31u - 2u * z);
		bit += 2u * z + 1u;
	}
	return key == rank;
}
#else
/* Three hash segments (scripts/rank_cuckoo.py, the same multiplier): the slot and the word name one rank. */
static inline __attribute__((always_inline)) int rank_present(uint32_t n, uint32_t rank)
{
	const uint32_t mask = (1u << WNN_RANK_BITS) - 1u;
	uint32_t t = wnn_rk_tab[n], size = t >> 20, p = rank * 0x1E3A5u;
	const uint16_t *seg = &wnn_rk_slot[t & 0xfffffu];
	if (seg[(p & mask) * size >> WNN_RANK_BITS] == (p & 0xffffu)) return 1;
	p *= 0x1E3A5u;
	seg += size;
	if (seg[(p & mask) * size >> WNN_RANK_BITS] == (p & 0xffffu)) return 1;
	p *= 0x1E3A5u;
	seg += size;
	return seg[(p & mask) * size >> WNN_RANK_BITS] == (p & 0xffffu);
}
#endif

/* A cell changed: its bank's sum moves by one (the first half of a bank excites, the second inhibits). */
static void rank_flip(wnn_rank_t *r, uint32_t n)
{
	int32_t step = (n % WNN_LEVELS < WNN_LEVELS / 2) ? 1 : -1;
	r->fired[n] ^= 1u;
	r->sum[n / WNN_LEVELS] += r->fired[n] ? step : -step;
}

/* Look up every neuron whose rank moved; keep the bank sums. */
static __attribute__((noinline)) void rank_lookup(wnn_rank_t *r)
{
	for (uint32_t first = 0; first < WNN_NEURONS; first += 4u)
	{
		uint32_t todo = r->dirty[first / 4u];
		if (todo == 0) continue;
		r->dirty[first / 4u] = 0;
		do
		{
			uint32_t n = first + ((uint32_t)__builtin_ctz(todo) >> 3);
			todo &= todo - 1u;
			if ((uint32_t)rank_present(n, r->rank[n]) != r->fired[n]) rank_flip(r, n);
		} while (todo);
	}
}

static void encode_frame(wnn_ctrl_t *c)
{
	rank_levels(&c->rank, c->features);
}

static void forward_output(wnn_ctrl_t *c)
{
	rank_lookup(&c->rank);
}

/* cell_mode.rs decode_motor_cells, BINARY antagonist: the sums are small whole numbers, so the f32 value is the same. */
static float bank_decode(const wnn_ctrl_t *c, int m)
{
	return clampf_rs(0.5f + (float)c->rank.sum[m] / (float)WNN_LEVELS, 0.0f, 1.0f);
}

#endif /* WNN_RANK_H */
