/* Deterministic f32 transcendentals: the C twin of ram_core det_math.rs (IEEE basic ops only, no libm), so the
 * simulator (CPU and Metal) and the board give the same bits. Since ABI 114 (CTRL-173) the controller, the firmware
 * rate / attitude stages and the f32 Mahony heading all use these. Build with -ffp-contract=off. */
#ifndef DET_MATH_H
#define DET_MATH_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#define DET_PI_F 3.1415927f
#define DET_PI_2_F 1.5707964f

/* det_math.rs atan01_det: Taylor to t^15 after one tan(pi/8) reduction. */
static inline float atan01_det(float a)
{
	float base = 0.0f, t = a;
	if (a > 0.41421357f)
	{
		base = 0.7853982f;
		t = (a - 1.0f) / (a + 1.0f);
	}
	float s = t * t;
	float p = ((((((-0.06666667f * s + 0.07692308f) * s + -0.09090909f) * s + 0.11111111f) * s + -0.14285715f) * s + 0.2f) * s)
		+ -0.33333334f;
	return base + (t + (t * s) * p);
}

static inline float atan2_det(float y, float x)
{
	float ax = fabsf(x), ay = fabsf(y);
	if (ax == 0.0f && ay == 0.0f) return 0.0f;
	int swap = ay > ax;
	float a = swap ? (ax / ay) : (ay / ax);
	float r = atan01_det(a);
	if (swap) r = DET_PI_2_F - r;
	if (x < 0.0f) r = DET_PI_F - r;
	if (y < 0.0f) r = -r;
	return r;
}

static inline float asin_det(float s)
{
	return atan2_det(s, sqrtf((1.0f - s) * (1.0f + s)));
}

static inline float det_from_bits(uint32_t b)
{
	float f;
	memcpy(&f, &b, sizeof f);
	return f;
}

/* det_math.rs ln_det (x a positive normal). */
static inline float ln_det(float x)
{
	uint32_t bits;
	memcpy(&bits, &x, sizeof bits);
	int k = (int)((bits >> 23) & 0xffu) - 127;
	float m = det_from_bits((bits & 0x007fffffu) | 0x3f800000u);
	if (m > 1.41421356f)
	{
		m = m * 0.5f;
		k += 1;
	}
	float f = m - 1.0f, s = f / (2.0f + f), z = s * s, w = z * z;
	float t1 = w * (0.40000972f + w * 0.24279079f);
	float t2 = z * (0.6666666f + w * 0.28498787f);
	float r = t2 + t1, hfsq = 0.5f * f * f, kf = (float)k;
	return kf * 6.9313812e-1f - ((hfsq - (s * (hfsq + r) + kf * 9.0580006e-6f)) - f);
}

/* det_math.rs exp_det. */
static inline float exp_det(float x)
{
	if (x != x) return x;
	if (x > 88.72283f) return INFINITY;
	if (x < -87.33654f) return 0.0f;
	int k = (int)(x * 1.442695f + (x < 0.0f ? -0.5f : 0.5f));
	float kf = (float)k;
	float hi = x - kf * 6.9314575e-1f, lo = kf * 1.4286068e-6f;
	float r = hi - lo, t = r * r;
	float c = r - t * (1.6666625e-1f + t * -2.7667333e-3f);
	float y = 1.0f - ((lo - (r * c) / (2.0f - c)) - hi);
	int h = k / 2;
	return y * det_from_bits((uint32_t)(h + 127) << 23) * det_from_bits((uint32_t)(k - h + 127) << 23);
}

/* det_math.rs pow_det: a^g for a >= 0, g > 0. */
static inline float pow_det(float a, float g)
{
	if (a < 1.17549435e-38f) return 0.0f;
	if (a == 1.0f) return 1.0f;
	return exp_det(g * ln_det(a));
}

#endif /* DET_MATH_H */
