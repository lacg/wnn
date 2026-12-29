/* See outer_laws.h. Keep the Rust operation order; build with -ffp-contract=off. */
#include "outer_laws.h"
#include "det_math.h"

#include <math.h>

#ifdef OUTER_F32
#define O_SQRT sqrtf
#define O_COS cosf
#define O_ASIN asin_det
#define O_ATAN2 atan2_det
#else
#define O_SQRT sqrt
#define O_COS cos
#define O_ASIN asin
#define O_ATAN2 atan2
#endif
#define O(x) ((out_real)(x))

/* altitude_integrator.rs INTEGRAL_ACCEL_SHARE. */
#define INTEGRAL_ACCEL_SHARE 0.4

static out_real clamp_o(out_real x, out_real lo, out_real hi)
{
	if (x < lo) x = lo;
	if (x > hi) x = hi;
	return x;
}

void outer_init(outer_laws_t *o, double mass, double gravity, double k_thrust, double alt_w, double alt_zeta,
                double alt_max, double pos_w, double pos_zeta, double max_tilt, double anchor_pwm, double dt)
{
	double hover = sqrt(mass * gravity / (4.0 * k_thrust));
	double b_z = 8.0 * k_thrust * hover / mass;
	alt_int_t *a = &o->alt_int;
	a->k_e = 1.0f;
	a->k_i = (float)(alt_w / 4.0);
	a->k_v = 1.0f;
	a->i_max = (float)(INTEGRAL_ACCEL_SHARE * gravity / (alt_w * alt_w * alt_w / 4.0));
	a->w2 = (float)(alt_w * alt_w);
	a->c = (float)(2.0 * alt_zeta * alt_w);
	a->az_limit = (float)(b_z * alt_max);
	a->dt = (float)dt;
	o->b_z = O(b_z);
	o->alt_w = O(alt_w);
	o->alt_zeta = O(alt_zeta);
	o->alt_max = O(alt_max);
	o->g = O(gravity);
	o->pos_w = O(pos_w);
	o->pos_zeta = O(pos_zeta);
	o->max_tilt = O(max_tilt);
	o->anchor_pwm = O(anchor_pwm);
	outer_reset(o);
}

void outer_reset(outer_laws_t *o)
{
	o->alt_int.integral = 0.0f;
}

void alt_int_shape(alt_int_t *a, float alt_err, float vz, float out[2])
{
	float e = a->k_e * alt_err + a->k_i * a->integral;
	float v = a->k_v * vz;
	float az = a->w2 * e - a->c * v;
	if (fabsf(az) < a->az_limit)
	{
		float i = a->integral + alt_err * a->dt;
		if (i < -a->i_max) i = -a->i_max;
		if (i > a->i_max) i = a->i_max;
		a->integral = i;
	}
	out[0] = e;
	out[1] = v;
}

/* AltitudePd::delta. */
out_real outer_alt_pd(const outer_laws_t *o, out_real alt_err, out_real vz)
{
	out_real az = o->alt_w * o->alt_w * alt_err - O(2.0) * o->alt_zeta * o->alt_w * vz;
	return clamp_o(az / o->b_z, -o->alt_max, o->alt_max);
}

/* PositionLoop::tilt_ref on err = -x, -y (TiltLaw::Simple). */
static void hold_tilt(const outer_laws_t *o, const outer_in_t *in, float tgt[2])
{
	out_real w2 = o->pos_w * o->pos_w, c2 = O(2.0) * o->pos_zeta * o->pos_w;
	out_real ax = w2 * O(-in->x) + c2 * -O(in->vx);
	out_real ay = w2 * O(-in->y) + c2 * -O(in->vy);
	tgt[0] = (float)clamp_o(-ay / o->g, -o->max_tilt, o->max_tilt);
	tgt[1] = (float)clamp_o(ax / o->g, -o->max_tilt, o->max_tilt);
}

/* PositionLoop::tilt_ref_track: the exact tilt of a wanted horizontal acceleration under a vertical gz, both clamped. */
out_real outer_exact_tilt(const outer_laws_t *o, out_real ax, out_real ay, out_real gz, out_real tilt[2])
{
	out_real roll = clamp_o(O_ASIN(-ay / O_SQRT(ax * ax + ay * ay + gz * gz)), -o->max_tilt, o->max_tilt);
	out_real pitch = clamp_o(O_ATAN2(ax, gz), -o->max_tilt, o->max_tilt);
	tilt[0] = roll;
	tilt[1] = pitch;
	return gz / (O_COS(roll) * O_COS(pitch));
}

out_real outer_collective_ff(const outer_laws_t *o, out_real n)
{
	return o->anchor_pwm * (O_SQRT(n / o->g) - O(1.0));
}

/* TrackLaw::command (PositionLoop::tilt_ref_track with az = 0, then collective_ff). */
static out_real track_tilt(const outer_laws_t *o, const outer_in_t *in, float tgt[2])
{
	out_real w2 = o->pos_w * o->pos_w, c2 = O(2.0) * o->pos_zeta * o->pos_w, tilt[2];
	out_real ax = (O(in->ff[0]) + w2 * O(in->e[0])) + c2 * O(in->ev[0]);
	out_real ay = (O(in->ff[1]) + w2 * O(in->e[1])) + c2 * O(in->ev[1]);
	out_real n = outer_exact_tilt(o, ax, ay, o->g, tilt);
	tgt[0] = (float)tilt[0];
	tgt[1] = (float)tilt[1];
	return outer_collective_ff(o, n);
}

out_real outer_command(const outer_laws_t *o, const outer_in_t *in, const float shaped[2], float tgt[2])
{
	out_real coll = outer_alt_pd(o, O(shaped[0]), O(shaped[1]));
	if (in->track) return coll + track_tilt(o, in, tgt);
	hold_tilt(o, in, tgt);
	return coll;
}
