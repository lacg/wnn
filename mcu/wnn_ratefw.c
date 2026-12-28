/* See wnn_ratefw.h. Keep the Rust operation order (pid_firmware.rs). */
#include "wnn_ratefw.h"
#include "det_math.h"

#include <math.h>
#include <string.h>

/* std::f64::consts::PI (math.h M_PI is not ISO C). */
#define WNN_PI 3.14159265358979323846264338327950288

/* pid_firmware.rs clamp(). */
static float clamp_f(float v, float lo, float hi)
{
	if (v < lo) return lo;
	if (v > hi) return hi;
	return v;
}

/* Lpf2p::new(sample_freq, cutoff). */
static void lpf2p_init(wnn_lpf2p_t *f, double sample_freq, double cutoff)
{
	double fr = sample_freq / cutoff;
	double ohm = tan(WNN_PI / fr);
	double cos45 = cos(WNN_PI / 4.0);
	double c = 1.0 + 2.0 * cos45 * ohm + ohm * ohm;
	double b0 = ohm * ohm / c;   /* designed in f64, rounded once */
	f->b0 = (float)b0;
	f->b1 = (float)(2.0 * b0);
	f->b2 = (float)b0;
	f->a1 = (float)(2.0 * (ohm * ohm - 1.0) / c);
	f->a2 = (float)((1.0 - 2.0 * cos45 * ohm + ohm * ohm) / c);
	f->d1 = f->d2 = 0.0f;
}

/* Lpf2p::apply. */
static float lpf2p_apply(wnn_lpf2p_t *f, float sample)
{
	float d0 = sample - f->d1 * f->a1 - f->d2 * f->a2;
	if (!isfinite(d0)) d0 = sample;
	float out = d0 * f->b0 + f->d1 * f->b1 + f->d2 * f->b2;
	f->d2 = f->d1;
	f->d1 = d0;
	return out;
}

/* pid_firmware.rs wrap_pi. */
static float wrap_pi(float a)
{
	while (a > DET_PI_F) a -= 2.0f * DET_PI_F;
	while (a <= -DET_PI_F) a += 2.0f * DET_PI_F;
	return a;
}

float wnn_pidch_update(wnn_pidch_t *p, int has_filt, float dt, float out_limit, float setpoint, float measured, int wrap)
{
	float error = setpoint - measured;
	if (wrap) error = wrap_pi(error);
	p->last_err = error;
	p->integ += error * dt;
	if (p->i_limit != 0.0f) p->integ = clamp_f(p->integ, -p->i_limit, p->i_limit);
	float deriv = p->first ? 0.0f : -(measured - p->prev_measured) / dt;
	if (has_filt) deriv = lpf2p_apply(&p->filt, deriv);
	p->prev_measured = measured;
	p->first = 0;
	float out = p->kp * error + p->ki * p->integ + p->kd * deriv;
	return (out_limit != 0.0f) ? clamp_f(out, -out_limit, out_limit) : out;
}

void wnn_pidch_reset(wnn_pidch_t *p)
{
	p->integ = 0.0f;
	p->last_err = 0.0f;
	p->prev_measured = 0.0f;
	p->first = 1;
	p->filt.d1 = p->filt.d2 = 0.0f;
}

static void set_gains(wnn_pidch_t *p, const double g[4])
{
	p->kp = (float)g[0];
	p->ki = (float)g[1];
	p->kd = (float)g[2];
	p->i_limit = (float)g[3];
}

void wnn_ratefw_init(wnn_ratefw_t *r, const double gains[12], double out_limit_n,
                     double hover_n, double k_thrust, uint32_t main_loop_hz,
                     double attitude_hz, double lpf_hz)
{
	uint32_t att_hz = (uint32_t)attitude_hz;   /* Rust: attitude_hz as u32 */
	memset(r, 0, sizeof *r);
	r->dt = (float)(1.0 / (double)att_hz);
	r->has_filt = lpf_hz > 0.0;
	for (int i = 0; i < 3; i++)
	{
		wnn_pidch_t *p = &r->ax[i];
		set_gains(p, &gains[i * 4]);
		if (r->has_filt) lpf2p_init(&p->filt, (double)att_hz, lpf_hz);
	}
	r->out_limit = (float)out_limit_n;
	r->hover_n = (float)hover_n;
	r->k_thrust = (float)k_thrust;
	r->decimation = (main_loop_hz / att_hz) > 1u ? (main_loop_hz / att_hz) : 1u;
	wnn_ratefw_reset(r);
}

void wnn_ratefw_init_coeffs(wnn_ratefw_t *r, const double gains[12], double out_limit_n,
                            double dt_rate, uint32_t decimation, const double *lpf)
{
	memset(r, 0, sizeof *r);
	r->dt = (float)dt_rate;
	r->has_filt = (lpf != 0);
	for (int i = 0; i < 3; i++)
	{
		wnn_pidch_t *p = &r->ax[i];
		set_gains(p, &gains[i * 4]);
		if (!lpf) continue;
		p->filt.b0 = (float)lpf[0]; p->filt.b1 = (float)lpf[1]; p->filt.b2 = (float)lpf[2];
		p->filt.a1 = (float)lpf[3]; p->filt.a2 = (float)lpf[4];
	}
	r->out_limit = (float)out_limit_n;
	r->decimation = decimation > 1u ? decimation : 1u;
	wnn_ratefw_reset(r);
}

void wnn_ratefw_reset(wnn_ratefw_t *r)
{
	for (int i = 0; i < 3; i++)
	{
		wnn_pidch_reset(&r->ax[i]);
		r->held[i] = 0.0f;
	}
	r->tick = 0;
}

float wnn_ratefw_hover_pwm(const wnn_ratefw_t *r)
{
	return sqrtf(clamp_f(r->hover_n, 0.0f, r->k_thrust) / r->k_thrust);
}

void wnn_ratefw_set_anchor(wnn_ratefw_t *r, float anchor_pwm)
{
	r->transport = clamp_f(anchor_pwm, 0.0f, 1.0f) - wnn_ratefw_hover_pwm(r);
}

void wnn_ratefw_integ(const wnn_ratefw_t *r, double out[3])
{
	for (int i = 0; i < 3; i++) out[i] = r->ax[i].integ;
}

void wnn_ratefw_err(const wnn_ratefw_t *r, double out[3])
{
	for (int i = 0; i < 3; i++) out[i] = r->ax[i].last_err;
}

/* RateStageFw::mix: per-axis force (N) -> '+' mixer -> pwm. */
static void ratefw_mix(const wnn_ratefw_t *r, float pwm[4])
{
	float ro = r->held[0] * 0.5f, pi = r->held[1] * 0.5f, ya = r->held[2];
	float h = r->hover_n, kt = r->k_thrust;
	float t[4] = {h - pi + ya, h - ro - ya, h + pi + ya, h + ro - ya};
	for (int i = 0; i < 4; i++) pwm[i] = sqrtf(clamp_f(t[i], 0.0f, kt) / kt);
}

void wnn_ratefw_update(wnn_ratefw_t *r, const float sp[3], const float gyro[3])
{
	if (r->tick % r->decimation == 0)
		for (int i = 0; i < 3; i++)
			r->held[i] = wnn_pidch_update(&r->ax[i], r->has_filt, r->dt, r->out_limit, sp[i], gyro[i], 0);
	r->tick += 1u;
}

void wnn_ratefw_step(wnn_ratefw_t *r, const float sp[3], const float gyro[3], float coll_dev, float pwm[4])
{
	wnn_ratefw_update(r, sp, gyro);
	ratefw_mix(r, pwm);
	if (coll_dev == 0.0f) return;
	for (int i = 0; i < 4; i++) pwm[i] = clamp_f(pwm[i] + coll_dev, 0.0f, 1.0f);
}

void wnn_ratefw_fly(wnn_ratefw_t *r, const float sp[4], const float gyro[3], float pwm[4])
{
	wnn_ratefw_step(r, &sp[1], gyro, r->transport + sp[0], pwm);
}
