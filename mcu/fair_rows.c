/* See fair_rows.h. Keep the Rust operation order; build with -ffp-contract=off. */
#include "fair_rows.h"

#include <math.h>
#include <string.h>

#ifdef OUTER_F32
#define F_SIN sinf
#define F_COS cosf
#define F_ABS fabsf
#else
#define F_SIN sin
#define F_COS cos
#define F_ABS fabs
#endif
#define O(x) ((out_real)(x))

/* fair_outer.rs I_ACCEL_MAX (m/s^2), fair_pilot.rs RATE_I_MAX (rad/s). */
#define I_ACCEL_MAX 2.0
#define RATE_I_MAX 1.05

static out_real within(out_real x, out_real m)
{
	return x < -m ? -m : x > m ? m : x;
}

/* NominalPlant::cascade: the firmware's attitude gains times the controller's factors. */
static void init_pid(fair_row_t *r, const fair_gains_t *g, const double att_gains[12], double att_dt)
{
	for (int i = 0; i < 3; i++)
	{
		wnn_pidch_t *p = &r->att.pid.ax[i];
		const double *a = &att_gains[4 * i];
		p->kp = (float)(a[0] * (i == 2 ? g->yaw : g->att));
		p->ki = (float)(a[1] * (i == 2 ? g->yaw : g->att_ki));
		p->kd = (float)(i == 2 ? a[2] * g->yaw : a[2]);
		p->i_limit = (float)a[3];
	}
	r->att.pid.dt = (float)att_dt;
}

/* fair_pilot.rs rate_gains. */
static void init_geometric(fair_row_t *r, const fair_gains_t *g, double dt)
{
	for (int i = 0; i < 3; i++)
	{
		double w = i == 2 ? g->yaw : g->att;
		r->att.geo.k[i] = O(w);
		r->att.geo.ki[i] = O(g->att_ki * w * w);
	}
	r->att.geo.dt = O((double)r->att_every * dt);
}

void fair_row_init(fair_row_t *r, const fair_gains_t *g, const double c[11], const double att_gains[12], const double est[2],
                   uint32_t att_every, double att_dt)
{
	double dt = c[10], ki = g->xy_ki * (g->xy_omega * g->xy_omega * g->xy_omega), outer_dt = (double)g->every * dt;
	double hover = sqrt(c[0] * c[1] / (4.0 * c[2]));
	memset(r, 0, sizeof *r);
	outer_init(&r->outer, c[0], c[1], c[2], g->z_omega, c[4], c[5], g->xy_omega, g->xy_zeta, c[8], c[9], dt);
	r->kind = g->kind;
	r->est_kp = (float)est[0];
	r->est_ki = (float)est[1];
	r->dt = (float)dt;
	r->every = g->every;
	r->att_every = att_every;
	r->w2 = O(g->xy_omega * g->xy_omega);
	r->c2 = O(2.0 * g->xy_zeta * g->xy_omega);
	r->ki = O(ki);
	r->i_max = ki > 0.0 ? O(I_ACCEL_MAX / ki) : O(0.0);
	r->outer_dt = O(outer_dt);
	r->path_per_s = O(g->rate_ff / outer_dt);
	r->az_limit = O(8.0 * c[2] * hover / c[0] * c[5]);
	if (g->kind == FAIR_PID) init_pid(r, g, att_gains, att_dt);
	else init_geometric(r, g, dt);
	fair_row_reset(r);
}

void fair_row_reset(fair_row_t *r)
{
	outer_reset(&r->outer);
	memset(&r->abp, 0, sizeof r->abp);
	memset(r->integral, 0, sizeof r->integral);
	memset(r->path_rate, 0, sizeof r->path_rate);
	memset(r->tgt, 0, sizeof r->tgt);
	memset(r->sp, 0, sizeof r->sp);
	r->coll = 0;
	r->tick = 0;
	if (r->kind == FAIR_PID)
		for (int i = 0; i < 3; i++) wnn_pidch_reset(&r->att.pid.ax[i]);
	else memset(r->att.geo.integral, 0, sizeof r->att.geo.integral);
}

/* FairOuter::path_rate: the path's own tilt against one decision ago, as a body rate (ZYX, yaw 0). */
static void path_rate(fair_row_t *r, const fair_in_t *in)
{
	const outer_laws_t *o = &r->outer;
	out_real now[2];
	if (r->tick == 0) outer_exact_tilt(o, in->ff_before[0], in->ff_before[1], o->g, r->path_tilt);
	outer_exact_tilt(o, in->in.ff[0], in->in.ff[1], o->g, now);
	out_real dr = (now[0] - r->path_tilt[0]) * r->path_per_s, dp = (now[1] - r->path_tilt[1]) * r->path_per_s;
	r->path_rate[0] = dr;
	r->path_rate[1] = dp * F_COS(now[0]);
	r->path_rate[2] = -dp * F_SIN(now[0]);
	r->path_tilt[0] = now[0];
	r->path_tilt[1] = now[1];
}

/* FairOuter::decide: the wanted tilt; returns the specific thrust. */
static out_real outer_decide(fair_row_t *r, const fair_in_t *f, out_real az, out_real tilt[2])
{
	const outer_in_t *in = &f->in;
	out_real e[2] = {in->track ? in->e[0] : -O(in->x), in->track ? in->e[1] : -O(in->y)};
	out_real ev[2] = {in->track ? in->ev[0] : -O(in->vx), in->track ? in->ev[1] : -O(in->vy)}, a[2];
	if (in->track && r->path_per_s != O(0.0)) path_rate(r, f);
	for (int i = 0; i < 2; i++)
	{
		out_real ff = in->track ? in->ff[i] : O(0.0);
		a[i] = ((ff + r->ki * r->integral[i]) + r->w2 * e[i]) + r->c2 * ev[i];
	}
	out_real n = outer_exact_tilt(&r->outer, a[0], a[1], r->outer.g + az, tilt);
	if (r->ki != O(0.0) && F_ABS(tilt[0]) < r->outer.max_tilt && F_ABS(tilt[1]) < r->outer.max_tilt)
		for (int i = 0; i < 2; i++) r->integral[i] = within(r->integral[i] + e[i] * r->outer_dt, r->i_max);
	return n;
}

static void decide_pid(fair_row_t *r, const fair_in_t *in)
{
	out_real tilt[2], n = outer_decide(r, in, O(0.0), tilt);
	r->coll = outer_alt_pd(&r->outer, O(r->shaped[0]), O(r->shaped[1])) + outer_collective_ff(&r->outer, n);
	r->tgt[0] = (float)tilt[0];
	r->tgt[1] = (float)tilt[1];
}

/* AttitudePidFirmwareRs::att_stage_step on the corrected target, plus the path's rate. */
static void attitude_pid(fair_row_t *r, const float euler[3], const float bias[2])
{
	const float tgt[3] = {r->tgt[0] + bias[0], r->tgt[1] + bias[1], 0.0f};
	for (int i = 0; i < 3; i++)
	{
		float sp = wnn_pidch_update(&r->att.pid.ax[i], 0, r->att.pid.dt, 0.0f, tgt[i], euler[i], i == 2);
		r->sp[i] = (float)(O(sp) + r->path_rate[i]);
	}
}

/* geometric_att.rs rot_zyx. */
static void rot_zyx(out_real roll, out_real pitch, out_real yaw, out_real m[3][3])
{
	out_real sr = F_SIN(roll), cr = F_COS(roll), sp = F_SIN(pitch), cp = F_COS(pitch), sy = F_SIN(yaw), cy = F_COS(yaw);
	m[0][0] = cy * cp;
	m[0][1] = cy * sp * sr - sy * cr;
	m[0][2] = cy * sp * cr + sy * sr;
	m[1][0] = sy * cp;
	m[1][1] = sy * sp * sr + cy * cr;
	m[1][2] = sy * sp * cr - cy * sr;
	m[2][0] = -sp;
	m[2][1] = cp * sr;
	m[2][2] = cp * cr;
}

/* The altitude law's acceleration is part of the thrust vector; R_d stays until the next decision. */
static void decide_geometric(fair_row_t *r, const fair_in_t *in)
{
	const outer_laws_t *o = &r->outer;
	out_real w = o->alt_w, tilt[2];
	out_real az = within(w * w * O(r->shaped[0]) - O(2.0) * o->alt_zeta * w * O(r->shaped[1]), r->az_limit);
	r->att.geo.n = outer_decide(r, in, az, tilt);
	rot_zyx(tilt[0], tilt[1], O(0.0), r->att.geo.r_d);
}

/* geometric_att.rs errors on Q = R_d^T R, then the rate setpoint; the thrust along the drone's own axis. */
static void attitude_geometric(fair_row_t *r, const float euler[3], const float bias[2])
{
	out_real m[3][3], q[3][3], along = 0;
	out_real (*d)[3] = r->att.geo.r_d;
	rot_zyx(O(euler[0] - bias[0]), O(euler[1] - bias[1]), O(euler[2]), m);
	for (int i = 0; i < 3; i++)
	{
		along += m[i][2] * d[i][2];
		for (int j = 0; j < 3; j++) q[i][j] = d[0][i] * m[0][j] + d[1][i] * m[1][j] + d[2][i] * m[2][j];
	}
	const out_real e[3] = {O(0.5) * (q[2][1] - q[1][2]), O(0.5) * (q[0][2] - q[2][0]), O(0.5) * (q[1][0] - q[0][1])};
	const out_real *w = r->path_rate;
	for (int i = 0; i < 3; i++)
	{
		out_real *s = &r->att.geo.integral[i], ff = q[0][i] * w[0] + q[1][i] * w[1] + q[2][i] * w[2];
		*s = within(*s + r->att.geo.ki[i] * e[i] * r->att.geo.dt, O(RATE_I_MAX));
		r->sp[i] = (float)(ff - r->att.geo.k[i] * e[i] - *s);
	}
	out_real n = r->att.geo.n * along;
	r->coll = outer_collective_ff(&r->outer, n > O(0.0) ? n : O(0.0));
}

int fair_row_tick(fair_row_t *r, const float q[4], const float euler[3], const fair_in_t *in)
{
	float bias[2];
	int due = r->tick % r->every == 0, pid = r->kind == FAIR_PID;
	alt_int_shape(&r->outer.alt_int, in->in.alt_err, in->in.vz, r->shaped);
	abp_step(&r->abp, r->est_kp, r->est_ki, r->dt, in->in.vx, in->in.vy, q, bias);
	if (due) (pid ? decide_pid : decide_geometric)(r, in);
	if (r->tick % r->att_every == 0) (pid ? attitude_pid : attitude_geometric)(r, euler, bias);
	r->tick += 1u;
	return due;
}
