/* The fair classical rivals of CTRL-204 as complete on-board controllers, per physical tick (CTRL-202): the C twins of
 * fair_pilot.rs / fair_outer.rs / geometric_att.rs for the PID cascade (the old gains plus the tilt correction, and the
 * tuned one) and the geometric controller over the firmware rate PID. The outer loop decides at 100 Hz, the attitude law
 * runs at 500 Hz, the altitude integrator and the attitude-bias predictor every tick.
 *
 * Handed in, not computed here (rival_rows.h's rule): the attitude (quaternion and roll / pitch / yaw), the position /
 * velocity measurement and the path (errors, feed-forward). Not included: the inner rate loop (wnn_ratefw.c).
 * -DOUTER_F32 runs what is f64 in Rust in f32. */
#ifndef FAIR_ROWS_H
#define FAIR_ROWS_H

#include "att_bias_pred.h"
#include "outer_laws.h"
#include "wnn_ratefw.h"

typedef enum { FAIR_PID, FAIR_GEOMETRIC } fair_kind_t;

/* One controller's numbers (frozen.py). The PID's att_* and yaw are factors on the firmware's gains, the geometric law's are
 * rad/s; rate_gain scales the inner rate loop, which the caller builds. */
typedef struct
{
	fair_kind_t kind;
	double z_omega, xy_omega, xy_zeta, xy_ki, rate_ff;
	double att, att_ki, yaw, rate_gain;
	uint32_t every;
} fair_gains_t;

typedef struct
{
	fair_kind_t kind;
	outer_laws_t outer;
	wnn_abp_t abp;
	float est_kp, est_ki, dt;
	uint32_t every, att_every, tick;
	/* fair_outer.rs */
	out_real w2, c2, ki, i_max, outer_dt, path_per_s, az_limit;
	out_real integral[2], path_tilt[2];
	/* The held decision: the path's body rate, the collective (pwm around hover), the rate setpoint. */
	out_real path_rate[3], coll;
	float shaped[2], tgt[2], sp[3];
	union
	{
		struct { wnn_pidch_t ax[3]; float dt; } pid;
		struct { out_real k[3], ki[3], integral[3], dt, n, r_d[3][3]; } geo;
	} att;
} fair_row_t;

/* The path's feed-forward one decision ago, read only on a flight's first decision. */
typedef struct
{
	outer_in_t in;
	out_real ff_before[2];
} fair_in_t;

/* outer = rival_model.h's rival_outer, att_gains its rival_att_gains, est the estimator's kp, ki; att_every = ticks per
 * attitude update, att_dt its period (s). */
void fair_row_init(fair_row_t *r, const fair_gains_t *g, const double outer[11], const double att_gains[12], const double est[2],
                   uint32_t att_every, double att_dt);
void fair_row_reset(fair_row_t *r);
/* One tick; 1 on an outer decision. The rate setpoint is sp (rad/s) and the collective coll. */
int fair_row_tick(fair_row_t *r, const float q[4], const float euler[3], const fair_in_t *in);

#endif /* FAIR_ROWS_H */
