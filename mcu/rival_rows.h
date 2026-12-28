/* The tables' two classical rows as complete on-board controllers, per physical tick (CTRL-202): the C twins of
 * rival_pilot.rs RivalPilot::decide for the tuned MPCOF row (bias-compensated, offset-free MPC over the firmware rate
 * loop, one decision per 10 ms) and the firmware PID row (attitude stage at 500 Hz over the same rate loop).
 *
 * Handed in, not computed here: the attitude (quaternion and roll / pitch / yaw), the position / velocity measurement
 * and the reference rows. Not included: the inner rate loop itself (wnn_ratefw.c), common to every controller. */
#ifndef RIVAL_ROWS_H
#define RIVAL_ROWS_H

#include "att_bias_pred.h"
#include "mpcof_cascade.h"
#include "outer_laws.h"
#include "wnn_ratefw.h"

/* rival_model.h `outer` / `est` order: outer_init's arguments; the estimator's kp, ki. */
typedef struct
{
	outer_laws_t outer;
	wnn_abp_t abp;
	mpcof_t mpc;
	float est_kp, est_ki, dt;
	out_real coll;            /* the held collective deviation (pwm) */
	float shaped[2], tgt[3];  /* this tick's altitude input; the last decision's attitude target */
} mpcof_row_t;

void mpcof_row_init(mpcof_row_t *r, const double outer[11], const double est[2]);
void mpcof_row_reset(mpcof_row_t *r);
/* One tick; 1 on a decision. The setpoint is mpc.held[3] (rad/s) and coll. applied_prev = the motor command of the
 * last tick; euler is read on decision ticks only. */
int mpcof_row_tick(mpcof_row_t *r, const float gyro[3], const float applied_prev[4], const float q[4],
                   const mpc_real euler[3], const outer_in_t *in);

typedef struct
{
	outer_laws_t outer;
	wnn_pidch_t att[3];       /* AttStageFw */
	float dt_att;
	uint32_t decimation, tick;
	float sp[3];              /* the rate setpoint, held between attitude updates */
	out_real coll;
	float shaped[2], tgt[3];
} pid_row_t;

/* att_gains: [roll, pitch, yaw] x [kp, ki, kd, i_limit] (SI); decimation = ticks per attitude update. */
void pid_row_init(pid_row_t *r, const double outer[11], const double att_gains[12], uint32_t decimation, double dt_att);
void pid_row_reset(pid_row_t *r);
/* One tick: the outer loops every tick (as flown), the attitude stage on its own 500 Hz ticks. */
void pid_row_tick(pid_row_t *r, const float euler[3], const outer_in_t *in);

#endif /* RIVAL_ROWS_H */
