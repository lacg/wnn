/* See rival_rows.h. */
#include "rival_rows.h"

#include <string.h>

static void outer_from(outer_laws_t *o, const double c[11])
{
	outer_init(o, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]);
}

void mpcof_row_init(mpcof_row_t *r, const double outer[11], const double est[2])
{
	memset(r, 0, sizeof *r);
	outer_from(&r->outer, outer);
	r->est_kp = (float)est[0];
	r->est_ki = (float)est[1];
	r->dt = (float)outer[10];
	mpcof_init(&r->mpc);
}

void mpcof_row_reset(mpcof_row_t *r)
{
	outer_reset(&r->outer);
	mpcof_reset(&r->mpc);
	memset(&r->abp, 0, sizeof r->abp);
	memset(r->tgt, 0, sizeof r->tgt);
	r->coll = 0;
}

int mpcof_row_tick(mpcof_row_t *r, const float gyro[3], const float applied_prev[4], const float q[4],
                   const mpc_real euler[3], const outer_in_t *in)
{
	float bias[2];
	alt_int_shape(&r->outer.alt_int, in->alt_err, in->vz, r->shaped);
	mpcof_observe(&r->mpc, gyro, applied_prev);
	abp_step(&r->abp, r->est_kp, r->est_ki, r->dt, in->vx, in->vy, q, bias);
	if (mpcof_due(&r->mpc))
	{
		r->coll = outer_command(&r->outer, in, r->shaped, r->tgt);
		r->tgt[0] += bias[0];
		r->tgt[1] += bias[1];
	}
	int due = mpcof_decide_euler_if_due(&r->mpc, euler, gyro, r->tgt);
	mpcof_shadow_step(&r->mpc, gyro);
	return due;
}

void pid_row_init(pid_row_t *r, const double outer[11], const double att_gains[12], uint32_t decimation, double dt_att)
{
	memset(r, 0, sizeof *r);
	outer_from(&r->outer, outer);
	for (int i = 0; i < 3; i++)
	{
		r->att[i].kp = (float)att_gains[i * 4];
		r->att[i].ki = (float)att_gains[i * 4 + 1];
		r->att[i].kd = (float)att_gains[i * 4 + 2];
		r->att[i].i_limit = (float)att_gains[i * 4 + 3];
	}
	r->decimation = decimation;
	r->dt_att = (float)dt_att;
	pid_row_reset(r);
}

void pid_row_reset(pid_row_t *r)
{
	outer_reset(&r->outer);
	for (int i = 0; i < 3; i++)
	{
		wnn_pidch_reset(&r->att[i]);
		r->sp[i] = 0.0f;
	}
	r->tick = 0;
}

void pid_row_tick(pid_row_t *r, const float euler[3], const outer_in_t *in)
{
	alt_int_shape(&r->outer.alt_int, in->alt_err, in->vz, r->shaped);
	r->coll = outer_command(&r->outer, in, r->shaped, r->tgt);
	if (r->tick % r->decimation == 0)
		for (int i = 0; i < 3; i++) r->sp[i] = wnn_pidch_update(&r->att[i], 0, r->dt_att, 0.0f, r->tgt[i], euler[i], i == 2);
	r->tick += 1u;
}
