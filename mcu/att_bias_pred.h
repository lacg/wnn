/* The Mahony-bias predictor (att_bias_pred.rs AttBiasPredictor, CTRL-46), f32. One definition for the WNN controller
 * (wnn_cascade.c) and the bias-compensated MPCOF row (outer_laws.h users). kp, ki, dt are the estimator's own. */
#ifndef ATT_BIAS_PRED_H
#define ATT_BIAS_PRED_H

/* ABP_GRAVITY: the nominal g the predictor scales the velocity difference by. */
#ifndef WNN_ABP_GRAVITY
#define WNN_ABP_GRAVITY 9.81f
#endif

/* eps/j = the linearised Mahony error dynamics (body x, y), v_prev = last horizontal velocity. */
typedef struct
{
	float eps[2], j[2], v_prev[2];
	int have_prev;
} wnn_abp_t;

/* rot_t_xy: body x, y of R^T (wx, wy, 0), q = (w, x, y, z). */
static inline void abp_rot_t_xy(const float q[4], float wx, float wy, float out[2])
{
	float w = q[0], x = q[1], y = q[2], z = q[3];
	float r00 = 1.0f - 2.0f * (y * y + z * z);
	float r01 = 2.0f * (x * y - w * z);
	float r10 = 2.0f * (x * y + w * z);
	float r11 = 1.0f - 2.0f * (x * x + z * z);
	out[0] = r00 * wx + r10 * wy;
	out[1] = r01 * wx + r11 * wy;
}

/* AttBiasPredictor::step(v_world, q_est) -> [abp_r, abp_p]. */
static inline void abp_step(wnn_abp_t *p, float kp, float ki, float dt, float vx, float vy, const float q[4], float out[2])
{
	float ux = 0.0f, uy = 0.0f, d[2];
	if (p->have_prev)
	{
		ux = (vx - p->v_prev[0]) / WNN_ABP_GRAVITY;
		uy = (vy - p->v_prev[1]) / WNN_ABP_GRAVITY;
	}
	p->v_prev[0] = vx;
	p->v_prev[1] = vy;
	p->have_prev = 1;
	abp_rot_t_xy(q, ux, uy, d);
	for (int a = 0; a < 2; a++)
	{
		float innov = d[a] - dt * p->eps[a];
		p->eps[a] += kp * innov + dt * p->j[a];
		p->j[a] += ki * innov;
	}
	out[0] = p->eps[1];
	out[1] = -p->eps[0];
}

#endif /* ATT_BIAS_PRED_H */
