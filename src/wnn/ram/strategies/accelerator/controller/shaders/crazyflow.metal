// =============================================================================
// crazyflow.metal — CTRL-175 (ABI 116): Crazyflow 0.4.0's cf21B_500 plant and Mellinger body-rate loop,
// the op-for-op f32 twin of controller/cf_plant.rs, cf_rate_loop.rs and x_remix.rs (read those for the
// physics and the sources). Compiled in front of controller_rollout.metal, strict FP like the rest of the
// file set; used only when FC_XPLANT(20) selects a Crazyflow plant. The numbers come from the host:
// N = CfNominal::flat, E = CfEpisode::flat, both in buffer 30's tail.
// =============================================================================
#pragma METAL fp contract(off)

// CfNominal::flat indices (cf_nominal.rs).
constant uint CFN_ARM = 0u, CFN_PROP_J = 1u, CFN_DRAG = 2u, CFN_RPM_MAX = 5u, CFN_CURVE = 6u;
constant uint CFN_T_MIN = 9u, CFN_T_MAX = 10u, CFN_T2T = 11u, CFN_PWM_MAX = 12u, CFN_TQ_MAX = 13u;
constant uint CFN_KR = 14u, CFN_KW = 17u, CFN_KI = 20u, CFN_KD = 23u, CFN_INT_MAX = 26u;
constant uint CFN_K_THRUST = 29u, CFN_ARM_PLUS = 30u, CFN_K_DRAG = 31u, CFN_ARM_X = 32u;
constant uint CFN_G = 33u, CFN_DT = 34u, CFN_RPM_RAD = 35u, CFN_Z_OFF = 36u, CFN_RATE_DT = 37u, CFN_RATE_EVERY = 38u;
// CfEpisode::flat indices (cf_episode.rs).
constant uint CFE_MASS = 0u, CFE_J = 1u, CFE_JINV = 4u, CFE_THRUST = 7u, CFE_TORQUE = 19u, CFE_ROTOR = 31u, CFE_PWM_MIN = 35u;

struct CfState
{
	float q[4]; // (x, y, z, w) body→world
	float w[3];
	float p[3]; // world, lifted by CFN_Z_OFF
	float v[3];
	float r[4]; // rpm
	float sf[3];
	bool seeded;
};

struct CfRate
{
	float prev_sp[3];
	float prev_w[3];
	float integ[3];
	uint age; // physics steps since the last 500 Hz tick (0 = tick now)
	float held[4]; // rpm
};

inline float cf_clip(float v, float lo, float hi)
{
	float a = v < lo ? lo : v;
	return a > hi ? hi : a;
}

inline void cf_cross(thread const float *a, thread const float *b, thread float *o)
{
	o[0] = a[1] * b[2] - a[2] * b[1];
	o[1] = a[2] * b[0] - a[0] * b[2];
	o[2] = a[0] * b[1] - a[1] * b[0];
}

inline void cf_normalize(thread const float *q, thread float *o)
{
	float n = precise::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
	for (uint i = 0u; i < 4u; i++)
		o[i] = q[i] / n;
}

inline void cf_as_matrix(thread const float *q, thread float *m)
{
	float x = q[0], y = q[1], z = q[2], w = q[3];
	float x2 = x * x, y2 = y * y, z2 = z * z, w2 = w * w;
	float xy = x * y, zw = z * w, xz = x * z, yw = y * w, yz = y * z, xw = x * w;
	m[0] = x2 - y2 - z2 + w2;
	m[1] = 2.0f * (xy - zw);
	m[2] = 2.0f * (xz + yw);
	m[3] = 2.0f * (xy + zw);
	m[4] = -x2 + y2 - z2 + w2;
	m[5] = 2.0f * (yz - xw);
	m[6] = 2.0f * (xz - yw);
	m[7] = 2.0f * (yz + xw);
	m[8] = -x2 - y2 + z2 + w2;
}

inline void cf_mul(thread const float *m, thread const float *v, thread float *o)
{
	for (uint i = 0u; i < 3u; i++)
		o[i] = m[i * 3u] * v[0] + m[i * 3u + 1u] * v[1] + m[i * 3u + 2u] * v[2];
}

inline void cf_mul_t(thread const float *m, thread const float *v, thread float *o)
{
	for (uint i = 0u; i < 3u; i++)
		o[i] = m[i] * v[0] + m[3u + i] * v[1] + m[6u + i] * v[2];
}

inline void cf_compose(thread const float *p, thread const float *q, thread float *o)
{
	float c[3];
	cf_cross(p, q, c);
	o[0] = p[3] * q[0] + q[3] * p[0] + c[0];
	o[1] = p[3] * q[1] + q[3] * p[1] + c[1];
	o[2] = p[3] * q[2] + q[3] * p[2] + c[2];
	o[3] = p[3] * q[3] - p[0] * q[0] - p[1] * q[1] - p[2] * q[2];
}

inline void cf_from_rotvec(thread const float *v, thread float *o)
{
	float a = precise::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	float a2 = a * a;
	float s = (a <= 1e-3f) ? (0.5f - a2 / 48.0f + a2 * a2 / 3840.0f) : (wnn_det_sin(a / 2.0f) / a);
	for (uint i = 0u; i < 3u; i++)
		o[i] = s * v[i];
	o[3] = wnn_det_cos(a / 2.0f);
}

inline void cf_quat_rotate(thread const float *q, thread const float *v, thread float *o)
{
	float t[3], c[3];
	cf_cross(q, v, t);
	for (uint a = 0u; a < 3u; a++)
		t[a] = 2.0f * t[a];
	cf_cross(q, t, c);
	for (uint a = 0u; a < 3u; a++)
		o[a] = v[a] + q[3] * t[a] + c[a];
}

inline float cf_poly(float k0, float k1, float k2, float r)
{
	return k0 + k1 * r + k2 * (r * r);
}

/// x_remix.rs remix_one: OUR '+' pwm → the X motors' pwm of the same wrench.
inline void cf_remix(device const float *N, thread const float *pwm, thread float *x)
{
	float k = N[CFN_K_THRUST], l = N[CFN_ARM_PLUS], kd = N[CFN_K_DRAG], ax = N[CFN_ARM_X];
	float t[4];
	for (uint m = 0u; m < 4u; m++)
	{
		float p = cf_clip(pwm[m], 0.0f, 1.0f);
		t[m] = k * p * p;
	}
	float f = t[0] + t[1] + t[2] + t[3];
	float rx = (l * (-t[1] + t[3])) / (4.0f * ax);
	float ry = (l * (-t[0] + t[2])) / (4.0f * ax);
	float rz = (kd * (t[0] - t[1] + t[2] - t[3])) / (4.0f * kd);
	float o[4] = {f / 4.0f - rx - ry - rz, f / 4.0f - rx + ry + rz, f / 4.0f + rx + ry - rz, f / 4.0f + rx - ry + rz};
	for (uint m = 0u; m < 4u; m++)
	{
		float s = precise::sqrt((o[m] < 0.0f ? 0.0f : o[m]) / k);
		x[m] = s > 1.0f ? 1.0f : s;
	}
}

/// CfPlant::derivatives + integrate + floor + specific_force (CfPlant::advance).
inline void cf_advance(device const float *N, device const float *E, thread CfState &s, thread const float *seed, thread const float *cmd_in, thread const float *dist_body)
{
	if (!s.seeded)
	{
		for (uint m = 0u; m < 4u; m++)
			s.r[m] = seed[m];
		s.seeded = true;
	}
	float dt = N[CFN_DT], mass = E[CFE_MASS];
	float dist_w[3], qn[4], M[9];
	cf_quat_rotate(s.q, dist_body, dist_w);
	cf_normalize(s.q, qn);
	cf_as_matrix(qn, M);
	float f[4], tq[4], dr[4], h[4], dh[4], a[4];
	for (uint m = 0u; m < 4u; m++)
	{
		float c = cf_clip(cmd_in[m], 0.0f, N[CFN_RPM_MAX]), r = s.r[m];
		uint k = CFE_ROTOR + ((c > r) ? 0u : 2u), kf = CFE_THRUST + 3u * m, kt = CFE_TORQUE + 3u * m;
		dr[m] = E[k] * (c - r) + E[k + 1u] * (c * c - r * r);
		f[m] = cf_poly(E[kf], E[kf + 1u], E[kf + 2u], r);
		tq[m] = cf_poly(E[kt], E[kt + 1u], E[kt + 2u], r);
		a[m] = f[m] * N[CFN_ARM];
		h[m] = N[CFN_PROP_J] * (r * N[CFN_RPM_RAD]);
		dh[m] = N[CFN_PROP_J] * (dr[m] * N[CFN_RPM_RAD]);
	}
	// linear
	float total = f[0] + f[1] + f[2] + f[3];
	float vb[3], db[3], drag[3], dv[3];
	cf_mul_t(M, s.v, vb);
	for (uint i = 0u; i < 3u; i++)
		db[i] = N[CFN_DRAG + i] * vb[i];
	cf_mul(M, db, drag);
	float grav[3] = {0.0f, 0.0f, -N[CFN_G] * mass};
	for (uint i = 0u; i < 3u; i++)
		dv[i] = (M[i * 3u + 2u] * total + grav[i] + drag[i]) / mass;
	// angular
	float mom = -h[0] + h[1] - h[2] + h[3];
	float dmom = -dh[0] + dh[1] - dh[2] + dh[3];
	float dt_b[3], jw[3], g[3], tau[3], dw[3];
	cf_mul_t(M, dist_w, dt_b);
	for (uint i = 0u; i < 3u; i++)
		jw[i] = E[CFE_J + i] * s.w[i];
	cf_cross(s.w, jw, g);
	tau[0] = (-a[0] - a[1] + a[2] + a[3]) + s.w[1] * mom + dt_b[0] - g[0];
	tau[1] = (-a[0] + a[1] + a[2] - a[3]) + -s.w[0] * mom + dt_b[1] - g[1];
	tau[2] = (-tq[0] + tq[1] - tq[2] + tq[3]) + dmom + dt_b[2] - g[2];
	for (uint i = 0u; i < 3u; i++)
		dw[i] = E[CFE_JINV + i] * tau[i];
	// explicit Euler, every term from the old state
	float v0[3] = {s.v[0], s.v[1], s.v[2]};
	float rot[3], dq[4], qc[4];
	for (uint i = 0u; i < 3u; i++)
		rot[i] = ((fabs(s.w[i]) < 1.17549435e-38f) ? 0.0f : s.w[i]) * dt;
	cf_from_rotvec(rot, dq);
	cf_compose(qn, dq, qc);
	cf_normalize(qc, s.q);
	for (uint i = 0u; i < 3u; i++)
	{
		s.p[i] = s.p[i] + s.v[i] * dt;
		s.v[i] = s.v[i] + dv[i] * dt;
		s.w[i] = s.w[i] + dw[i] * dt;
	}
	for (uint m = 0u; m < 4u; m++)
		s.r[m] = s.r[m] + dr[m] * dt;
	if (s.p[2] < -0.001f)
	{
		s.p[2] = -0.001f;
		s.v[0] = 0.0f;
		s.v[1] = 0.0f;
		s.v[2] = 0.0f;
	}
	// specific force, BODY
	float acc[3] = {(s.v[0] - v0[0]) / dt, (s.v[1] - v0[1]) / dt, (s.v[2] - v0[2]) / dt + N[CFN_G]};
	float qi[4] = {-s.q[0], -s.q[1], -s.q[2], s.q[3]};
	cf_quat_rotate(qi, acc, s.sf);
}

/// CfPlant::step_rotor.
inline void cf_step_rotor(device const float *N, device const float *E, thread CfState &s, thread const float *pwm, thread const float *dist_body)
{
	float x[4];
	cf_remix(N, pwm, x);
	for (uint m = 0u; m < 4u; m++)
		x[m] = (x[m] < E[CFE_PWM_MIN] ? E[CFE_PWM_MIN] : x[m]) * N[CFN_RPM_MAX];
	cf_advance(N, E, s, x, x, dist_body);
}

/// cf_rate_loop.rs mix.
inline void cf_mix(float a, float b, float c, thread float *o)
{
	o[0] = -a - b - c;
	o[1] = -a + b + c;
	o[2] = a + b - c;
	o[3] = a - b + c;
}

/// cf_rate_loop.rs yaw_xyz.
inline float cf_yaw_xyz(thread const float *q)
{
	float a = q[3] - q[1], b = q[0] + q[2], c = q[1] + q[3], d = q[2] - q[0];
	float pitch2 = 2.0f * wnn_det_atan2(precise::sqrt(c * c + d * d), precise::sqrt(a * a + b * b));
	if (fabs(pitch2) <= 1e-7f || fabs(pitch2 - 3.1415927f) <= 1e-7f)
		return 0.0f;
	float s = wnn_det_atan2(b, a) + wnn_det_atan2(d, c);
	float u = s + 3.1415927f;
	return (u - 6.2831855f * floor(u / 6.2831855f)) - 3.1415927f;
}

/// cf_rate_loop.rs attitude_error.
inline void cf_attitude_error(thread const float *q, thread float *e)
{
	float u[4], c[4], m[9];
	cf_normalize(q, u);
	float h = cf_yaw_xyz(u) / 2.0f;
	float d[4] = {0.0f, 0.0f, -wnn_det_sin(h), wnn_det_cos(h)};
	cf_compose(d, u, c);
	cf_as_matrix(c, m);
	e[0] = m[7] - m[5];
	e[1] = m[2] - m[6];
	e[2] = m[3] - m[1];
}

/// CfRateLoop::torque_pwm.
inline void cf_torque_pwm(device const float *N, bool leveller, thread const CfState &s, thread CfRate &c, thread const float *sp, thread float *t)
{
	float e[3] = {0.0f, 0.0f, 0.0f};
	if (leveller)
		cf_attitude_error(s.q, e);
	for (uint a = 0u; a < 3u; a++)
	{
		float d = (a == 2u) ? 0.0f : (((sp[a] - c.prev_sp[a]) - (s.w[a] - c.prev_w[a])) / N[CFN_RATE_DT]);
		float u = N[CFN_KW + a] * (sp[a] - s.w[a]);
		if (leveller)
		{
			c.integ[a] = cf_clip(c.integ[a] - e[a] * N[CFN_RATE_DT], -N[CFN_INT_MAX + a], N[CFN_INT_MAX + a]);
			u = -N[CFN_KR + a] * e[a] + u + N[CFN_KI + a] * c.integ[a];
		}
		t[a] = cf_clip(u + N[CFN_KD + a] * d, -N[CFN_TQ_MAX], N[CFN_TQ_MAX]);
	}
	for (uint a = 0u; a < 3u; a++)
	{
		c.prev_sp[a] = sp[a];
		c.prev_w[a] = s.w[a];
	}
}

/// cf_rate_loop.rs rotor_command.
inline void cf_rotor_command(device const float *N, thread const float *f, thread float *rpm)
{
	float tx = (-f[0] - f[1] + f[2] + f[3]) * N[CFN_ARM];
	float ty = (-f[0] + f[1] + f[2] - f[3]) * N[CFN_ARM];
	float tz = (-f[0] + f[1] - f[2] + f[3]) * N[CFN_T2T];
	float total = f[0] + f[1] + f[2] + f[3];
	float m[4];
	cf_mix(tx * (1.0f / N[CFN_ARM]), ty * (1.0f / N[CFN_ARM]), tz * (1.0f / N[CFN_T2T]), m);
	for (uint j = 0u; j < 4u; j++)
	{
		float v = (m[j] + total) / 4.0f;
		m[j] = v < N[CFN_T_MIN] ? 0.0f : v;
	}
	float top = m[0];
	for (uint j = 1u; j < 4u; j++)
		top = m[j] > top ? m[j] : top;
	float over = (top - N[CFN_T_MAX] > 0.0f) ? (top - N[CFN_T_MAX]) : 0.0f;
	float c = N[CFN_CURVE], b = N[CFN_CURVE + 1u], a = N[CFN_CURVE + 2u];
	for (uint j = 0u; j < 4u; j++)
	{
		float v = (m[j] - over < 0.0f) ? 0.0f : (m[j] - over);
		rpm[j] = (-b + precise::sqrt(b * b - 4.0f * a * (c - v))) / (2.0f * a);
	}
}

/// CfRateLoop::tick: the rotor command (c.held) for body rates sp[0..3] and the collective thrust (N).
inline void cf_rate_tick(device const float *N, bool leveller, thread const CfState &s, thread CfRate &c, thread const float *sp, float thrust)
{
	float t[3], m[4], f[4];
	cf_torque_pwm(N, leveller, s, c, sp, t);
	if (!(thrust > 0.0f))
		for (uint a = 0u; a < 3u; a++)
		{
			t[a] = 0.0f;
			c.integ[a] = 0.0f;
		}
	float base = thrust / 4.0f / N[CFN_T_MAX] * N[CFN_PWM_MAX];
	cf_mix(t[0] / 2.0f, t[1] / 2.0f, t[2], m);
	for (uint j = 0u; j < 4u; j++)
		f[j] = (base + m[j]) / N[CFN_PWM_MAX] * N[CFN_T_MAX];
	cf_rotor_command(N, f, c.held);
}

/// CfPlant::step_rate: sp = [p, q, r (rad/s), collective pwm] after the latency.
inline void cf_step_rate(device const float *N, device const float *E, bool leveller, thread CfState &s, thread CfRate &c, thread const float *sp, thread const float *dist_body)
{
	float rpm = cf_clip(sp[3], E[CFE_PWM_MIN], 1.0f) * N[CFN_RPM_MAX];
	float thrust = 4.0f * cf_poly(N[CFN_CURVE], N[CFN_CURVE + 1u], N[CFN_CURVE + 2u], rpm);
	if (c.age == 0u)
		cf_rate_tick(N, leveller, s, c, sp, thrust);
	c.age = (c.age + 1u) % uint(N[CFN_RATE_EVERY]);
	float seed[4] = {rpm, rpm, rpm, rpm};
	cf_advance(N, E, s, seed, c.held, dist_body);
}
