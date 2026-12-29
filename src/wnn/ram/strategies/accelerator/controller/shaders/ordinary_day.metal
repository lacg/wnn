// CTRL-219: the ordinary day in the rollout kernel. Bit-for-bit twin of day_plant.rs and battery.rs (strict FP, the deterministic pow).
// d = this episode's record, DayPlant::flat():
//   0 thrust[4] | 4 torque[4] | 8 gain[4] | 12 lag[4] | 16 cog x,y | 18 drag x,y | 20 tilt rows[9] | 29 velocity[3] | 32 start attitude[4]
//   | 36 reset voltage (0 = no battery) | 37 battery constants[19] (Battery::flat)
// Compiled in ONLY under FC_DAY(22): every other pipeline is the earlier one.
constant bool FC_DAY [[function_constant(22)]];
constant bool DAY = is_function_constant_defined(FC_DAY) ? FC_DAY : false;
#define DAY_FLOATS 56u

struct DayState
{
	float w[4];
	float q, v, vc;
	float z[4];
	uint tick;
	bool flying;
};

inline void day_start(device const float *d, thread DayState &s)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	device const float *b = d + 37;
	float v = d[36] > 0.0f ? d[36] : 4.2f;
	s.q = precise::divide(b[0] - v, b[3]);
	s.v = v;
	s.vc = v;
	s.tick = 0u;
	s.flying = false;
	for (uint m = 0u; m < 4u; m++)
	{
		s.w[m] = 0.0f;
		s.z[m] = 0.0f;
	}
}

// Battery::update, Eqs. (6)-(7).
inline void day_battery_update(device const float *b, thread DayState &s, thread const float *u, thread const float *w)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float load = 0.0f;
	float rotor = 0.0f;
	for (uint m = 0u; m < 4u; m++)
	{
		load += u[m] * precise::sqrt(precise::sqrt(u[m]));
		float x = w[m] * b[18];
		rotor += x * x;
	}
	float sq = load * load;
	s.q += b[12] * load;
	float in_[4] = {load, rotor, load, sq};
	for (uint j = 0u; j < 4u; j++)
		s.z[j] = b[8 + j] * s.z[j] + (1.0f - b[8 + j]) * in_[j];
	float v = b[0] - b[3] * s.q - b[4] * s.z[0] - b[5] * s.z[1] - b[6] * s.z[2] - b[7] * max(sq - s.z[3], 0.0f);
	s.v = clamp(v, b[1], b[2]);
}

// Battery::step.
inline void day_battery_step(device const float *b, thread DayState &s, thread const float *cmd, thread float *out)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float u[4];
	float top = 0.0f;
	for (uint m = 0u; m < 4u; m++)
	{
		u[m] = precise::divide(b[15] * wnn_det_pow(cmd[m], b[16]), s.vc);
		top = max(top, u[m]);
	}
	float excess = max(top - 1.0f, 0.0f);
	for (uint m = 0u; m < 4u; m++)
		u[m] = clamp(u[m] - excess, 0.0f, 1.0f);
	if (s.tick == 0u)
	{
		float w[4];
		for (uint m = 0u; m < 4u; m++)
			w[m] = s.flying ? s.w[m] : cmd[m];
		day_battery_update(b, s, u, w);
	}
	s.tick = (s.tick + 1u == (uint)b[14]) ? 0u : s.tick + 1u;
	for (uint m = 0u; m < 4u; m++)
		out[m] = wnn_det_pow(precise::divide(u[m] * s.v, b[15]), b[17]);
	s.vc = b[13] * s.vc + (1.0f - b[13]) * s.v;
}

// DayState::actuate: `pwm` in = the clamped command, out = the rotor speeds. lag_dn = lag_up when the lag is symmetric.
inline void day_actuate(device const float *d, thread DayState &s, thread float *pwm, float lag_up, float lag_dn, float dt)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float target[4] = {pwm[0], pwm[1], pwm[2], pwm[3]};
	if (d[36] > 0.0f)
		day_battery_step(d + 37, s, pwm, target);
	for (uint m = 0u; m < 4u; m++)
		target[m] = target[m] * d[8 + m];
	for (uint m = 0u; m < 4u; m++)
	{
		if (lag_up <= 0.0f || !s.flying)
			s.w[m] = target[m];
		if (lag_up > 0.0f)
		{
			float t = (target[m] > s.w[m]) ? lag_up : lag_dn;
			float a = precise::divide(4.0f * dt, max(t * d[12 + m], 4.0f * dt));
			s.w[m] += a * (target[m] - s.w[m]);
		}
		pwm[m] = s.w[m];
	}
	s.flying = true;
}

// AttitudeSim::day_forces: per motor (thrust, reaction torque / k_drag), the wear of the call in both.
inline void day_forces(device const float *d, thread const float *pwm, thread const float *asym, float k_thrust, thread float *f, thread float *r)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	for (uint m = 0u; m < 4u; m++)
	{
		float t = k_thrust * asym[m] * pwm[m] * pwm[m];
		f[m] = t * d[m];
		r[m] = t * d[4 + m];
	}
}

// AttitudeSim::day_torque.
inline float3 day_torque(device const float *d, thread const float *f, thread const float *r, float arm, float k_drag)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	float total = f[0] + f[1] + f[2] + f[3];
	return float3(arm * (-f[1] + f[3]) - d[17] * total, arm * (-f[0] + f[2]) + d[16] * total, k_drag * (r[0] - r[1] + r[2] - r[3]));
}

// DayPlant::measured_force.
inline float3 day_measured_force(device const float *d, float3 a)
{
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
	device const float *t = d + 20;
	return float3(t[0] * a.x + t[1] * a.y + t[2] * a.z, t[3] * a.x + t[4] * a.y + t[5] * a.z, t[6] * a.x + t[7] * a.y + t[8] * a.z);
}
