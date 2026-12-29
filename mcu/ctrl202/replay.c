/* CTRL-202: replay recorded flight ticks (tick_rec.rs, packed by pack_ticks.py) through a C controller and compare every
 * tick with what the Rust controller commanded in the flight.
 *
 *   -DREPLAY_WNN    wnn_cascade.c on a model header: features (decision ticks), fired cells, setpoint, motor command
 *   -DREPLAY_MPCOF  rival_rows.c, the tuned MPCOF row: altitude input, attitude target, setpoint, collective, motors
 *   -DREPLAY_PID    rival_rows.c, the old PID row: altitude input, attitude target, motors
 *   -DREPLAY_FAIR=fair_pidabp (fair_model.h)  fair_rows.c, a CTRL-204 rival: altitude input, target, rate setpoint and
 *                   collective, motors
 *
 * One marked region per tick = everything the controller is charged for (docs/ctrl202_203_chip_cost.md). Outside it, for
 * every controller: the attitude (estimator, Euler angles, heading), the reference rows, the inner rate loop, the checks.
 * -DTRAJ_PATH="..." names the ticks. The first region is empty (the marker overhead). */
#include "replay_io.h"

static uint32_t n_ticks, n_dec, bad_pwm, bad_sp, bad_in, bad_cells;
static double max_sp, max_pwm;   /* |C - Rust|, rad/s and pwm */

static void differ(double c, double rust, double *worst)
{
	double d = c - rust;
	d = d < 0 ? -d : d;
	*worst = d > *worst ? d : *worst;
}

#ifdef REPLAY_WNN
#include "../wnn_cascade.c"
#include "../wnn_ratefw.h"

typedef struct { float q0[4], yaw0, anchor; } head_t;
typedef struct
{
	float gyro[3], accel[3], target[3], coll, alt_raw, vz, alt_shaped, horiz[4], ref[4];
	uint32_t decision, fired[8];
	float sp[4], pwm[4], feats[WNN_FEATURES];
} rec_t;

#include "../outer_laws.h"
#include "rival_model.h"

static wnn_ctrl_t g_c;
static wnn_ratefw_t g_rate;
static outer_laws_t g_outer;     /* only its altitude integrator: the alt_err input's */
static const double rate_gains[12] = WNN_RATE_GAINS_INIT;
static uint32_t bad_feats;

static void start(const head_t *h)
{
	wnn_reset(&g_c, h->yaw0, h->q0);
	outer_reset(&g_outer);
	wnn_ratefw_reset(&g_rate);
	wnn_ratefw_set_anchor(&g_rate, h->anchor);
}

/* Everything the WNN row costs per tick. */
__attribute__((noinline)) static int controller(wnn_tick_in_t *in, const wnn_attitude_t *att, const rec_t *r, float sp[4])
{
	float shaped[2];
	alt_int_shape(&g_outer.alt_int, r->alt_raw, r->vz, shaped);
	in->vert[1] = shaped[0];
	return wnn_tick_att(&g_c, in, att, sp);
}

#ifdef WNN_KEY_FORMAT_RANK
#define FIRED(c) (c).rank.fired
#else
#define FIRED(c) (c).fired
#endif

static uint32_t fired_word(int w)
{
	uint32_t v = 0;
	for (int b = 0; b < 32; b++) v |= (uint32_t)(FIRED(g_c)[w * 32 + b] != 0) << b;
	return v;
}

static void tick(const rec_t *r)
{
	wnn_tick_in_t in;
	wnn_attitude_t att;
	float sp[4], pwm[4];
	memset(&in, 0, sizeof in);
	memcpy(in.gyro, r->gyro, sizeof in.gyro);
	memcpy(in.accel, r->accel, sizeof in.accel);
	memcpy(in.target, r->target, sizeof in.target);
	in.vert[0] = r->coll;
	in.vert[2] = r->vz;
	memcpy(in.horiz, r->horiz, sizeof in.horiz);
	memcpy(in.ref, r->ref, sizeof in.ref);
	wnn_attitude(&g_c, &in, &att);
	MARK_BEGIN();
	int due = controller(&in, &att, r, sp);
	MARK_END();
	wnn_ratefw_fly(&g_rate, sp, r->gyro, pwm);
	n_ticks++;
	n_dec += (uint32_t)due;
	bad_in += memcmp(&in.vert[1], &r->alt_shaped, 4) != 0 || due != (int)r->decision;
	bad_feats += due && memcmp(g_c.features, r->feats, sizeof r->feats) != 0;
	for (int w = 0; w < 8; w++) bad_cells += fired_word(w) != r->fired[w];
	bad_sp += memcmp(sp, r->sp, sizeof sp) != 0;
	bad_pwm += memcmp(pwm, r->pwm, sizeof pwm) != 0;
	for (int i = 0; i < 4; i++) differ(sp[i], r->sp[i], &max_sp), differ(pwm[i], r->pwm[i], &max_pwm);
}

static void init(void)
{
	wnn_init(&g_c);
	outer_init(&g_outer, rival_outer[0], rival_outer[1], rival_outer[2], rival_outer[3], rival_outer[4], rival_outer[5], rival_outer[6],
	           rival_outer[7], rival_outer[8], rival_outer[9], rival_outer[10]);
	wnn_ratefw_init(&g_rate, rate_gains, WNN_RATE_OUT_LIMIT_N, WNN_RATE_HOVER_N, WNN_K_THRUST, WNN_MAIN_LOOP_HZ, WNN_ATTITUDE_HZ, WNN_RATE_LPF_HZ);
}

static uint32_t state_bytes(void)
{
	return (uint32_t)(sizeof(wnn_ctrl_t) + sizeof(alt_int_t));
}
#else
#include "../det_math.h"
#include "../rival_rows.h"
#include "rival_model.h"

#ifdef OUTER_REGIME
#define OUTER_CONSTANTS rival_outer_regime
#else
#define OUTER_CONSTANTS rival_outer
#endif

typedef struct { float q0[4]; } head_t;
typedef struct
{
	float gyro[3], q[4], applied[4], alt_raw, vz, xy[4];
	uint32_t track;
	double law[6], label[4];
	float target[3], pwm[4], alt_shaped;
} rec_t;

static wnn_ratefw_t g_rate;

static void fill(outer_in_t *in, const rec_t *r)
{
	in->alt_err = r->alt_raw;
	in->vz = r->vz;
	in->x = r->xy[0];
	in->y = r->xy[1];
	in->vx = r->xy[2];
	in->vy = r->xy[3];
	in->track = (int)r->track;
	for (int a = 0; a < 2; a++)
	{
		in->e[a] = (out_real)r->law[a];
		in->ev[a] = (out_real)r->law[2 + a];
		in->ff[a] = (out_real)r->law[4 + a];
	}
}

static void init_rate(double gain)
{
	double gains[12];
	for (int i = 0; i < 12; i++) gains[i] = i % 4 == 3 ? rival_rate_gains[i] : rival_rate_gains[i] * gain;
	wnn_ratefw_init(&g_rate, gains, RIVAL_OUT_LIMIT_N, RIVAL_HOVER_N, RIVAL_K_THRUST, RIVAL_MAIN_LOOP_HZ, RIVAL_ATTITUDE_HZ, RIVAL_LPF_HZ);
}

static void check_pwm(const float pwm[4], const rec_t *r)
{
	bad_pwm += memcmp(pwm, r->pwm, 4 * sizeof(float)) != 0;
	for (int i = 0; i < 4; i++) differ(pwm[i], r->pwm[i], &max_pwm);
}

/* pid_firmware.rs quat_to_euler_f32: what the firmware's attitude task hands over. */
__attribute__((unused)) static void euler_f32(const float q[4], float e[3])
{
	float w = q[0], x = q[1], y = q[2], z = q[3], s = 2.0f * (w * y - z * x);
	e[0] = atan2_det(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
	e[1] = (s >= 1.0f) ? DET_PI_2_F : (s <= -1.0f) ? -DET_PI_2_F : asin_det(s);
	e[2] = atan2_det(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
}

#ifdef REPLAY_MPCOF
static mpcof_row_t g_m;
static uint32_t n_qp, max_solves, n_fallback, n_failed;

static void start(const head_t *h)
{
	(void)h;
	mpcof_row_reset(&g_m);
	wnn_ratefw_reset(&g_rate);
}

static void tick(const rec_t *r)
{
	outer_in_t in;
	mpc_real euler[3];
	float sp[3], pwm[4];
	fill(&in, r);
	mpcof_quat_to_euler(r->q, euler);
	MARK_BEGIN();
	int due = mpcof_row_tick(&g_m, r->gyro, r->applied, r->q, euler, &in);
	MARK_END();
	for (int a = 0; a < 3; a++) sp[a] = (float)g_m.mpc.held[a];
	wnn_ratefw_step(&g_rate, sp, r->gyro, (float)g_m.coll, pwm);
	n_ticks++;
	n_dec += (uint32_t)due;
	bad_in += memcmp(&g_m.shaped[0], &r->alt_shaped, 4) != 0 || (due && memcmp(g_m.tgt, r->target, 8) != 0);
	if (due)
	{
		double coll = (double)g_m.coll;
		bad_sp += memcmp(&coll, &r->label[0], 8) != 0;
		const mpcof_stats_t *s = &g_m.mpc.last;
		n_qp += s->qp_axes > 0;
		max_solves = s->solves > max_solves ? s->solves : max_solves;
		n_fallback += s->fallbacks;
		n_failed += (uint32_t)s->failed;
	}
	for (int a = 0; a < 3; a++)
	{
		double c = (double)g_m.mpc.held[a];
		bad_sp += memcmp(&c, &r->label[1 + a], 8) != 0;
		differ(c, r->label[1 + a], &max_sp);
	}
	check_pwm(pwm, r);
}

static void init(void)
{
	mpcof_row_init(&g_m, OUTER_CONSTANTS, rival_est);
	init_rate(1.0);
}

static uint32_t state_bytes(void)
{
	return (uint32_t)sizeof(mpcof_row_t);
}
#elif defined(REPLAY_FAIR)
#include "fair_model.h"

static fair_row_t g_f;

static void start(const head_t *h)
{
	(void)h;
	fair_row_reset(&g_f);
	wnn_ratefw_reset(&g_rate);
}

/* The recorder writes the rate setpoint and the collective in `applied`, the feed-forward one decision ago in `label`. */
static void tick(const rec_t *r)
{
	fair_in_t in;
	float euler[3], pwm[4];
	fill(&in.in, r);
	for (int a = 0; a < 2; a++) in.ff_before[a] = (out_real)r->label[a];
	euler_f32(r->q, euler);
	MARK_BEGIN();
	int due = fair_row_tick(&g_f, r->q, euler, &in);
	MARK_END();
	wnn_ratefw_step(&g_rate, g_f.sp, r->gyro, (float)g_f.coll, pwm);
	float coll = (float)g_f.coll;
	n_ticks++;
	n_dec += (uint32_t)due;
	bad_in += memcmp(&g_f.shaped[0], &r->alt_shaped, 4) != 0 || memcmp(g_f.tgt, r->target, 8) != 0;
	bad_sp += memcmp(g_f.sp, r->applied, 12) != 0 || memcmp(&coll, &r->applied[3], 4) != 0;
	for (int i = 0; i < 3; i++) differ(g_f.sp[i], r->applied[i], &max_sp);
	check_pwm(pwm, r);
}

static void init(void)
{
	fair_row_init(&g_f, &REPLAY_FAIR, rival_outer, rival_att_gains, rival_est, (uint32_t)(RIVAL_MAIN_LOOP_HZ / RIVAL_ATTITUDE_HZ), 1.0 / RIVAL_ATTITUDE_HZ);
	init_rate(REPLAY_FAIR.rate_gain);
}

static uint32_t state_bytes(void)
{
	return (uint32_t)sizeof(fair_row_t);
}
#else
static pid_row_t g_p;

static void start(const head_t *h)
{
	(void)h;
	pid_row_reset(&g_p);
	wnn_ratefw_reset(&g_rate);
}

static void tick(const rec_t *r)
{
	outer_in_t in;
	float euler[3], pwm[4];
	fill(&in, r);
	euler_f32(r->q, euler);
	MARK_BEGIN();
	pid_row_tick(&g_p, euler, &in);
	MARK_END();
	/* Teacher::step_with_collective: the rate loop's motors, then the collective. */
	wnn_ratefw_step(&g_rate, g_p.sp, r->gyro, 0.0f, pwm);
	for (int i = 0; i < 4; i++)
	{
		pwm[i] = pwm[i] + (float)g_p.coll;
		pwm[i] = pwm[i] < 0.0f ? 0.0f : pwm[i] > 1.0f ? 1.0f : pwm[i];
	}
	n_dec += n_ticks % 2 == 0;
	n_ticks++;
	/* The hold law makes its target inside the Rust teacher (not recorded): there the motors are the check. */
	bad_in += memcmp(&g_p.shaped[0], &r->alt_shaped, 4) != 0 || (r->track && memcmp(g_p.tgt, r->target, 8) != 0);
	check_pwm(pwm, r);
}

static void init(void)
{
	pid_row_init(&g_p, OUTER_CONSTANTS, rival_att_gains, 2u, 1.0 / RIVAL_ATTITUDE_HZ);
	init_rate(1.0);
}

static uint32_t state_bytes(void)
{
	return (uint32_t)sizeof(pid_row_t);
}
#endif
#endif

#ifdef __arm__
/* Stack high-water mark: paint 32 KB below the current SP, scan after the run (the replay's own frames included). */
#define PAINT_WORDS 8192u
#define PAINT 0xA5A5A5A5u
static uint32_t *g_paint_lo, *g_paint_hi;

__attribute__((noinline)) static void stack_paint(void)
{
	uint32_t sp;
	__asm__ volatile("mov %0, sp" : "=r"(sp));
	g_paint_hi = (uint32_t *)(sp - 64u);
	g_paint_lo = g_paint_hi - PAINT_WORDS;
	for (uint32_t *q = g_paint_lo; q < g_paint_hi; q++) *q = PAINT;
}

static uint32_t stack_peak(void)
{
	uint32_t *q = g_paint_lo;
	while (q < g_paint_hi && *q == PAINT) q++;
	return (uint32_t)((uint8_t *)g_paint_hi - (uint8_t *)q) + 64u;
}
#endif

static void run(int fd)
{
	uint32_t n_eps = 0, steps = 0;
	static head_t h;
	static rec_t r;
	init();
	io_read(fd, &n_eps, 4);
	for (uint32_t e = 0; e < n_eps && io_read(fd, &steps, 4) && io_read(fd, &h, sizeof h); e++)
	{
		start(&h);
		for (uint32_t t = 0; t < steps && io_read(fd, &r, sizeof r); t++) tick(&r);
	}
}

/* Kept out of main: the FPU is off until fpu_enable(). Returns 1 when nothing was replayed. */
__attribute__((noinline)) static int replay(void)
{
	MARK_BEGIN();
	MARK_END();
	int fd = io_open(TRAJ_PATH);
#ifdef __arm__
	stack_paint();
#endif
	if (fd >= 0) run(fd);
	report("TICKS", n_ticks);
	report("DECISIONS", n_dec);
	report("BAD_INPUT_TICKS", bad_in);
	report("BAD_CELL_WORDS", bad_cells);
	report("BAD_SETPOINTS", bad_sp);
	report("BAD_PWM_TICKS", bad_pwm);
	report("MAX_SETPOINT_DIFF_MICRO", millionths(max_sp));
	report("MAX_PWM_DIFF_MICRO", millionths(max_pwm));
#ifdef REPLAY_WNN
	report("BAD_FEATURE_DECISIONS", bad_feats);
#endif
#ifdef REPLAY_MPCOF
	report("QP_DECISIONS", n_qp);
	report("QP_MAX_SOLVES", max_solves);
	report("QP_FALLBACKS", n_fallback);
	report("QP_FAILED", n_failed);
#endif
	report("STATE_BYTES", state_bytes());
#ifdef __arm__
	report("STACK_PEAK_BYTES", stack_peak());
#endif
	return n_ticks == 0;
}

int main(void)
{
#ifdef __arm__
	fpu_enable();
	(void)replay();
	sh_exit();
	return 0;
#else
	return replay();
#endif
}
