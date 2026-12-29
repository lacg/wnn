/* The outer loops the classical controllers fly around their attitude law, and the altitude integrator the WNN shares
 * with them: C twins of altitude_integrator.rs (f32), altitude_pd.rs, position_loop.rs / ideal_tilt.rs and
 * track_law.rs (f64 in Rust). -DOUTER_F32 runs the f64 ones in f32 (cheaper on an M4F, NOT bit-identical). */
#ifndef OUTER_LAWS_H
#define OUTER_LAWS_H

#ifdef OUTER_F32
typedef float out_real;
#else
typedef double out_real;
#endif

/* AltitudeIntegrator, mode pi. */
typedef struct
{
	float k_e, k_i, k_v, i_max, w2, c, az_limit, dt, integral;
} alt_int_t;

typedef struct
{
	alt_int_t alt_int;
	out_real b_z, alt_w, alt_zeta, alt_max;    /* AltitudePd */
	out_real g, pos_w, pos_zeta, max_tilt;     /* PositionLoop */
	out_real anchor_pwm;                       /* TrackLaw: the pwm that delivers g */
} outer_laws_t;

/* What the outer loops measure this tick. */
typedef struct
{
	float alt_err, vz;       /* target - z, vz (raw) */
	float x, y, vx, vy;      /* the hold law's state */
	int track;               /* 1: the tracking law on e, ev, ff; 0: hold at the origin */
	out_real e[2], ev[2], ff[2];
} outer_in_t;

/* mass (kg), gravity, k_thrust (N/pwm^2) and the loop shapes of the run; dt = the physical tick. */
void outer_init(outer_laws_t *o, double mass, double gravity, double k_thrust, double alt_w, double alt_zeta,
                double alt_max, double pos_w, double pos_zeta, double max_tilt, double anchor_pwm, double dt);
/* A new flight: the integrator restarts. */
void outer_reset(outer_laws_t *o);
/* AltitudeIntegrator::shape, EVERY tick: (alt_err, vz) -> the altitude law's inputs. */
void alt_int_shape(alt_int_t *a, float alt_err, float vz, float out[2]);
/* The attitude target [roll, pitch] and the collective deviation (pwm) from the shaped altitude inputs. */
out_real outer_command(const outer_laws_t *o, const outer_in_t *in, const float shaped[2], float tgt[2]);

/* The parts of it, for a controller that composes them itself (fair_rows.c). */
/* AltitudePd::delta: the collective deviation (pwm) of the altitude law. */
out_real outer_alt_pd(const outer_laws_t *o, out_real alt_err, out_real vz);
/* PositionLoop::tilt_ref_track on a wanted acceleration: tilt = [roll, pitch] (rad); returns the specific thrust n. */
out_real outer_exact_tilt(const outer_laws_t *o, out_real ax, out_real ay, out_real gz, out_real tilt[2]);
/* PositionLoop::collective_ff: the pwm around the anchor that delivers n. */
out_real outer_collective_ff(const outer_laws_t *o, out_real n);

#endif /* OUTER_LAWS_H */
