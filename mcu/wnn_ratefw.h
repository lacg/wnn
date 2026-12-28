/* Firmware RATE stage — bit-exact C port of ram_controller pid_firmware.rs
 * RateStageFw (+ Lpf2p) and ctbr.rs CtbrInner::fly/set_anchor (ABI 41).
 *
 * ON A REAL VEHICLE THIS IS NOT NEEDED: the Crazyflie firmware's own rate PID
 * (attitude_pid_controller.c, 500 Hz) is the inner loop; the WNN only hands it the
 * CTBR setpoint and reads its integrator (pid.integ) for the CTRL-38 rate-I input.
 * This port exists so the host parity test (and a firmware without a rate loop)
 * can close the cascade exactly as the simulator does. Since ABI 114 (CTRL-173) the
 * Rust state and arithmetic are f32, as in the firmware (pid.c, filter.c), and so is
 * this file; gains arrive in f64 and are rounded once. CTRL-202: the f64 port this
 * replaces no longer matched the simulator. */
#ifndef WNN_RATEFW_H
#define WNN_RATEFW_H

#include <stdint.h>

typedef struct
{
	float b0, b1, b2, a1, a2, d1, d2;
} wnn_lpf2p_t;

typedef struct
{
	float kp, ki, kd, i_limit;
	float integ, prev_measured;
	float last_err; /* ABI 62: setpoint - measured at the last update (PidCh::last_err) */
	int first;
	wnn_lpf2p_t filt;
} wnn_pidch_t;

typedef struct
{
	wnn_pidch_t ax[3];
	int has_filt;
	float dt, out_limit, hover_n, k_thrust, transport;
	uint32_t decimation, tick;
	float held[3];
} wnn_ratefw_t;

/* PidCh::update: one update of one axis (filt 0 = the D term is not filtered; wrap = yaw of the attitude stage). */
float wnn_pidch_update(wnn_pidch_t *p, int has_filt, float dt, float out_limit, float setpoint, float measured, int wrap);
/* PidCh::reset. */
void wnn_pidch_reset(wnn_pidch_t *p);

/* RateStageFw::from_si_arrays: gains [roll,pitch,yaw] x [kp,ki,kd,i_limit] (SI). */
void wnn_ratefw_init(wnn_ratefw_t *r, const double gains[12], double out_limit_n,
                     double hover_n, double k_thrust, uint32_t main_loop_hz,
                     double attitude_hz, double lpf_hz);
/* The same stage from EXPORTED constants (no libm: the lpf2p coefficients b0, b1,
 * b2, a1, a2 come from Rust's Lpf2p::coeffs, NULL = filter off). The mixer constants
 * are left 0 — for a stage only ever advanced with wnn_ratefw_update (the MPCOF
 * shadow, mcu/mpcof_cascade.c). */
void wnn_ratefw_init_coeffs(wnn_ratefw_t *r, const double gains[12], double out_limit_n,
                            double dt_rate, uint32_t decimation, const double *lpf);
/* RateStageFw::reset (per flight). The anchor transport survives, as in Rust. */
void wnn_ratefw_reset(wnn_ratefw_t *r);
/* CtbrInner::set_anchor: transport = clamp(anchor, 0, 1) - hover_pwm. */
void wnn_ratefw_set_anchor(wnn_ratefw_t *r, float anchor_pwm);
/* The integrators as they stand (pid.integ) — the WNN's rate-I input. */
void wnn_ratefw_integ(const wnn_ratefw_t *r, double out[3]);
/* ABI 62: the tracking error each axis's P-term used at its last update (pid.error),
 * 0 after reset — the WNN's CTRL-69 rate-error input. */
void wnn_ratefw_err(const wnn_ratefw_t *r, double out[3]);
/* CtbrInner::fly: one physical tick on the held setpoint [coll dev, p, q, r]. */
void wnn_ratefw_fly(wnn_ratefw_t *r, const float sp[4], const float gyro[3], float pwm[4]);
/* RateStageFw::step minus the mixer: the rate PID update on update ticks
 * (tick % decimation == 0) and the tick count. What the MPCOF shadow needs — its
 * caller discards the pwm, and this does not compute it. */
void wnn_ratefw_update(wnn_ratefw_t *r, const float sp[3], const float gyro[3]);
/* RateStageFw::step(sp, gyro, coll_dev): the update and the mixer. */
void wnn_ratefw_step(wnn_ratefw_t *r, const float sp[3], const float gyro[3], float coll_dev, float pwm[4]);
/* RateStageFw::hover_pwm. */
float wnn_ratefw_hover_pwm(const wnn_ratefw_t *r);

#endif /* WNN_RATEFW_H */
