//! CTRL-173 (ABI 115): the analytic baselines the residual hybrid composes the WNN's SIGNED residual on,
//! one type for every CPU scorer path — the kernel's three (controller_rollout.metal, residual block):
//!   Alloc     the allocator-LQR baseline (Overactuated Phase 2; kernel alloc_step, memoryless)
//!   Pid       the E5 single-loop attitude PID (kernel pid_step; AttitudePidRs, f32 det)
//!   Firmware  the E5 firmware cascade (kernel pidfw_step; AttitudePidFirmwareRs, f32)
//! Before ABI 115 only Alloc had a CPU path: the quad E5 residual flew on the GPU alone.
//! Composition (both devices): on a DECISION step pwm = clamp(base + clamp((wnn − neutral)·scale, ±clamp), 0, 1)
//! and the baseline's state advances; a HOLD step re-emits the last composed command (kernel last_pwm).
use crate::controller::AttitudePidRs;
use crate::optimal::AllocBaseline;
use crate::pid_firmware::AttitudePidFirmwareRs;

/// The residual baseline of a scorer call (the prototype every episode copies).
pub(crate) enum ResidualBaseline
{
	Alloc(AllocBaseline),
	Pid(AttitudePidRs),
	Firmware(AttitudePidFirmwareRs),
}

/// One episode's working baseline: its integral / cascade state starts reset, as the kernel zeroes pid_i.
pub(crate) enum ResidualEpisode<'a>
{
	Alloc(&'a AllocBaseline),
	Pid(AttitudePidRs),
	Firmware(AttitudePidFirmwareRs),
}

impl ResidualBaseline
{
	/// The E5 baseline from score_controllers_metal's own arguments: the firmware cascade when its gains
	/// are supplied (af_pid_attitude_hz > 0), else the single-loop PID from pid_gains
	/// [kp_rp, ki_rp, kd_rp, iclamp_rp, kp_yaw, ki_yaw, kd_yaw, iclamp_yaw, hover, authority].
	#[allow(clippy::too_many_arguments)]
	pub(crate) fn e5(pid_gains: [f32; 10], dt: f32, k_thrust: f32, af_pid_att: [f64; 12], af_pid_rate: [f64; 12], af_pid_out_limit_n: f64, af_pid_hover_n: f64, af_pid_attitude_hz: f64, af_pid_lpf_hz: f64) -> Self
	{
		let fw = if af_pid_attitude_hz > 0.0
		{
			AttitudePidFirmwareRs::from_si_arrays(af_pid_att, af_pid_rate, af_pid_out_limit_n, af_pid_hover_n, k_thrust as f64, (1.0 / dt.max(1e-9)).round() as u32, af_pid_attitude_hz, af_pid_lpf_hz)
		}
		else
		{
			None
		};
		match fw
		{
			Some(f) => ResidualBaseline::Firmware(f),
			None =>
			{
				let g = pid_gains.map(|v| v as f64);
				ResidualBaseline::Pid(AttitudePidRs::new(g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8], g[9], dt as f64))
			}
		}
	}

	/// The allocator baseline, when this is one (the excess-effort metric reads its pinv rows).
	pub(crate) fn alloc(&self) -> Option<&AllocBaseline>
	{
		match self
		{
			ResidualBaseline::Alloc(a) => Some(a),
			_ => None,
		}
	}


	pub(crate) fn episode(&self) -> ResidualEpisode<'_>
	{
		match self
		{
			ResidualBaseline::Alloc(a) => ResidualEpisode::Alloc(a),
			ResidualBaseline::Pid(p) =>
			{
				let mut p = p.clone();
				p.reset();
				ResidualEpisode::Pid(p)
			}
			ResidualBaseline::Firmware(f) =>
			{
				let mut f = *f;
				f.reset();
				ResidualEpisode::Firmware(f)
			}
		}
	}
}

impl ResidualEpisode<'_>
{
	/// One decision step's baseline command from the TRUE attitude and the observed gyro (the kernel's q and
	/// sensors[0..3]); advances the baseline's state.
	pub(crate) fn base(&mut self, q: [f32; 4], gyro: [f32; 3], target: [f32; 3], out: &mut [f32])
	{
		match self
		{
			ResidualEpisode::Alloc(a) => a.pwm(q, gyro, target, out),
			ResidualEpisode::Pid(p) =>
			{
				let b = p.step_rs(q, gyro, target);
				for m in 0..4
				{
					out[m] = b[m] as f32;
				}
			}
			ResidualEpisode::Firmware(f) =>
			{
				let w = |a: &[f32]| a.iter().map(|&v| v as f64).collect::<Vec<f64>>();
				let (qd, gd, td) = (w(&q), w(&gyro), w(&target));
				let b = f.step_rs([qd[0], qd[1], qd[2], qd[3]], [gd[0], gd[1], gd[2]], [td[0], td[1], td[2]]);
				for m in 0..4
				{
					out[m] = b[m] as f32;
				}
			}
		}
	}
}
