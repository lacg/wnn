// Stage1Cfg — the scope C stage 1 vertical channel as ONE config object.
//
// Exists so the scorers gain a single parameter instead of eight more
// positional ones (house rule: typed config over long parameter lists —
// rollout_one already takes 30+). Absent (None) ⇒ the attitude-only rollout,
// bit-identical to every result flown before 13/08/2026.
//
// The per-episode vectors are the CPU twin of the GPU's interleaved buffer 30
// and of training.sample_vertical_ics_flat — the single Python-side source of
// vertical draw order. Both scorers must read the SAME draws or CPU and GPU
// are not interchangeable, which is the invariant sample_ics_flat already
// carries for attitude.
//
// Mass is here because it is a randomized PLANT parameter (Luiz, 12/08:
// a controller observes that it is sinking, not its own mass). It is never a
// feature — see docs/scope_c_full_controller_spec.md.

use crate::altitude_integrator::AltitudeIntegrator;
use crate::att_err_ref::AttErrRef;
use crate::plant_opts::PlantOpts;
use crate::stress_opts::StressOpts;

#[derive(Clone)]
pub struct Stage1Cfg
{
	/// The altitude every episode is asked to hold (m). Episodes start at
	/// `init_z[ep]` relative to it, so a non-zero start IS the error to correct.
	pub target_altitude: f32,
	/// Reward weight on altitude error. 0.0 ⇒ the attitude-only reward,
	/// bit-identically (compute_reward_stage1 short-circuits).
	pub lambda_alt: f32,
	/// Per-episode draws, each `num_episodes` long.
	pub init_z: Vec<f32>,
	pub init_vz: Vec<f32>,
	pub mass: Vec<f32>,
	pub collective_frac: Vec<f32>,
	/// SCOPE C STAGE 2 (14/08/2026): reward weight on the RADIAL horizontal
	/// position error (0.0 ⇒ the stage-1 reward, bit-identically — see
	/// compute_reward_stage2 and decision 6 in the chunk-B/C doc).
	pub lambda_pos: f32,
	/// STAGE 2 per-episode horizontal starts (m, world frame, target = origin).
	/// BOTH empty ⇒ the horizontal channel is off and every stage-1 run is
	/// untouched; the episode then starts at the origin with zero velocity.
	/// Initial horizontal VELOCITY is deliberately zero (the teacher's own bar
	/// was measured from displaced-at-rest starts; a moving-start axis would be
	/// a new experiment, added when something needs it).
	pub init_x: Vec<f32>,
	pub init_y: Vec<f32>,
	/// ABI 32: the real-life plant options (specific-force IMU, rotor drag).
	/// PlantOpts::OFF ⇒ the ABI ≤ 31 plant, bit-identically.
	pub plant: PlantOpts,
	/// ABI 32 (CTRL-17 G5): what the per-step attitude error is measured
	/// against. LEVEL ⇒ the legacy identity reference, bit-identically.
	pub att_ref: AttErrRef,
	/// L3 (ABI 51): the altitude integrator that shapes the student's `alt_err`
	/// observation — the SAME law the trainer's label and observation use
	/// (altitude_integrator.rs). A zero-state prototype: each episode flies a fresh
	/// copy. AltitudeIntegrator::OFF ⇒ alt_err = target − z, bit-identically.
	pub alt_int: AltitudeIntegrator,
	/// CTRL-83 (ABI 66): the scorer-only stress — design-model override (D1) and the
	/// mid-episode payload step (D3). StressOpts::OFF ⇒ the ABI-65 rollout, bit-identically.
	pub stress: StressOpts,
	/// CTRL-87 (ABI 68): the per-episode PLANT motor lag T_e (s) of a training-spread search
	/// pool (train_lag_range.rs) — empty ⇒ every episode flies the fixed `motor_lag_s`, the
	/// ABI-66 rollout. The actuator twins keep the nominal (design) lag either way. The GPU
	/// twin is the 7th float of buffer 30's per-episode record.
	pub ep_motor_lag: Vec<f32>,
	/// CTRL-89 (ABI 70): the per-episode plant INERTIA scale and CONTROL LATENCY
	/// (plant_jitter.rs) — EpisodePlant::OFF ⇒ the ABI-68 rollout. The models stay nominal.
	/// The GPU twin is the 2-float [s_e, n_e] tail of buffer 30's record (FC_EP_JIT).
	pub ep_plant: crate::plant_jitter::EpisodePlant,
	/// CTRL-100 (ABI 75): the position sensor every controller flown on these episodes reads
	/// (pos_sensor.rs; armed per episode on disturbance_episode_seed(dist_seed, e)). None ⇒
	/// the truth, the ABI-74 rollout. The GPU twin is the Params ps_* block (FC_POS_SENSOR).
	pub pos_sensor: Option<crate::pos_sensor::PosSensorSpec>,
	/// CTRL-101 (ABI 78): the reference these episodes track (ref_table.rs ScorerRef: one table
	/// shared, or one per episode) + the tracking-metric window and crash threshold. Needs the
	/// horizontal channel. None ⇒ position hold (target = origin), the ABI-76 rollout. The GPU
	/// twin is the FC_TRACK specialization reading the table from buffer 30's tail.
	pub track: Option<crate::ref_table::ScorerRef>,
}

/// CTRL-101 (ABI 78): the scorers' `track` kwarg — (flat table, lead steps, per_episode,
/// window start step w0, crash threshold m) — validated into a ScorerRef. None ⇒ hold.
/// CTRL-146 (ABI 90): a TrackArg (track_arg.rs) — the same 5-tuple, or a 6-tuple carrying a
/// shape wire (shape_wire.rs: the host builds the shape's tables for its own episodes).
pub type TrackKwarg = Option<crate::track_arg::TrackArg>;

/// CTRL-101: a `track_out` sink without a reference would silently fill nothing.
pub fn require_track_for_out(track_on: bool, out_asked: bool, site: &str) -> Result<(), String>
{
	if out_asked && !track_on
	{
		return Err(format!("{site}: track_out needs track (and translation): there is no reference to score against"));
	}
	Ok(())
}

/// CTRL-101: TrackKwarg → ScorerRef for a call of `episodes` × `steps` (shared by every host).
pub fn scorer_track(kw: &TrackKwarg, episodes: usize, steps: usize, site: &str) -> Result<Option<crate::ref_table::ScorerRef>, String>
{
	let Some(a) = kw.as_ref()
	else
	{
		return Ok(None);
	};
	let r = match a.shape.as_deref()
	{
		None => crate::ref_table::ScorerRef::from_kwargs(&a.table, a.per_episode, episodes, steps, a.lead, a.w0, a.crash_m),
		Some(_) if !a.table.is_empty() => Err("track: a shape wire carries no table (the host builds it)".to_string()),
		Some(w) => crate::shape_wire::ShapeWire::from_floats(w).and_then(|w| w.scorer_ref(episodes, steps, a.lead, a.w0, a.crash_m)),
	};
	r.map(Some).map_err(|e| format!("{site}: {e}"))
}

/// ABI 32: the scorer kwargs (imu_specific_force, rotor_drag, att_err_tilt_ref +
/// the position-loop shape) → the two Stage1Cfg extras, validated. Shared by
/// every PyO3 entry point that builds a Stage1Cfg so the spelling and the
/// checks cannot drift between hosts. CTRL-117 (ABI 85): `track_att_ref` (track_att_ref.rs,
/// the hosts' "led" | "now" kwarg via parse_track_att_ref) — the G5 tracking reference's
/// feed-forward row; Now needs the tilt reference here and a `track` reference at the host
/// (AttErrRef::require_track, checked by Stage1Cfg::validate).
#[allow(clippy::too_many_arguments)]
pub fn stage1_extras(
	imu_specific_force: bool,
	rotor_drag: f32,
	att_err_tilt_ref: bool,
	gravity: f32,
	pos_omega: f32,
	pos_zeta: f32,
	pos_max_tilt_rad: f32,
	track_att_ref: crate::track_att_ref::TrackAttRef,
) -> Result<(PlantOpts, AttErrRef), String>
{
	let plant = PlantOpts::new(imu_specific_force, rotor_drag)?;
	let att_ref = AttErrRef::from_flag(
		att_err_tilt_ref,
		gravity as f64,
		pos_omega as f64,
		pos_zeta as f64,
		pos_max_tilt_rad as f64,
	)?
	.with_track(track_att_ref)?;
	Ok((plant, att_ref))
}

/// CTRL-117 (ABI 85): a scorer's `track_att_ref` kwarg ("led" | "now"), the site in the error.
pub fn parse_track_att_ref(s: &str, site: &str) -> Result<crate::track_att_ref::TrackAttRef, String>
{
	crate::track_att_ref::TrackAttRef::parse(s).map_err(|e| format!("{site}: {e}"))
}

/// CTRL-83 D2: `anchor_mass` exists only where there is a collective anchor (translation).
pub fn require_anchor_translation(anchor_mass: Option<f32>, translation: bool, site: &str) -> Result<(), String>
{
	if anchor_mass.is_some() && !translation
	{
		return Err(format!("{site}: anchor_mass needs translation=True (there is no collective anchor without it)"));
	}
	Ok(())
}

impl Stage1Cfg
{
	/// Refuse a malformed config loudly rather than index out of bounds deep in
	/// a rayon worker — and refuse a non-positive mass, which would make the
	/// vertical dynamics divide by ~0 and emit NaN altitudes.
	/// Whether the stage-2 horizontal channel is armed for these episodes.
	pub fn has_horizontal(&self) -> bool
	{
		!self.init_x.is_empty() || !self.init_y.is_empty()
	}

	pub fn validate(&self, num_episodes: usize) -> Result<(), String>
	{
		// Stage-2 horizontal draws are all-or-nothing: both empty (off) or both
		// full-length. A half-armed channel would silently fly one axis.
		if self.has_horizontal()
			&& (self.init_x.len() != num_episodes || self.init_y.len() != num_episodes)
		{
			return Err(format!(
				"Stage1Cfg: init_x/init_y must BOTH be empty or BOTH have {num_episodes} \
				 entries, got {}/{}",
				self.init_x.len(),
				self.init_y.len()
			));
		}
		if !self.lambda_pos.is_finite()
		{
			return Err("Stage1Cfg: lambda_pos must be finite".into());
		}
		if self.track.is_some() && !self.has_horizontal()
		{
			return Err("Stage1Cfg: track needs the horizontal channel (init_x / init_y): the reference is a horizontal target".into());
		}
		self.att_ref.require_track(self.track.is_some(), "Stage1Cfg")?;
		for (name, len) in [
			("init_z", self.init_z.len()),
			("init_vz", self.init_vz.len()),
			("mass", self.mass.len()),
			("collective_frac", self.collective_frac.len()),
		]
		{
			if len != num_episodes
			{
				return Err(format!(
					"Stage1Cfg.{name} has {len} entries but there are {num_episodes} episodes \
					 — the per-episode vertical draws must line up with the attitude ICs"
				));
			}
		}
		if let Some(bad) = self.mass.iter().find(|m| !m.is_finite() || **m <= 0.0)
		{
			return Err(format!(
				"Stage1Cfg.mass must be finite and > 0 kg, found {bad}"
			));
		}
		if !self.ep_motor_lag.is_empty() && self.ep_motor_lag.len() != num_episodes
		{
			return Err(format!(
				"Stage1Cfg.ep_motor_lag has {} entries but there are {num_episodes} episodes",
				self.ep_motor_lag.len()
			));
		}
		if let Some(bad) = self.ep_motor_lag.iter().find(|t| !t.is_finite() || **t <= 0.0)
		{
			return Err(format!("Stage1Cfg.ep_motor_lag must be finite and > 0 s, found {bad}"));
		}
		self.ep_plant.validate(num_episodes)?;
		if !self.target_altitude.is_finite() || !self.lambda_alt.is_finite()
		{
			return Err("Stage1Cfg: target_altitude and lambda_alt must be finite".into());
		}
		self.att_ref.require_horizontal(self.has_horizontal(), "Stage1Cfg")
	}

	/// SCOPE C STAGE 1: this episode's commanded collective in ABSOLUTE PWM —
	/// the operating point the controller's delta accumulator rides on and the
	/// value fed to obs_collective_cmd. hover = sqrt(m*g / 4k) for THIS episode's
	/// mass draw, scaled by the episode's commanded fraction, so 0.0 means
	/// "hold hover" and +0.1 means "10% above hover thrust".
	pub fn collective_pwm(&self, ep: usize, gravity: f32, k_thrust: f32) -> f32
	{
		self.collective_pwm_at(ep, self.mass[ep], gravity, k_thrust)
	}

	/// collective_pwm at a given mass (ABI 89: the T/W-tail mix's mass under the true anchor).
	pub fn collective_pwm_at(&self, ep: usize, mass: f32, gravity: f32, k_thrust: f32) -> f32
	{
		let hover = (mass * gravity / (4.0 * k_thrust)).sqrt();
		(hover * (1.0 + self.collective_frac[ep])).clamp(0.0, 1.0)
	}

	/// CTRL-83 D2 (ABI 66, OPT-IN): anchor every episode's commanded collective at the
	/// hover of `anchor_mass` (the airframe's NOMINAL mass — what a real outer loop knows)
	/// instead of the episode's TRUE mass draw. Rewrites the commanded fraction once so
	/// that hover(m_true)·(1 + c') = hover(m_true)·√(m_anchor/m_true)·(1 + c) — i.e. the
	/// nominal hover × (1 + c) — and every consumer (CPU collective_pwm, the Metal
	/// kernel's in-shader hover, the recorder) reads the SAME rebased draws, so CPU and
	/// GPU stay one computation. The plant still flies the true mass. Never called ⇒ the
	/// legacy true-mass anchor (every result up to ABI 65).
	pub fn anchor_at_mass(&mut self, anchor_mass: f32) -> Result<(), String>
	{
		if !(anchor_mass.is_finite() && anchor_mass > 0.0)
		{
			return Err(format!("anchor_mass = {anchor_mass} must be finite and > 0 kg"));
		}
		for (c, m) in self.collective_frac.iter_mut().zip(&self.mass)
		{
			*c = (1.0 + *c) * (anchor_mass / *m).sqrt() - 1.0;
		}
		Ok(())
	}

	/// CTRL-87: whether the episodes carry their own plant lag (the GPU record is then 7 wide).
	pub fn ep_lag_on(&self) -> bool
	{
		!self.ep_motor_lag.is_empty()
	}

	/// CTRL-87: episode `ep`'s plant lag, None when the pool flies the fixed lag.
	pub fn plant_lag(&self, ep: usize) -> Option<f32>
	{
		self.ep_motor_lag.get(ep).copied()
	}

	/// CTRL-89: whether the episodes carry a plant inertia scale / control latency (the GPU
	/// record then ends in [s_e, n_e], the FC_EP_JIT specialization).
	pub fn ep_jit_on(&self) -> bool
	{
		self.ep_plant.is_on()
	}

	/// The GPU record width: 6 floats, +1 under a training lag spread (FC_EP_LAG), +2 under
	/// the CTRL-89 plant jitter (FC_EP_JIT).
	pub fn gpu_stride(&self) -> usize
	{
		self.day_offset() + if self.day_on() { crate::day_plant::DAY_FLOATS } else { 0 }
	}

	/// CTRL-219: an ordinary day per episode (FC_DAY), its record at `day_offset` in the episode's.
	pub fn day_on(&self) -> bool
	{
		!self.ep_plant.days.is_empty()
	}

	pub fn day_offset(&self) -> usize
	{
		6 + self.ep_lag_on() as usize + 2 * self.ep_jit_on() as usize
	}

	/// Flatten to the GPU's interleaved layout: 6 floats per episode,
	/// [z0, vz0, mass, collective_frac, x0, y0] — buffer 30's contract
	/// (widened 4→6 on 14/08/2026 for stage 2; host and shader ship together,
	/// and the shader strides by 6 unconditionally, so a stage-1 run simply
	/// carries two zeros per episode).
	pub fn to_gpu_blob(&self) -> Vec<f32>
	{
		let horiz = self.has_horizontal();
		let mut out = Vec::with_capacity(self.init_z.len() * self.gpu_stride());
		for ep in 0..self.init_z.len()
		{
			out.push(self.init_z[ep]);
			out.push(self.init_vz[ep]);
			out.push(self.mass[ep]);
			out.push(self.collective_frac[ep]);
			out.push(if horiz { self.init_x[ep] } else { 0.0 });
			out.push(if horiz { self.init_y[ep] } else { 0.0 });
			// CTRL-87: [.., T_e] — only under a training lag spread (stride 7, FC_EP_LAG).
			if let Some(t) = self.plant_lag(ep)
			{
				out.push(t);
			}
			// CTRL-89: [.., s_e, n_e] — only under the plant jitter (FC_EP_JIT). n_e <= 32 is
			// exact in f32.
			if self.ep_jit_on()
			{
				let (s, n) = self.ep_plant.at(ep);
				out.push(s);
				out.push(n as f32);
			}
			if let Some(d) = self.ep_plant.days.get(ep)
			{
				out.extend(d.flat());
			}
		}
		out
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	fn cfg(n: usize) -> Stage1Cfg
	{
		Stage1Cfg {
			target_altitude: 0.0,
			lambda_alt: 0.0,
			init_z: vec![0.1; n],
			init_vz: vec![-0.2; n],
			mass: vec![0.0393; n],
			collective_frac: vec![0.05; n],
			lambda_pos: 0.0,
			init_x: vec![],
			init_y: vec![],
			plant: PlantOpts::OFF,
			att_ref: AttErrRef::LEVEL,
			alt_int: crate::altitude_integrator::AltitudeIntegrator::OFF,
			stress: StressOpts::OFF,
			ep_motor_lag: Vec::new(),
			ep_plant: crate::plant_jitter::EpisodePlant::OFF,
			pos_sensor: None,
			track: None,
		}
	}

	#[test]
	fn validate_catches_length_and_mass_errors()
	{
		assert!(cfg(4).validate(4).is_ok());
		// Stage-2 all-or-nothing: a half-armed horizontal channel is refused.
		let mut half = cfg(4);
		half.init_x = vec![0.5; 4];
		assert!(
			half.validate(4).is_err(),
			"init_x without init_y must be refused"
		);
		half.init_y = vec![0.5; 4];
		assert!(half.validate(4).is_ok());
		assert!(
			cfg(4).validate(5).is_err(),
			"a length mismatch must be refused"
		);
		let mut bad = cfg(3);
		bad.mass[1] = 0.0;
		assert!(
			bad.validate(3).is_err(),
			"zero mass would divide the vertical dynamics by ~0"
		);
		let mut nan = cfg(3);
		nan.lambda_alt = f32::NAN;
		assert!(nan.validate(3).is_err());
	}

	/// The GPU blob layout IS buffer 30's contract — interleaved 4/episode in
	/// the order the shader indexes (e*4 + {0,1,2,3}).
	#[test]
	fn gpu_blob_is_interleaved_in_shader_order()
	{
		let mut c = Stage1Cfg {
			target_altitude: 0.0,
			lambda_alt: 0.0,
			init_z: vec![1.0, 5.0],
			init_vz: vec![2.0, 6.0],
			mass: vec![3.0, 7.0],
			collective_frac: vec![4.0, 8.0],
			lambda_pos: 0.0,
			init_x: vec![],
			init_y: vec![],
			plant: PlantOpts::OFF,
			att_ref: AttErrRef::LEVEL,
			alt_int: crate::altitude_integrator::AltitudeIntegrator::OFF,
			stress: StressOpts::OFF,
			ep_motor_lag: Vec::new(),
			ep_plant: crate::plant_jitter::EpisodePlant::OFF,
			pos_sensor: None,
			track: None,
		};
		// Stage-1 (horizontal off): stride 6 with zero-padded x0/y0.
		assert_eq!(
			c.to_gpu_blob(),
			vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0]
		);
		// Stage-2: the draws land in slots 4/5.
		c.init_x = vec![9.0, 11.0];
		c.init_y = vec![10.0, 12.0];
		assert_eq!(
			c.to_gpu_blob(),
			vec![1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 5.0, 6.0, 7.0, 8.0, 11.0, 12.0]
		);
	}

	/// CTRL-83 D2: the rebased anchor is the NOMINAL hover × (1 + c), whatever the draw.
	#[test]
	fn anchor_at_mass_rides_the_nominal_hover()
	{
		let (g, k, m0) = (9.81f32, 0.25f32, 0.04f32);
		let mut c = cfg(3);
		c.mass = vec![m0 * 0.85, m0, m0 * 1.15];
		c.collective_frac = vec![0.1, -0.05, 0.0];
		let want: Vec<f32> = c.collective_frac.iter().map(|f| (m0 * g / (4.0 * k)).sqrt() * (1.0 + f)).collect();
		c.anchor_at_mass(m0).unwrap();
		for ep in 0..3
		{
			assert!((c.collective_pwm(ep, g, k) - want[ep]).abs() < 1e-6, "ep {ep}");
		}
		assert!(c.anchor_at_mass(0.0).is_err());
	}
}
