//! Fresh-neuron sampler (init / neurogenesis) and the role growth recipes the projection reuses.
//!
//! 1. role: Bernoulli(specialist_fraction) at the neuron's coordinate;
//! 2. anchor: a home unit drawn by its weight prior; it (and its co-occur group) takes its quantum;
//! 3. while width < min_bits: the next unit takes its quantum. Specialists draw it by
//!    `max_{h held} C[h][u]` among home units with C >= floor (else the best available, by weight);
//!    generalists draw it by weight over home units plus cross units within the cross budget.
//!    Every candidate's whole growth step (its co-occur group's quanta) must still fit under
//!    max_bits. When no new unit fits, a held unit deepens by one allowed level.
//!    When no CORRELATED unit is left, a specialist follows its [`super::SpillPolicy`]: Spill
//!    takes the best available unit, DeepenFirst first deepens its held units to their ladder.
//!
//! Level choice inside a unit honours the unit's [`super::LevelRules`]: only allowed levels, and a
//! mirrored (sign-symmetric) unit takes its sign pair first, then mirrored pairs.

use super::allowed_units::AllowedUnits;
use super::draw::Draw;
use super::feature_map::FeatureMap;
use super::level_picker::LevelPicker;
use super::neuron_holding::NeuronHolding;
use super::neuron_role::NeuronRole;
use super::specialisation::FeatureSpecialisation;
use super::spill_policy::SpillPolicy;

pub struct SpecialistSampler<'a>
{
	fs: &'a FeatureSpecialisation,
}

impl<'a> SpecialistSampler<'a>
{
	pub fn new(fs: &'a FeatureSpecialisation) -> Self
	{
		Self { fs }
	}

	fn map(&self) -> &FeatureMap
	{
		self.fs.map()
	}

	/// One draw: specialist with probability `specialist_fraction`.
	pub fn draw_role(&self, draw: &mut impl Draw) -> NeuronRole
	{
		match draw.bernoulli(self.fs.spec().specialist_fraction as f64)
		{
			true => NeuronRole::Specialist,
			false => NeuronRole::Generalist,
		}
	}

	/// A fresh neuron: its drawn role and its connections (unit quanta, width in [min, max]).
	pub fn fresh_neuron(&self, allowed: &AllowedUnits, draw: &mut impl Draw) -> Result<(NeuronRole, Vec<i64>), String>
	{
		self.fs.check_allowed(allowed)?;
		let role = self.draw_role(draw);
		Ok((role, self.fresh_with_role(role, allowed, draw)))
	}

	/// A fresh neuron of a given role (allowed already checked).
	pub fn fresh_with_role(&self, role: NeuronRole, allowed: &AllowedUnits, draw: &mut impl Draw) -> Vec<i64>
	{
		let mut holding = NeuronHolding::default();
		if let Some(anchor) = self.pick_anchor(&holding, role, allowed, draw)
		{
			self.take_unit(&mut holding, anchor, draw);
		}
		self.grow(&mut holding, role, allowed, draw);
		holding.bits().to_vec()
	}

	fn pick_anchor(&self, holding: &NeuronHolding, role: NeuronRole, allowed: &AllowedUnits, draw: &mut impl Draw) -> Option<usize>
	{
		let home_only = role == NeuronRole::Specialist;
		let home: Vec<usize> = allowed.home_units().filter(|&u| self.fits_new(holding, u, allowed, home_only)).collect();
		let weights: Vec<f64> = home.iter().map(|&u| self.map().weight(u)).collect();
		draw.pick_weighted(&weights).map(|i| home[i])
	}

	/// Adds whole steps by the role recipe until width >= min_bits (deepening when none fits).
	pub(super) fn grow(&self, holding: &mut NeuronHolding, role: NeuronRole, allowed: &AllowedUnits, draw: &mut impl Draw)
	{
		while holding.width() < self.fs.min_bits()
		{
			match self.next_step(holding, role, allowed, draw)
			{
				Step::Take(u) => self.take_unit(holding, u, draw),
				Step::Deepened => {}
				Step::NoUnit if self.deepen(holding, allowed, draw) => {}
				Step::NoUnit => break,
			}
		}
	}

	/// One growth step by the role recipe, applied: a new unit at quantum, or (DeepenFirst
	/// specialist with no correlated unit left) one more level on a held unit, or nothing. The
	/// mutation operators (add / swap) call this so they follow the same SpillPolicy as init.
	pub(super) fn step_once(&self, holding: &mut NeuronHolding, role: NeuronRole, allowed: &AllowedUnits, draw: &mut impl Draw)
	{
		if let Step::Take(u) = self.next_step(holding, role, allowed, draw)
		{
			self.take_unit(holding, u, draw);
		}
	}

	fn next_step(&self, holding: &mut NeuronHolding, role: NeuronRole, allowed: &AllowedUnits, draw: &mut impl Draw) -> Step
	{
		match role
		{
			NeuronRole::Specialist => self.next_specialist(holding, allowed, draw),
			NeuronRole::Generalist => Step::from(self.next_generalist(holding, allowed, draw)),
		}
	}

	/// True when `u`'s whole group is new to the neuron and its quanta fit under the cap and the
	/// cross budget (`home_only`: every member must be home, the specialist rule).
	fn fits_new(&self, holding: &NeuronHolding, u: usize, allowed: &AllowedUnits, home_only: bool) -> bool
	{
		let members = self.map().groups().members(u);
		if members.iter().any(|&m| holding.count(self.map(), m) > 0 || (home_only && !allowed.is_home(m)))
		{
			return false;
		}
		let cross: usize = members.iter().filter(|&&m| !allowed.is_home(m)).map(|&m| self.map().quantum(m)).sum();
		let budget_ok = holding.cross_bits(self.map(), allowed) + cross <= allowed.cross_budget_bits() || cross == 0;
		holding.width() + self.map().step_bits(u) <= self.fs.max_bits() && budget_ok
	}

	fn next_specialist(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw) -> Step
	{
		let cands: Vec<usize> = allowed.home_units().filter(|&u| self.fits_new(holding, u, allowed, true)).collect();
		let scores: Vec<f64> = cands.iter().map(|&u| self.affinity(holding, u)).collect();
		let floor = self.fs.spec().corr_floor as f64;
		let above: Vec<usize> = (0..cands.len()).filter(|&i| scores[i] > 0.0 && scores[i] >= floor).collect();
		if !above.is_empty()
		{
			let w: Vec<f64> = above.iter().map(|&i| scores[i]).collect();
			return Step::from(draw.pick_weighted(&w).map(|k| cands[above[k]]));
		}
		self.spill(holding, allowed, &cands, &scores, draw)
	}

	/// No correlated unit left. Spill: the best available unit. DeepenFirst: a held unit takes one
	/// more level first; spill only once every held unit is at its full allowed ladder (or the cap).
	/// Spill draws exactly what P1 drew (flag-default identity).
	fn spill(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, cands: &[usize], scores: &[f64], draw: &mut impl Draw) -> Step
	{
		match self.fs.spec().spill_policy
		{
			SpillPolicy::DeepenFirst if self.deepen(holding, allowed, draw) => Step::Deepened,
			_ => Step::from(self.best_available(cands, scores, draw)),
		}
	}

	/// No unit clears the floor: the candidates with the highest C, drawn by their weight prior.
	fn best_available(&self, cands: &[usize], scores: &[f64], draw: &mut impl Draw) -> Option<usize>
	{
		let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
		let tied: Vec<usize> = (0..cands.len()).filter(|&i| scores[i] == best).map(|i| cands[i]).collect();
		let w: Vec<f64> = tied.iter().map(|&u| self.map().weight(u)).collect();
		draw.pick_weighted(&w).map(|k| tied[k])
	}

	/// max over the held units h of C[h][u].
	fn affinity(&self, holding: &NeuronHolding, u: usize) -> f64
	{
		holding.units(self.map()).iter().map(|&(h, _)| self.fs.corr().get(h, u)).fold(0.0, f64::max)
	}

	fn next_generalist(&self, holding: &NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw) -> Option<usize>
	{
		let cands: Vec<usize> = (0..allowed.num_units()).filter(|&u| self.fits_new(holding, u, allowed, false)).collect();
		let w: Vec<f64> = cands.iter().map(|&u| self.map().weight(u)).collect();
		draw.pick_weighted(&w).map(|k| cands[k])
	}

	/// No new unit fits: one more allowed level on a held unit with spare ones (uniform among them).
	fn deepen(&self, holding: &mut NeuronHolding, allowed: &AllowedUnits, draw: &mut impl Draw) -> bool
	{
		let cross_room = holding.cross_bits(self.map(), allowed) < allowed.cross_budget_bits();
		let cands: Vec<usize> = holding
			.units(self.map())
			.into_iter()
			.filter(|&(u, c)| c < self.map().allowed_levels(u) && (allowed.is_home(u) || cross_room))
			.map(|(u, _)| u)
			.collect();
		if cands.is_empty() || holding.width() >= self.fs.max_bits()
		{
			return false;
		}
		let u = cands[draw.below(cands.len())];
		self.take_levels(holding, u, 1, draw);
		true
	}

	/// `u` and every unheld member of its co-occur group take their quantum.
	pub(super) fn take_unit(&self, holding: &mut NeuronHolding, u: usize, draw: &mut impl Draw)
	{
		for m in self.map().groups().members(u)
		{
			if holding.count(self.map(), m) == 0
			{
				self.take_levels(holding, m, self.map().quantum(m), draw);
			}
		}
	}

	/// Appends `k` allowed levels of unit `u` the neuron does not hold yet (mandatory sign levels
	/// first), in level order.
	pub(super) fn take_levels(&self, holding: &mut NeuronHolding, u: usize, k: usize, draw: &mut impl Draw)
	{
		let held = holding.held_levels(self.map(), u);
		let picker = LevelPicker::new(self.map().levels(), u, self.map().unit_size(u), self.fs.spec().level_spread);
		let bits: Vec<i64> = picker.pick(&held, k, draw).iter().map(|&l| self.map().unit_bits(u)[l]).collect();
		holding.append(&bits);
	}
}

/// One growth step's outcome (tightly-coupled helper of the sampler).
enum Step
{
	/// Take this unit (and its co-occur group) at quantum.
	Take(usize),
	/// A held unit already took one more level (DeepenFirst).
	Deepened,
	/// No new unit fits: the generic deepen-or-stop fallback.
	NoUnit,
}

impl From<Option<usize>> for Step
{
	fn from(unit: Option<usize>) -> Self
	{
		unit.map_or(Step::NoUnit, Step::Take)
	}
}
