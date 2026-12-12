//! `EpisodeOutcome` — one episode's summary as its substrate scores it: the return, the paid
//! decisions, and whether the episode was lost (the substrate's own loss rule).

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpisodeOutcome
{
	pub ret: f64,
	pub decisions: u32,
	pub lost: bool,
}
