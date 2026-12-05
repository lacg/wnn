//! CTRL-117 (ABI 85, Luiz 05/12/2026, `--track-att-ref led|now`): which reference acceleration
//! the G5 ATTITUDE-ERROR reference under tracking is evaluated with.
//!
//! The G5 reference (track_g5.rs) is the tracking law's tilt — the exact thrust-vector map of
//!   a = (a_ff + ωn²·e) + 2ζωn·ev,   e / ev at row k.
//! `Led` (the default, every ABI ≤ 84 result): a_ff = a(k + lead) + k_d·v(k + lead) — the
//! teacher's Amendment-1 feed-forward, τ = 0.15 s ahead. A perfect tracker whose tilt chain
//! needs ~τ to realise the thrust it commands is then charged the tilt CHANGE over τ as attitude
//! error (12° mean at T = 3.5 s, 3.6° at 5.5, 0.2° at 15): a structural penalty that rewards
//! tilting early. `Now`: a_ff = a(k) + k_d·v(k) — the tilt the reference trajectory needs at the
//! instant it is scored; a perfect tracker scores 0.
//!
//! Only the METRIC reference moves. The student's observation (its ar rows = a(k + lead), the
//! --obs-tilt-ref-err law) and the teacher's law / DAgger labels keep the lead: the feed-forward
//! is what a controller needs to command early; the error is what it achieved.

/// The G5 tracking reference's feed-forward row (see the module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrackAttRef
{
	/// a(k + lead): the teacher's led feed-forward (ABI ≤ 84).
	#[default]
	Led,
	/// a(k): the reference trajectory's own tilt at the scored instant.
	Now,
}

impl TrackAttRef
{
	/// The kwarg / CLI spelling: "led" | "now".
	pub fn parse(s: &str) -> Result<TrackAttRef, String>
	{
		match s
		{
			"led" => Ok(TrackAttRef::Led),
			"now" => Ok(TrackAttRef::Now),
			_ => Err(format!("track_att_ref {s:?}: need \"led\" (a(t + lead), the default) or \"now\" (a(t))")),
		}
	}

	pub fn as_str(self) -> &'static str
	{
		match self
		{
			TrackAttRef::Led => "led",
			TrackAttRef::Now => "now",
		}
	}

	/// Rows past row k the G5 feed-forward reads, for a table built with `lead` rows of lead.
	#[inline]
	pub fn ff_rows(self, lead: usize) -> usize
	{
		match self
		{
			TrackAttRef::Led => lead,
			TrackAttRef::Now => 0,
		}
	}
}

#[cfg(test)]
mod tests
{
	use super::*;

	#[test]
	fn parses_both_spellings_and_refuses_the_rest()
	{
		assert_eq!(TrackAttRef::default(), TrackAttRef::Led);
		for m in [TrackAttRef::Led, TrackAttRef::Now]
		{
			assert_eq!(TrackAttRef::parse(m.as_str()), Ok(m));
		}
		assert!(TrackAttRef::parse("lead").is_err() && TrackAttRef::parse("").is_err());
		assert_eq!((TrackAttRef::Led.ff_rows(150), TrackAttRef::Now.ff_rows(150)), (150, 0));
	}
}
