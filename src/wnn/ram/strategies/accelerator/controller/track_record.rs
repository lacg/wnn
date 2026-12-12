//! CTRL-146 (ABI 90): one episode's tracking RECORD as every CPU host keeps it — the TRACK_SINK-float
//! tracking sink (ref_table::TrackEpisode, unchanged; 8 floats since ABI 94's Σe3) plus, ONLY when the scorer's reference carries
//! a waypoint mission, the mission record (mission_record.rs) fed the same post-step samples and
//! stopped at the same D7 crash. Without a mission the record IS the TrackEpisode: `flat` is its
//! TRACK_SINK floats, every host's sink byte-identical to ABI 89 (pinned by the flag-off tests).
//!
//! Field reads (`crashed`, `crash_step`, ...) go to the TrackEpisode through Deref; the mutating
//! calls (`sample`, `crash`) are this type's own so the mission can never be skipped.

use std::ops::Deref;

use crate::mission_record::MissionRecord;
use crate::ref_table::TrackEpisode;

#[derive(Clone, Debug)]
pub(crate) struct TrackRecord
{
	te: TrackEpisode,
	mission: Option<MissionRecord>,
}

impl Deref for TrackRecord
{
	type Target = TrackEpisode;

	fn deref(&self) -> &TrackEpisode
	{
		&self.te
	}
}

impl TrackRecord
{
	pub(crate) fn new(mission: Option<MissionRecord>) -> Self
	{
		TrackRecord { te: TrackEpisode::default(), mission }
	}

	/// TrackEpisode::sample, then (when it is a flown, non-crash sample) the mission's.
	pub(crate) fn sample(&mut self, step: usize, d: [f64; 3], in_window: bool, crash_m: f64) -> bool
	{
		let ok = self.te.sample(step, d, in_window, crash_m);
		if ok
		{
			if let Some(m) = self.mission.as_mut()
			{
				m.sample(step, d);
			}
		}
		ok
	}

	pub(crate) fn crash(&mut self, step: usize)
	{
		self.te.crash(step);
	}

	/// The episode's sink floats: the TRACK_SINK tracking floats, then the mission record when armed.
	pub(crate) fn flat(&self) -> Vec<f64>
	{
		let mut v = self.te.flat().to_vec();
		if let Some(m) = self.mission.as_ref()
		{
			v.extend(m.flat());
		}
		v
	}
}
