//! R2's CENTRED eligibility, in exact integers (docs/ctrl147_r2_prereg.md §2.1).
//!
//! Arm R votes ±w toward (fired XOR A<0): the eligibility is (2·fired − 1), whose mean under "this
//! cell does not matter" is (2p − 1)·sign(A) ≠ 0 whenever the cell's fire probability p ≠ ½
//! (QUAD WEAK_TRUE p = 0.75; BINARY p = 1 − ε or ε). Per iteration that bias is noise R discards;
//! ACCUMULATED it is a deterministic drift that would dominate the signal. R2 therefore uses the
//! REINFORCE / A_R-P score (fired − p), which has mean 0 under the null exactly.
//!
//! Integer form, per (episode, cell): with sw = ±w the signed vote weight of a visit (sign of A,
//! w = vote_weight as R), the episode's evidence is
//!     x = Σ sw·(fired·D − p_D) = D·F − p_D·W,   F = Σ sw·fired,  W = Σ sw,
//! where D = ELIGIBILITY_SCALE and p_D = round(p·D). The memory is frozen during the iteration, so
//! p is constant per (episode, cell) and x is exact. |p − p_D/D| ≤ 2^-17: the residual null drift
//! is ≤ 1e-5 of a vote, ~0.3 % of the expected per-visit signal.

/// D: the fixed-point scale of the fire probability (2^16).
pub const ELIGIBILITY_SCALE: i64 = 1 << 16;

/// p_D = round(p·D) of a fire probability p ∈ [0, 1].
#[inline]
pub fn scaled_fire_prob(p: f32) -> i64
{
	(p as f64 * ELIGIBILITY_SCALE as f64).round() as i64
}

/// One (episode, cell) evidence x = D·F − p_D·W (module doc).
#[inline]
pub fn centered_evidence(fired_w: i64, signed_w: i64, p_scaled: i64) -> i64
{
	ELIGIBILITY_SCALE * fired_w - p_scaled * signed_w
}
