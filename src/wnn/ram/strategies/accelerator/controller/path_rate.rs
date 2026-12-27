//! CTRL-187 (27/12/2026): the roll/pitch rate the TARGET PATH itself needs, and how far the aircraft's own rate is from it.
//!
//! A multirotor accelerates along its thrust axis, so following a path with acceleration a needs the thrust axis along a + g:
//!   z_path = (a_x, a_y, g) / |.|,   ż_path = (j - z_path (z_path . j)) / |.|,   j = (da_x/dt, da_y/dt, 0).
//! Geometry of the reference only: no controller, no gain, no drag, no teacher. The aircraft's own thrust axis turns at
//! ż = R (q, -p, 0) (body rates p, q). `rate_error` = |ż - ż_path|, compared in the BODY frame, so the heading cannot move it;
//! where the path needs nothing (a hold: no reference, or a zero one) it is the roll/pitch rate |(p, q)| itself, bit for bit.

use crate::ref_table::RefTable;

/// Half-width (rows) of the central difference that reads the path's jerk from the f32 table: 5 rows = 10 ms at 1 ms.
const JERK_HALF: usize = 5;

/// ż_path (world frame, rad/s) at row `k` of the reference.
pub(crate) fn path_axis_rate(tab: &RefTable, k: usize, dt: f32, gravity: f32) -> [f32; 3]
{
	let k = k.min(tab.len() - 1);
	let (lo, hi) = (k.saturating_sub(JERK_HALF), (k + JERK_HALF).min(tab.len() - 1));
	let (r, a, b) = (tab.row(k), tab.row(lo), tab.row(hi));
	let span = (hi - lo) as f32 * dt;
	let j = [(b[4] - a[4]) / span, (b[5] - a[5]) / span];
	let n = (r[4] * r[4] + r[5] * r[5] + gravity * gravity).sqrt();
	let z = [r[4] / n, r[5] / n, gravity / n];
	let along = z[0] * j[0] + z[1] * j[1];
	[(j[0] - z[0] * along) / n, (j[1] - z[1] * along) / n, -z[2] * along / n]
}

/// |ż - ż_path| (rad/s) of an aircraft with body rates `omega` and attitude `q` (w, x, y, z; body to world).
pub(crate) fn rate_error(omega: [f32; 3], q: [f32; 4], path: [f32; 3]) -> f32
{
	let [w, x, y, z] = q;
	// R^T ż_path
	let b = [
		(1.0 - 2.0 * (y * y + z * z)) * path[0] + 2.0 * (x * y + w * z) * path[1] + 2.0 * (x * z - w * y) * path[2],
		2.0 * (x * y - w * z) * path[0] + (1.0 - 2.0 * (x * x + z * z)) * path[1] + 2.0 * (y * z + w * x) * path[2],
		2.0 * (x * z + w * y) * path[0] + 2.0 * (y * z - w * x) * path[1] + (1.0 - 2.0 * (x * x + y * y)) * path[2],
	];
	let (ex, ey) = (omega[1] - b[0], omega[0] + b[1]);   // ż = (q, -p, 0) in the body; the sign of ey is squared away
	(ey * ey + ex * ex + b[2] * b[2]).sqrt()
}
