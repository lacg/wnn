//! `map_indexed` — run `f(i)` for i in 0..n, results in index order: sequentially on THIS thread
//! when `threads == 1` (a caller's per-thread counters — e.g. the controller's teacher guard —
//! then see every call), else on a private pool of `threads` workers.

use rayon::prelude::*;

pub fn map_indexed<T: Send>(threads: usize, n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Result<Vec<T>, String>
{
	if threads <= 1
	{
		return Ok((0..n).map(f).collect());
	}
	let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| format!("CTRL-147 thread pool: {e}"))?;
	Ok(pool.install(|| (0..n).into_par_iter().map(f).collect()))
}
