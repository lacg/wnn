//! GA-Memory cell-value operators (paradigm B): since WNN-15 a2 the cores live in
//! `ram_core::learn` (memory_values.rs — one implementation for every substrate); this module keeps
//! the controller's layer tags and re-exports them for the pyfunction wrappers and genome_cells.rs.
//! Bit identity across the move: controller/wnn15_g_v1_pins.rs.

pub use ram_core::learn::{crossover_values, crossover_values_keyed, mutate_values, random_values};

/// Layer tags, so the state and output layers of one genome never share draw
/// coordinates.
pub const LAYER_STATE: u64 = 0;
pub const LAYER_OUTPUT: u64 = 1;
