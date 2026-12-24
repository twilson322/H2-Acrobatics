//! Plans jumps and flips for a full-size humanoid, and lands them on a simulated one.

// Matrix code reads best with the same index names on both sides.
#![allow(clippy::needless_range_loop)]

pub mod balance;
pub mod bridge;
pub mod dual;
pub mod limbs;
pub mod matrix;
pub mod optimizer;
pub mod performer;
pub mod rehearsal;
pub mod robot;
pub mod side_view;
pub mod simulator;
pub mod space;
pub mod trial;
pub mod trick;
pub mod urdf;
