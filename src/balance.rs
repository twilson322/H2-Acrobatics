//! What the plan cannot see, because it looks at the robot from the side: twisting in the air,
//! tipping sideways, and the speed that a landing takes away.

use crate::limbs::{Stance, pitch_of, pitched};
use crate::matrix::times;
use crate::robot::State;
use crate::side_view::{ANKLE, HIP, Shape};
use crate::space::{Vec3, norm, rotation_about, rotation_vector};

const LEG_LENGTH: f64 = 0.8; // m from the hip to the sole while landing

/// Turns of the flip axis away from level: toward the front, then upward.
fn flip_axis_error(state: &State) -> (f64, f64) {
    (state.rotation[(1, 0)], state.rotation[(1, 2)])
}

/// Sideways bend of the waist that keeps a flip from turning into a twist.
///
/// A flip spins about the robot's middle axis of inertia, and such a spin is unstable. Bending the
/// waist moves mass off the flip axis, which steers the axis back. `spin` is in rad/s.
pub fn waist_bend(state: &State, spin: f64) -> f64 {
    const BY_LEAN: f64 = -4.0;
    const BY_TURN: f64 = -9.0; // rad/s
    const MOST: f64 = 0.3; // rad
    let (turn, lean) = flip_axis_error(state);
    (BY_LEAN * lean + BY_TURN * turn / spin).clamp(-MOST, MOST)
}

/// Turns the legs so that they stand straight in the world while the body above them does not, and
/// leans them against a sideways drift. `share` fades it in.
pub fn square_stance(state: &State, share: f64) -> Stance {
    const FORWARD: Vec3 = [1.0, 0.0, 0.0];
    const DRIFT_SECONDS: f64 = 0.15;
    const MOST_TILT: f64 = 0.2; // rad
    const MOST_TURN: f64 = 0.35; // rad
    let tilt = (DRIFT_SECONDS * state.rates[1] / LEG_LENGTH).clamp(-MOST_TILT, MOST_TILT);
    let upright = pitched(pitch_of(&state.rotation));
    let straight = &(&state.rotation.transposed() * &rotation_about(&FORWARD, tilt)) * &upright;
    let turn = rotation_vector(&straight);
    let angle = share * norm(&turn).min(MOST_TURN);
    if angle < 1e-9 {
        return Stance::straight();
    }
    let axis = times(&turn, 1.0 / norm(&turn));
    Stance { legs: rotation_about(&axis, angle), sole_tilt: -share * tilt }
}

/// Moves the feet forward for a landing. The impact stops the hips earlier than the plan expects,
/// and without this the robot ends up on its toes. A body that has turned `lag` rad too little
/// falls forward even more, so its feet have to go further.
pub fn reach_forward(shape: &mut Shape, share: f64, lag: f64) {
    const REACH: f64 = 0.14; // m
    const BY_LAG: f64 = 0.7; // m/rad
    const MOST_EXTRA: f64 = 0.12; // m
    let reach = REACH + (BY_LAG * lag).clamp(-MOST_EXTRA, MOST_EXTRA);
    let swing = share * reach / LEG_LENGTH;
    shape[HIP] -= swing;
    shape[ANKLE] += swing;
}

pub fn env(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
