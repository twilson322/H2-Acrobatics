//! What the robot does before it jumps: it stands still to feel its load and the floor, and then
//! rehearses a few plans in its own simulator until one lands every time.

use crate::matrix::minus;
use crate::optimizer::{Motion, Report};
use crate::performer::{Performer, Skills};
use crate::robot::Robot;
use crate::side_view::{MOTORS, STATE, SideView};
use crate::trial::{Surprise, Trial, USUAL_LOAD_PLACE, with_load};
use crate::trick::{Plan, THOROUGH, Trick};

/// What standing still on its foot sensors tells the robot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feel {
    pub load: f64,     // kg more than the robot itself
    pub forward: f64,  // m by which the load moves the balance point
    pub softness: f64, // s that the floor takes to push back, from how far it gives
}

impl Feel {
    pub const NOTHING: Feel = Feel { load: 0.0, forward: 0.0, softness: 0.0 };

    /// A measurement with these errors: in kg, in m, and as a share of the softness.
    pub fn of(robot: &Robot, surprise: &Surprise, errors: [f64; 3]) -> Feel {
        let loaded = surprise.loaded(robot);
        Feel {
            load: loaded.mass() - robot.mass() + errors[0],
            forward: balance_point(&loaded) - balance_point(robot) + errors[1],
            softness: surprise.softness * (1.0 + errors[2]),
        }
    }

    /// The robot with the load that it feels. How high the load sits does not show while standing,
    /// so it takes the usual height.
    fn believed(&self, robot: &Robot) -> Robot {
        const NOTICED: f64 = 0.3; // kg
        const FARTHEST: f64 = 0.3; // m
        if self.load.abs() < NOTICED {
            return robot.clone();
        }
        let mass = robot.mass() + self.load;
        let place = balance_point(robot) + mass / self.load * self.forward;
        let [_, up] = USUAL_LOAD_PLACE;
        with_load(robot, self.load, [place.clamp(-FARTHEST, FARTHEST), 0.0, up])
    }
}

/// Where the standing robot's center of mass is, forward of its pelvis, in m.
fn balance_point(robot: &Robot) -> f64 {
    let hop = Trick { flips: 0.0, rise: 0.3, distance: 0.0, landing_height: 0.0 };
    let plan = Plan::new(&SideView::of(robot), hop);
    let state = Performer::new(robot, &plan, plan.idle(), Skills::ALL).ready();
    let (center, _) = robot.center_and_spin(&state, &robot.pose(&state));
    minus(&center, &state.position)[0]
}

/// Everything the robot needs to jump.
pub struct Prepared {
    pub known: Robot,
    pub plan: Plan,
    pub motion: Motion<STATE, MOTORS>,
    pub report: Report,
    /// Rehearsals in which the chosen plan landed.
    pub landed: usize,
}

/// How much higher or lower the robot goes if a plan does not land, in the order it tries, in m.
const CHANGES: [f64; 7] = [0.0, 0.05, -0.05, 0.10, -0.10, 0.15, -0.15];
const LOWEST: f64 = 0.10; // smallest rise above the landing, in m
const POSSIBLE: f64 = 0.02; // largest broken limit of a plan that the robot can do
pub const REHEARSALS: usize = 5;

/// Small troubles that a plan has to put up with: shoves in the air in Ns, a slippery floor, a box
/// that is a little lower or higher, and a floor that gives more or less than it seemed.
fn troubles(feel: &Feel, with_box: bool) -> [Surprise; REHEARSALS] {
    let trouble = |shove, friction, lift, give| Surprise {
        shove,
        friction,
        box_error: if with_box { lift } else { 0.0 },
        softness: give * feel.softness,
        ..Surprise::NONE
    };
    [
        trouble([0.0, 0.0], 0.8, 0.0, 1.0),
        trouble([8.0, 8.0], 0.8, 0.02, 1.4),
        trouble([-8.0, -8.0], 0.8, -0.02, 0.6),
        trouble([8.0, -8.0], 0.55, -0.02, 1.4),
        trouble([-8.0, 8.0], 0.55, 0.02, 0.6),
    ]
}

/// Plans a trick for the robot as it feels, and rehearses higher and lower versions until one
/// lands every time. Without that it takes the version that landed most often.
pub fn prepare(robot: &Robot, feel: &Feel, trick: Trick, skills: Skills) -> Prepared {
    let known = feel.believed(robot);
    let side = SideView::of(&known);
    let troubles = troubles(feel, trick.landing_height > 0.0);
    let mut best: Option<Prepared> = None;
    for change in CHANGES {
        let rise = trick.rise + change;
        if best.is_some() && rise < trick.landing_height + LOWEST {
            continue;
        }
        let plan = Plan::new(&side, Trick { rise, ..trick });
        let (optimizer, report) = plan.solve(&THOROUGH);
        if best.is_some() && report.worst_limit > POSSIBLE {
            continue;
        }
        let motion = optimizer.motion;
        let lands = |trouble: &&Surprise| {
            Trial::new(&known, &known, &plan, &motion, skills, trouble).lands()
        };
        let landed = troubles.iter().filter(lands).count();
        if best.as_ref().is_none_or(|best| landed > best.landed) {
            best = Some(Prepared { known: known.clone(), plan, motion, report, landed });
        }
        if landed == REHEARSALS {
            break;
        }
    }
    best.expect("the first plan is always kept")
}
