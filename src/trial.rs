//! One try of a trick on the simulated robot, with or without surprises.

use crate::matrix::minus;
use crate::optimizer::Motion;
use crate::performer::{Performer, Skills};
use crate::robot::{GRAVITY, JOINTS, Robot};
use crate::side_view::{MOTORS, STATE};
use crate::simulator::{Ground, Motors, SOLE_CORNERS, STEP, Simulator};
use crate::trick::Plan;

/// How the world differs from what the plan expects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surprise {
    pub load: f64, // kg on the back of the torso
    /// Where the load is on the torso, forward and up, in m.
    pub load_place: [f64; 2],
    pub friction: f64,
    pub box_error: f64, // m that the box is higher than expected
    /// A shove to the chest in the air, forward and to the side, in Ns.
    pub shove: [f64; 2],
    /// Time that the floor takes to push back, in s. 0 is a firm floor.
    pub softness: f64,
}

impl Surprise {
    pub const NONE: Surprise = Surprise {
        load: 0.0,
        load_place: USUAL_LOAD_PLACE,
        friction: 0.8,
        box_error: 0.0,
        shove: [0.0; 2],
        softness: 0.0,
    };

    /// The robot with its load.
    pub fn loaded(&self, robot: &Robot) -> Robot {
        let [forward, up] = self.load_place;
        with_load(robot, self.load, [forward, 0.0, up])
    }
}

/// On the back, at the height of the chest.
pub const USUAL_LOAD_PLACE: [f64; 2] = [-0.12, 0.2];

pub fn with_load(robot: &Robot, load: f64, place: [f64; 3]) -> Robot {
    let mut loaded = robot.clone();
    if load != 0.0 {
        loaded.load(loaded.link("torso_link"), load, &place);
    }
    loaded
}

pub struct Trial {
    pub simulator: Simulator,
    /// The robot as the controller knows it.
    known: Robot,
    performer: Performer,
    shove: [f64; 2],
    shove_at: f64,
    pub fallen: bool,
}

const SHOVE_SECONDS: f64 = 0.05;
pub const TRIAL_SECONDS: f64 = 4.5;

impl Trial {
    /// `known` is the robot that the controller and the plan expect.
    pub fn new(
        robot: &Robot,
        known: &Robot,
        plan: &Plan,
        solved: &Motion<STATE, MOTORS>,
        skills: Skills,
        surprise: &Surprise,
    ) -> Trial {
        let loaded = surprise.loaded(robot);
        let height = plan.trick.landing_height;
        let ground = Ground { friction: surprise.friction, ..Ground::FLAT }
            .soft(surprise.softness, robot.mass());
        let ground = if height > 0.0 {
            Ground {
                box_front: plan.box_front(),
                box_height: height + surprise.box_error,
                ..ground
            }
        } else {
            ground
        };
        let performer = Performer::new(known, plan, solved.clone(), skills);
        let start = performer.ready();
        let middle = 0.5 * (plan.takeoff() + plan.touchdown()) as f64 * crate::trick::STEP;
        Trial {
            simulator: Simulator::new(loaded, start, ground, Motors::TYPICAL),
            known: known.clone(),
            performer,
            shove: surprise.shove,
            shove_at: middle,
            fallen: false,
        }
    }

    pub fn step(&mut self) {
        let simulator = &mut self.simulator;
        let shoved = (self.shove_at..self.shove_at + SHOVE_SECONDS).contains(&simulator.time);
        let force = self.shove.map(|push| if shoved { push / SHOVE_SECONDS } else { 0.0 });
        simulator.outside_force = [force[0], force[1], 0.0];
        let torques: [f64; JOINTS] =
            self.performer.torques(&self.known, &simulator.state, simulator.feet_load(), STEP);
        simulator.step(&torques);
        self.fallen |= simulator.has_fallen();
    }

    /// Whether the robot is still on its feet at the end.
    pub fn lands(mut self) -> bool {
        while self.simulator.time < TRIAL_SECONDS && !self.fallen {
            self.step();
        }
        !self.fallen
    }

    /// Where the robot would come to a stop over its feet, forward of the middle of the soles, in
    /// m. Beyond either end of the soles it has to fall or step.
    pub fn balance_point(&self) -> f64 {
        let Simulator { robot, state, bumpers, .. } = &self.simulator;
        let pose = robot.pose(state);
        let (center, _) = robot.center_and_spin(state, &pose);
        let mut later = *state;
        later.advance(STEP);
        let (next, _) = robot.center_and_spin(&later, &robot.pose(&later));
        let speed = minus(&next, &center)[0] / STEP;
        let soles = &bumpers[..SOLE_CORNERS];
        let place = |corner: usize| pose.in_world(soles[corner].link, &soles[corner].place);
        let middle = (0..SOLE_CORNERS).map(|corner| place(corner)[0]).sum::<f64>() / 8.0;
        let floor = (0..SOLE_CORNERS).map(|corner| place(corner)[2]).sum::<f64>() / 8.0;
        let height = (center[2] - floor).max(0.0); // in a flip the feet are above it
        center[0] - middle + speed * (height / GRAVITY).sqrt()
    }

    /// Angle in rad by which the flip axis is turned away from level.
    pub fn twist(&self) -> f64 {
        let rotation = &self.simulator.state.rotation;
        rotation[(1, 0)].hypot(rotation[(1, 2)])
    }
}
