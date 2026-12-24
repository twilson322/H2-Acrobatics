//! Carries out a plan on the full robot, a thousand times a second.

use crate::balance::{reach_forward, square_stance, waist_bend};
use crate::limbs::{Limbs, Stance};
use crate::matrix::{minus, plus};
use crate::optimizer::Motion;
use crate::robot::{DOF, JOINTS, Joints, Robot, State};
use crate::side_view::{FREE, MOTORS, PITCH, STATE, Shape, SideState};
use crate::space::rotation_about;
use crate::trick::{Plan, STEP};

/// What the robot does beyond holding every joint to its planned angle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Skills {
    /// Corrects the whole motion with the gains that come with the plan.
    pub feedback: bool,
    /// Bends the waist against twisting and squares the legs to the ground.
    pub steering: bool,
    /// Reaches forward with the feet before a flip lands.
    pub reaching: bool,
}

impl Skills {
    pub const ALL: Skills = Skills { feedback: true, steering: true, reaching: true };
    pub const NONE: Skills = Skills { feedback: false, steering: false, reaching: false };
}

pub struct Performer {
    limbs: Limbs,
    waist_roll: usize,
    most_torque: Joints,
    motion: Motion<STATE, MOTORS>,
    takeoff: usize,
    touchdown: usize,
    /// Average speed of the flip in rad/s.
    spin: f64,
    skills: Skills,
    /// Seconds into the plan. It waits or skips ahead if the ground comes late or early.
    clock: f64,
    seen: SideState,
    reference: Joints,
}

const JOINT_STIFFNESS: f64 = 7.0; // share of a joint's most torque, per rad
const JOINT_DAMPING: f64 = 0.18; // the same, per rad/s
const TOUCH: f64 = 150.0; // N on both feet that count as a landing
/// The gains fade toward the end of a plan, so the robot keeps those from this many steps earlier.
const LASTING_GAINS: usize = 60;
/// Shares of the flight between which the legs get ready to land.
const GET_READY: [f64; 2] = [0.6, 0.9];

impl Performer {
    /// Takes a solved plan and works out how to correct errors while following it.
    pub fn new(
        robot: &Robot,
        plan: &Plan,
        solved: Motion<STATE, MOTORS>,
        skills: Skills,
    ) -> Performer {
        let limbs = Limbs::of(robot);
        let start = solved.states[0];
        let mut reference = [0.0; JOINTS];
        limbs.pose(&shape_of(&start), &Stance::straight(), &mut reference);
        let (takeoff, touchdown) = (plan.takeoff(), plan.touchdown());
        let flight = (touchdown - takeoff) as f64 * STEP;
        Performer {
            limbs,
            waist_roll: robot.joint("waist_roll_joint"),
            most_torque: std::array::from_fn(|joint| robot.links[joint + 1].most_torque),
            motion: plan.follow(solved),
            takeoff,
            touchdown,
            spin: plan.trick.flips * std::f64::consts::TAU / flight,
            skills,
            clock: 0.0,
            seen: start,
            reference,
        }
    }

    /// The full robot at the start of the plan.
    pub fn ready(&self) -> State {
        let start = &self.motion.states[0];
        State {
            position: [start[0], 0.0, start[1]],
            rotation: rotation_about(&[0.0, 1.0, 0.0], start[2]),
            joints: self.reference,
            rates: [0.0; DOF],
        }
    }

    pub fn torques(
        &mut self,
        robot: &Robot,
        state: &State,
        feet_load: [f64; 2],
        seconds: f64,
    ) -> Joints {
        self.keep_time(feet_load[0] + feet_load[1] > TOUCH, seconds);
        self.seen = self.limbs.seen(state, &robot.pose(state), &self.seen);
        let (step, share) = self.step_now();
        let planned = self.planned(step, share);
        let mut torques = self.motion.controls[step];
        if self.skills.feedback {
            let gains = &self.motion.gains[step.min(self.motion.gains.len() - LASTING_GAINS)];
            torques = plus(&torques, &gains.times(&minus(&self.seen, &planned)));
        }
        self.update_reference(state, &planned);
        let rates = self.limbs.rates(&self.reference, &rates_of(&planned));
        let mut out = self.limbs.torques(&state.joints, &torques);
        for joint in 0..JOINTS {
            let hold = JOINT_STIFFNESS * (self.reference[joint] - state.joints[joint])
                + JOINT_DAMPING * (rates[joint] - state.rates[6 + joint]);
            out[joint] += self.most_torque[joint] * hold;
        }
        out
    }

    fn keep_time(&mut self, touches: bool, seconds: f64) {
        let touchdown = self.touchdown as f64 * STEP;
        let halfway = 0.5 * (self.takeoff as f64 * STEP + touchdown);
        let next = self.clock + seconds;
        self.clock = if self.clock <= halfway || self.clock >= touchdown {
            next
        } else if touches {
            touchdown
        } else {
            next.min(touchdown - 1e-9)
        };
    }

    /// Step of the plan and how much of it has passed. The landing itself takes no time, so steps
    /// after it start one step earlier.
    fn step_now(&self) -> (usize, f64) {
        let place = self.clock / STEP;
        let step = place.floor() as usize;
        let step = if step >= self.touchdown { step + 1 } else { step };
        let last = self.motion.controls.len() - 1;
        if step >= last { (last, 0.0) } else { (step, place.fract()) }
    }

    fn planned(&self, step: usize, share: f64) -> SideState {
        let (now, next) = (&self.motion.states[step], &self.motion.states[step + 1]);
        std::array::from_fn(|k| now[k] + share * (next[k] - now[k]))
    }

    /// Share of the flight that has passed, while there is one.
    fn flown(&self) -> Option<f64> {
        let steps = self.clock / STEP - self.takeoff as f64;
        let share = steps / (self.touchdown - self.takeoff) as f64;
        (share > 0.0 && share < 1.0).then_some(share)
    }

    fn update_reference(&mut self, state: &State, planned: &SideState) {
        let mut shape = shape_of(planned);
        let flips = self.spin != 0.0;
        let flown = self.flown();
        let readiness = flown.map_or(1.0, |share| {
            ((share - GET_READY[0]) / (GET_READY[1] - GET_READY[0])).clamp(0.0, 1.0)
        });
        if self.skills.reaching && flips && flown.is_some() {
            reach_forward(&mut shape, readiness, self.seen[PITCH] - planned[PITCH]);
        }
        let mut stance = Stance::straight();
        if self.skills.steering {
            stance = square_stance(state, readiness);
            self.reference[self.waist_roll] =
                if flips && flown.is_some() { waist_bend(state, self.spin) } else { 0.0 };
        }
        self.limbs.pose(&shape, &stance, &mut self.reference);
    }
}

fn shape_of(state: &SideState) -> Shape {
    std::array::from_fn(|k| state[k])
}

fn rates_of(state: &SideState) -> Shape {
    std::array::from_fn(|k| state[FREE + k])
}
