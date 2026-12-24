//! Plain functions for programs in other languages: the web page and the check against MuJoCo.
//!
//! All numbers go through one shared list. Callers write their inputs to it, call a function, and
//! read the answer from the same place.

use std::cell::RefCell;

use crate::matrix::Matrix;
use crate::optimizer::{Motion, Report};
use crate::performer::{Performer, Skills};
use crate::rehearsal::{Feel, prepare};
use crate::robot::{JOINTS, Robot, State};
use crate::side_view::{MOTORS, STATE, SideView};
use crate::simulator::STEP;
use crate::trial::{Surprise, TRIAL_SECONDS, Trial};
use crate::trick::{Plan, THOROUGH, Trick};

/// Time, pelvis position and rotation, joints, load on each foot, balance point, twist, fallen.
pub const FRAME: usize = 1 + 3 + 9 + JOINTS + 2 + 1 + 1 + 1;
const STEPS_PER_FRAME: usize = 10;
const FRAMES: usize = (TRIAL_SECONDS / STEP) as usize / STEPS_PER_FRAME;

struct Stage {
    robot: Robot,
    side: SideView,
    planned: Option<(Plan, Motion<STATE, MOTORS>)>,
    /// The robot as the controller knows it.
    known: Robot,
    performer: Option<Performer>,
    shared: Vec<f64>,
}

thread_local! {
    static STAGE: RefCell<Stage> = RefCell::new(Stage::new());
}

impl Stage {
    fn new() -> Stage {
        let robot =
            Robot::read(include_str!("../model/h2.urdf")).expect("the built-in model is valid");
        let side = SideView::of(&robot);
        let shared = vec![0.0; FRAME * (FRAMES + 1)];
        Stage { known: robot.clone(), robot, side, planned: None, performer: None, shared }
    }

    fn plan(&mut self, trick: Trick) -> Report {
        let plan = Plan::new(&self.side, trick);
        let (optimizer, report) = plan.solve(&THOROUGH);
        self.planned = Some((plan, optimizer.motion));
        self.known = self.robot.clone();
        report
    }

    fn prepare(&mut self, trick: Trick, feel: &Feel) -> Report {
        let prepared = prepare(&self.robot, feel, trick, Skills::ALL);
        self.planned = Some((prepared.plan, prepared.motion));
        self.known = prepared.known;
        prepared.report
    }

    fn describe_plan(&mut self, report: &Report) -> f64 {
        if let Some((plan, _)) = &self.planned {
            let seconds = |step: usize| step as f64 * crate::trick::STEP;
            self.shared[..5].copy_from_slice(&[
                report.iterations as f64,
                seconds(plan.takeoff()),
                seconds(plan.touchdown()),
                plan.box_front(),
                plan.trick.rise,
            ]);
        }
        report.worst_limit
    }

    fn perform(&mut self, surprise: &Surprise, skills: Skills) -> usize {
        let Some((plan, motion)) = &self.planned else { return 0 };
        let mut trial = Trial::new(&self.robot, &self.known, plan, motion, skills, surprise);
        for index in 0..=FRAMES {
            let start = index * FRAME;
            write_frame(&trial, &mut self.shared[start..start + FRAME]);
            for _ in 0..STEPS_PER_FRAME {
                trial.step();
            }
        }
        FRAMES + 1
    }

    fn state(&self) -> State {
        let from = |first: usize| &self.shared[first..];
        State {
            position: std::array::from_fn(|k| from(0)[k]),
            rotation: Matrix(std::array::from_fn(|row| {
                std::array::from_fn(|k| from(3)[3 * row + k])
            })),
            joints: std::array::from_fn(|k| from(12)[k]),
            rates: std::array::from_fn(|k| from(12 + JOINTS)[k]),
        }
    }
}

fn write_frame(trial: &Trial, out: &mut [f64]) {
    let state = &trial.simulator.state;
    let rotation = state.rotation.0.iter().flatten();
    let extras = trial.simulator.feet_load().into_iter().chain([
        trial.balance_point(),
        trial.twist(),
        f64::from(trial.fallen),
    ]);
    let values = std::iter::once(trial.simulator.time)
        .chain(state.position)
        .chain(rotation.copied())
        .chain(state.joints)
        .chain(extras);
    for (place, value) in out.iter_mut().zip(values) {
        *place = value;
    }
}

fn skills_from(bits: u32) -> Skills {
    Skills { feedback: bits & 1 > 0, steering: bits & 2 > 0, reaching: bits & 4 > 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn shared_numbers() -> *mut f64 {
    STAGE.with_borrow_mut(|stage| stage.shared.as_mut_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn numbers_per_frame() -> usize {
    FRAME
}

/// Name of a joint in the order of the shared list. Writes one letter code per number and answers
/// with the length.
#[unsafe(no_mangle)]
pub extern "C" fn joint_name(joint: usize) -> usize {
    STAGE.with_borrow_mut(|stage| {
        let name = &stage.robot.links[joint + 1].joint;
        for (place, letter) in stage.shared.iter_mut().zip(name.bytes()) {
            *place = f64::from(letter);
        }
        name.len()
    })
}

/// Plans a trick. Answers with the worst broken limit, which is above 0.02 if the robot cannot do
/// it. Then come the number of tries, the times of takeoff and touchdown, the front of the box, and
/// how far the body rises.
#[unsafe(no_mangle)]
pub extern "C" fn plan_trick(flips: f64, rise: f64, distance: f64, landing_height: f64) -> f64 {
    STAGE.with_borrow_mut(|stage| {
        let report = stage.plan(Trick { flips, rise, distance, landing_height });
        stage.describe_plan(&report)
    })
}

/// The same, but the robot first feels its load in kg and the give of the floor in s, and rehearses
/// until a plan lands.
#[unsafe(no_mangle)]
pub extern "C" fn prepare_trick(
    flips: f64,
    rise: f64,
    distance: f64,
    landing_height: f64,
    load: f64,
    softness: f64,
) -> f64 {
    STAGE.with_borrow_mut(|stage| {
        let surprise = Surprise { load, softness, ..Surprise::NONE };
        let feel = Feel::of(&stage.robot, &surprise, [0.0; 3]);
        let report = stage.prepare(Trick { flips, rise, distance, landing_height }, &feel);
        stage.describe_plan(&report)
    })
}

/// Performs the planned trick and answers with the number of frames it wrote.
#[unsafe(no_mangle)]
pub extern "C" fn perform_trick(
    load: f64,
    friction: f64,
    softness: f64,
    shove_forward: f64,
    shove_sideways: f64,
    skills: u32,
) -> usize {
    let shove = [shove_forward, shove_sideways];
    let surprise = Surprise { load, friction, softness, shove, ..Surprise::NONE };
    STAGE.with_borrow_mut(|stage| stage.perform(&surprise, skills_from(skills)))
}

/// Gets ready to control a robot that lives in another simulator, and writes its first state.
#[unsafe(no_mangle)]
pub extern "C" fn take_control(skills: u32) {
    STAGE.with_borrow_mut(|stage| {
        let Some((plan, motion)) = &stage.planned else { return };
        let performer = Performer::new(&stage.known, plan, motion.clone(), skills_from(skills));
        let state = performer.ready();
        stage.shared[..3].copy_from_slice(&state.position);
        for (row, values) in state.rotation.0.iter().enumerate() {
            stage.shared[3 + 3 * row..6 + 3 * row].copy_from_slice(values);
        }
        stage.shared[12..12 + JOINTS].copy_from_slice(&state.joints);
        stage.performer = Some(performer);
    });
}

/// Turns the state in the shared list (position, rotation, joints, rates) into joint torques.
#[unsafe(no_mangle)]
pub extern "C" fn control(left_load: f64, right_load: f64, seconds: f64) {
    STAGE.with_borrow_mut(|stage| {
        let state = stage.state();
        let Some(performer) = &mut stage.performer else { return };
        let torques = performer.torques(&stage.known, &state, [left_load, right_load], seconds);
        stage.shared[..JOINTS].copy_from_slice(&torques);
    });
}

/// Writes the mass matrix, row by row, and then the forces that gravity and motion need.
#[unsafe(no_mangle)]
pub extern "C" fn dynamics() {
    STAGE.with_borrow_mut(|stage| {
        let state = stage.state();
        let pose = stage.robot.pose(&state);
        let mass = stage.robot.mass_matrix(&pose);
        let forces = stage.robot.inverse_dynamics(&state, &pose, &[0.0; 6 + JOINTS]);
        for (place, value) in stage.shared.iter_mut().zip(mass.0.iter().flatten().chain(&forces)) {
            *place = *value;
        }
    });
}
