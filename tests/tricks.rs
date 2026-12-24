use h2::optimizer::{Motion, Problem};
use h2::performer::Skills;
use h2::rehearsal::{Feel, REHEARSALS, prepare};
use h2::robot::{GRAVITY, Robot};
use h2::side_view::{MOTORS, STATE, SideView};
use h2::trial::{Surprise, Trial};
use h2::trick::{Plan, STEP, THOROUGH, Trick};

const BACKFLIP: Trick = Trick { flips: -1.0, rise: 0.6, distance: -0.2, landing_height: 0.0 };
const FRONT_FLIP: Trick = Trick { flips: 1.0, rise: 0.6, distance: 0.4, landing_height: 0.0 };
const BOX_JUMP: Trick = Trick { flips: 0.0, rise: 0.65, distance: 0.7, landing_height: 0.5 };

fn setting() -> (Robot, SideView) {
    let robot = Robot::read(include_str!("../model/h2.urdf")).expect("the model reads");
    let side = SideView::of(&robot);
    (robot, side)
}

fn planned(side: &SideView, trick: Trick) -> (Plan, Motion<STATE, MOTORS>) {
    let plan = Plan::new(side, trick);
    let (optimizer, report) = plan.solve(&THOROUGH);
    assert!(report.worst_limit < 0.02 && report.worst_break < 1e-6, "{report:?}");
    (plan, optimizer.motion)
}

#[test]
fn slopes_of_a_plan_match_small_changes() {
    const SMALL: f64 = 1e-6;
    let (_, side) = setting();
    let (plan, motion) = planned(&side, BACKFLIP);
    for step in [40, plan.takeoff() + 10, plan.touchdown(), plan.touchdown() + 20] {
        let (state, torques) = (&motion.states[step], &motion.controls[step]);
        let expansion = plan.expand(step, state, torques);
        for column in 0..STATE {
            let moved = |by: f64| {
                let mut state = *state;
                state[column] += by;
                plan.next(step, &state, torques)
            };
            let (up, down) = (moved(SMALL), moved(-SMALL));
            for row in 0..STATE {
                let measured = (up[row] - down[row]) / (2.0 * SMALL);
                let found = expansion.next_by_state[(row, column)];
                assert!((measured - found).abs() < 1e-4 * (1.0 + found.abs()), "{step} {row}");
            }
        }
    }
}

#[test]
fn a_planned_flight_obeys_gravity_and_keeps_its_spin() {
    let (_, side) = setting();
    let (plan, motion) = planned(&side, BACKFLIP);
    let (from, to) = (plan.takeoff(), plan.touchdown());
    let (_, speed, spin) = side.center_and_spin(&motion.states[from]);
    let (_, end_speed, end_spin) = side.center_and_spin(&motion.states[to]);
    let seconds = (to - from) as f64 * STEP;
    assert!((end_speed[1] - speed[1] + GRAVITY * seconds).abs() < 0.03, "{speed:?} {end_speed:?}");
    assert!((end_spin / spin - 1.0).abs() < 0.01, "{spin} {end_spin}");
}

#[test]
fn an_impossible_trick_is_reported() {
    let (_, side) = setting();
    let trick = Trick { flips: 2.0, rise: 0.4, distance: 0.3, landing_height: 0.0 };
    let (_, report) = Plan::new(&side, trick).solve(&THOROUGH);
    assert!(report.worst_limit > 0.02, "{report:?}");
}

#[test]
fn the_robot_lands_a_backflip_a_front_flip_and_a_box_jump() {
    let (robot, side) = setting();
    for trick in [BACKFLIP, FRONT_FLIP, BOX_JUMP] {
        let (plan, motion) = planned(&side, trick);
        let trial = Trial::new(&robot, &robot, &plan, &motion, Skills::ALL, &Surprise::NONE);
        assert!(trial.lands(), "{trick:?}");
    }
}

#[test]
fn a_backflip_needs_more_than_joint_angles() {
    let (robot, side) = setting();
    let (plan, motion) = planned(&side, BACKFLIP);
    let trial = Trial::new(&robot, &robot, &plan, &motion, Skills::NONE, &Surprise::NONE);
    assert!(!trial.lands());
}

#[test]
fn it_feels_how_heavy_its_backpack_is_and_where() {
    let (robot, _) = setting();
    let backpack = Surprise { load: 5.0, load_place: [-0.15, 0.2], ..Surprise::NONE };
    let feel = Feel::of(&robot, &backpack, [0.0; 3]);
    assert!((feel.load - 5.0).abs() < 1e-9);
    assert!(feel.forward < -0.005, "{feel:?}");
}

#[test]
fn a_low_backflip_with_a_backpack_on_a_mat_lands_after_rehearsing() {
    let (robot, side) = setting();
    let low = Trick { rise: 0.5, distance: -0.1, ..BACKFLIP };
    let hard = Surprise { load: 5.0, softness: 0.02, ..Surprise::NONE };
    let unprepared = Plan::new(&side, low);
    let (optimizer, _) = unprepared.solve(&THOROUGH);
    let copy = &optimizer.motion;
    assert!(!Trial::new(&robot, &robot, &unprepared, copy, Skills::ALL, &hard).lands());

    let ready = prepare(&robot, &Feel::of(&robot, &hard, [0.0; 3]), low, Skills::ALL);
    assert_eq!(ready.landed, REHEARSALS);
    assert!(ready.plan.trick.rise >= low.rise);
    let trial = Trial::new(&robot, &ready.known, &ready.plan, &ready.motion, Skills::ALL, &hard);
    assert!(trial.lands());
}
