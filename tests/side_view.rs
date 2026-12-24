use h2::limbs::{Limbs, Stance};
use h2::robot::{DOF, GRAVITY, JOINTS, Robot, State};
use h2::side_view::{Contact, FREE, MOTORS, STATE, SideState, SideView};
use h2::simulator::sole_corners;
use h2::space::rotation_about;

fn robot() -> Robot {
    Robot::read(include_str!("../model/h2.urdf")).expect("the model reads")
}

const CROUCHED: SideState = [
    0.1, 0.8, 0.2, -1.1, 1.5, -0.6, 0.1, -0.8, 0.9, 0.3, -0.4, 0.5, 1.0, -2.0, 0.7, -0.3, 1.5, -1.0,
];
const TORQUES: [f64; MOTORS] = [-80.0, 150.0, 40.0, -30.0, 20.0, -10.0];

/// The full robot in the same pose and motion as a side view.
fn full(limbs: &Limbs, side: &SideState) -> State {
    let mut joints = [0.0; JOINTS];
    let shape = std::array::from_fn(|k| side[k]);
    let rates = std::array::from_fn(|k| side[FREE + k]);
    limbs.pose(&shape, &Stance::straight(), &mut joints);
    let mut out = State {
        position: [side[0], 0.0, side[1]],
        rotation: rotation_about(&[0.0, 1.0, 0.0], side[2]),
        joints,
        rates: [0.0; DOF],
    };
    [out.rates[0], out.rates[2], out.rates[4]] = [rates[0], rates[1], rates[2]];
    out.rates[6..].copy_from_slice(&limbs.rates(&joints, &rates));
    out
}

#[test]
fn the_side_view_reads_back_what_was_posed() {
    let robot = robot();
    let limbs = Limbs::of(&robot);
    let state = full(&limbs, &CROUCHED);
    let seen = limbs.seen(&state, &robot.pose(&state), &CROUCHED);
    for (k, (a, b)) in seen.iter().zip(&CROUCHED).enumerate() {
        assert!((a - b).abs() < 1e-6, "{k}: {a} {b}");
    }
}

#[test]
fn both_models_have_the_same_center_spin_and_soles() {
    let robot = robot();
    let (limbs, side) = (Limbs::of(&robot), SideView::of(&robot));
    let state = full(&limbs, &CROUCHED);
    let pose = robot.pose(&state);
    let (center, spin) = robot.center_and_spin(&state, &pose);
    let (side_center, _, side_spin) = side.center_and_spin(&CROUCHED);
    assert!((side.mass() - robot.mass()).abs() < 1e-9);
    assert!((center[0] - side_center[0]).abs() < 0.004, "{center:?} {side_center:?}");
    assert!((center[2] - side_center[1]).abs() < 0.004, "{center:?} {side_center:?}");
    assert!((spin[1] - side_spin).abs() < 0.05 * spin[1].abs() + 0.2, "{spin:?} {side_spin}");
    let toe = sole_corners(&robot)[2];
    let place = pose.in_world(toe.link, &toe.place);
    let point = side.sole_point(&CROUCHED, &side.toe);
    assert!((place[0] - point[0].value).abs() < 0.005, "{place:?} {}", point[0].value);
    assert!((place[2] - point[1].value).abs() < 0.005, "{place:?} {}", point[1].value);
}

#[test]
fn slopes_match_small_changes() {
    let side = SideView::of(&robot());
    for contact in [Contact::Flat, Contact::Toes, Contact::Air] {
        let (_, slopes) = side.accelerate_with_slopes(&CROUCHED, &TORQUES, contact);
        for column in 0..STATE {
            const SMALL: f64 = 1e-6;
            let moved = |by: f64| {
                let mut state = CROUCHED;
                state[column] += by;
                side.accelerate(&state, &TORQUES, contact)
            };
            let (up, down) = (moved(SMALL), moved(-SMALL));
            for row in 0..FREE {
                let measured = (up.accelerations[row] - down.accelerations[row]) / (2.0 * SMALL);
                let found = slopes.accelerations_by_state[(row, column)];
                assert!(
                    (measured - found).abs() < 1e-3 * (1.0 + found.abs()),
                    "{measured} {found}"
                );
            }
            for row in 0..3 {
                let measured = (up.pushes[row] - down.pushes[row]) / (2.0 * SMALL);
                let found = slopes.pushes_by_state[(row, column)];
                assert!(
                    (measured - found).abs() < 1e-3 * (10.0 + found.abs()),
                    "{measured} {found}"
                );
            }
        }
        for column in 0..MOTORS {
            let mut more = TORQUES;
            more[column] += 1.0;
            let base = side.accelerate(&CROUCHED, &TORQUES, contact);
            let moved = side.accelerate(&CROUCHED, &more, contact);
            for row in 0..FREE {
                let measured = moved.accelerations[row] - base.accelerations[row];
                assert!((measured - slopes.accelerations_by_torque[(row, column)]).abs() < 1e-7);
            }
        }
    }
}

#[test]
fn landing_slopes_match_small_changes_and_stop_the_soles() {
    let side = SideView::of(&robot());
    let (after, slopes) = side.land(&CROUCHED);
    let mut landed = CROUCHED;
    landed[FREE..].copy_from_slice(&after);
    for point in [side.heel, side.toe] {
        let sole = side.sole_point(&landed, &point);
        assert!(sole[2].value.abs() < 1e-9 && sole[3].value.abs() < 1e-9);
    }
    for column in 0..STATE {
        const SMALL: f64 = 1e-6;
        let moved = |by: f64| {
            let mut state = CROUCHED;
            state[column] += by;
            side.land(&state).0
        };
        let (up, down) = (moved(SMALL), moved(-SMALL));
        for row in 0..FREE {
            let measured = (up[row] - down[row]) / (2.0 * SMALL);
            let found = slopes[(row, column)];
            assert!((measured - found).abs() < 1e-4 * (1.0 + found.abs()), "{measured} {found}");
        }
    }
}

#[test]
fn standing_pushes_carry_the_weight() {
    let robot = robot();
    let side = SideView::of(&robot);
    let still = [0.0; STATE];
    let outcome = side.accelerate(&still, &[0.0; MOTORS], Contact::Air);
    assert!((outcome.accelerations[1] + GRAVITY).abs() < 1e-9);
}
