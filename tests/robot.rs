use h2::matrix::dot;
use h2::robot::{DOF, GRAVITY, JOINTS, Rates, Robot, State};
use h2::simulator::{Ground, Motors, STEP, Simulator};
use h2::space::{Mat3, norm, rotation_about};

fn robot() -> Robot {
    Robot::read(include_str!("../model/h2.urdf")).expect("the model reads")
}

/// A different pose and motion for every seed.
fn tumbling(seed: u64) -> State {
    let mut number = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut random = || {
        number ^= number << 13;
        number ^= number >> 7;
        number ^= number << 17;
        (number >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let axis = [random(), random(), random()];
    let length = norm(&axis);
    State {
        position: [0.0, 0.0, 3.0],
        rotation: rotation_about(&axis.map(|value| value / length), 3.0),
        joints: std::array::from_fn(|_| 0.6 * random()),
        rates: std::array::from_fn(|_| 3.0 * random()),
    }
}

#[test]
fn the_model_has_the_published_size() {
    let robot = robot();
    assert_eq!(robot.links.len(), JOINTS + 1);
    assert!((robot.mass() - 75.587).abs() < 0.01, "{}", robot.mass());
}

#[test]
fn mass_matrix_agrees_with_inverse_dynamics() {
    let robot = robot();
    let state = tumbling(3);
    let pose = robot.pose(&state);
    let mass = robot.mass_matrix(&pose);
    let still = robot.inverse_dynamics(&state, &pose, &[0.0; DOF]);
    for column in 0..DOF {
        let mut accelerations = [0.0; DOF];
        accelerations[column] = 1.0;
        let forces = robot.inverse_dynamics(&state, &pose, &accelerations);
        for row in 0..DOF {
            assert!((forces[row] - still[row] - mass[(row, column)]).abs() < 1e-9);
        }
    }
}

#[test]
fn a_free_fall_keeps_its_spin_and_falls_like_a_stone() {
    let robot = robot();
    let motors = Motors { drag: 0.0, rotor: 0.0, ..Motors::TYPICAL };
    let mut simulator = Simulator::new(robot, tumbling(5), Ground::FLAT, motors);
    let measure = |s: &Simulator| s.robot.center_and_spin(&s.state, &s.robot.pose(&s.state));
    let (center, spin) = measure(&simulator);
    let pushing: [f64; JOINTS] = std::array::from_fn(|joint| 4.0 * (joint as f64).sin());
    let later = |s: &mut Simulator| {
        s.step(&pushing);
        measure(s).0
    };
    let speed = (later(&mut simulator)[2] - center[2]) / STEP;
    for _ in 1..300 {
        later(&mut simulator);
    }
    let (end, end_spin) = measure(&simulator);
    let time = 300.0 * STEP;
    let expected = center[2] + speed * time - 0.5 * GRAVITY * time * time;
    assert!((end[2] - expected).abs() < 0.01, "{} {expected}", end[2]);
    for axis in 0..3 {
        assert!((end_spin[axis] - spin[axis]).abs() < 0.02 * norm(&spin), "{spin:?} {end_spin:?}");
    }
}

#[test]
fn a_foot_point_moves_as_its_row_says() {
    let robot = robot();
    let state = tumbling(7);
    let foot = robot.link("left_ankle_pitch_link");
    let place = [0.1, 0.02, -0.05];
    let pose = robot.pose(&state);
    let here = pose.from_pelvis(foot, &place);
    let mut after = state;
    after.advance(1e-6);
    let moved = robot.pose(&after).in_world(foot, &place);
    for axis in 0..3 {
        let mut direction = [0.0; 3];
        direction[axis] = 1.0;
        let row: Rates = robot.point_row(&pose, foot, &here, &direction);
        let measured = (moved[axis] - pose.in_world(foot, &place)[axis]) / 1e-6;
        assert!((dot(&row, &state.rates) - measured).abs() < 1e-4);
    }
}

#[test]
fn a_dropped_robot_comes_to_rest_on_the_ground() {
    let robot = robot();
    let weight = robot.mass() * GRAVITY;
    let state = State {
        position: [0.0, 0.0, 1.0],
        rotation: Mat3::identity(),
        joints: [0.0; JOINTS],
        rates: [0.0; DOF],
    };
    let mut simulator = Simulator::new(robot, state, Ground::FLAT, Motors::TYPICAL);
    for _ in 0..6000 {
        let commands = std::array::from_fn(|joint| {
            -60.0 * simulator.state.joints[joint] - 6.0 * simulator.state.rates[6 + joint]
        });
        simulator.step(&commands);
    }
    let held: f64 = simulator.contact_forces.iter().map(|force| force[2]).sum();
    assert!((held / weight - 1.0).abs() < 0.05, "{held} {weight}");
    assert!(simulator.state.rates.iter().all(|rate| rate.abs() < 0.3));
}
