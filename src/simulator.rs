//! Physics of the full robot, its motors and everything it touches.

use crate::matrix::{Matrix, dot, minus};
use crate::robot::{DOF, JOINTS, Joints, Pose, Rates, Robot, State};
use crate::space::Vec3;

pub const STEP: f64 = 0.001;
const SOLVER_ROUNDS: usize = 40;

/// Two flat floors: the ground, and a box whose front is at `box_front`.
#[derive(Clone, Copy, Debug)]
pub struct Ground {
    pub box_front: f64,
    pub box_height: f64,
    pub friction: f64,
    pub stiffness: f64, // N/m at each corner of a sole
    pub damping: f64,   // Ns/m
}

impl Ground {
    pub const FLAT: Ground = Ground {
        box_front: f64::INFINITY,
        box_height: 0.0,
        friction: 0.8,
        stiffness: 1.5e5,
        damping: 1.2e3,
    };

    /// A floor that takes this long to push back, such as 0.02 s for a gym mat.
    pub fn soft(self, seconds: f64, mass: f64) -> Ground {
        if seconds <= 0.0 {
            return self;
        }
        let share = mass / SOLE_CORNERS as f64;
        Ground { stiffness: share / (seconds * seconds), damping: 2.0 * share / seconds, ..self }
    }

    pub fn height(&self, x: f64) -> f64 {
        if x >= self.box_front { self.box_height } else { 0.0 }
    }

    /// Depth below the nearest surface and the direction out of it.
    fn depth(&self, point: &Vec3) -> (f64, Vec3) {
        const UP: Vec3 = [0.0, 0.0, 1.0];
        const BACK: Vec3 = [-1.0, 0.0, 0.0];
        let below_top = self.height(point[0]) - point[2];
        let past_front = point[0] - self.box_front;
        if past_front > 0.0 && below_top > past_front && point[2] < self.box_height {
            return (past_front, BACK);
        }
        (below_top, UP)
    }
}

/// How the motors differ from perfect ones.
#[derive(Clone, Copy, Debug)]
pub struct Motors {
    pub lag: f64,        // s to follow a new torque
    pub rotor: f64,      // kg m2, felt at the joint
    pub drag: f64,       // Nms/rad
    pub full_until: f64, // share of the top speed up to which the full torque is there
}

impl Motors {
    pub const TYPICAL: Motors = Motors { lag: 0.003, rotor: 0.01, drag: 0.05, full_until: 0.7 };
}

/// A point of the robot that can touch the ground.
#[derive(Clone, Copy, Debug)]
pub struct Bumper {
    pub link: usize,
    pub place: Vec3,
}

pub struct Simulator {
    pub robot: Robot,
    pub ground: Ground,
    pub motors: Motors,
    pub state: State,
    pub time: f64,
    /// The corners of the soles come first, four for each foot.
    pub bumpers: Vec<Bumper>,
    pub contact_forces: Vec<Vec3>,
    pub torques: Joints,
    pub outside_force: Vec3, // N, on the torso
    torso: usize,
}

pub const SOLE_CORNERS: usize = 8;
/// The sole, seen from the ankle: heel, toe, inner side, outer side and depth.
pub const SOLE: [f64; 5] = [-0.078, 0.158, -0.003, 0.078, -0.054];

pub fn sole_corners(robot: &Robot) -> Vec<Bumper> {
    let [heel, toe, inner, outer, depth] = SOLE;
    let mut out = Vec::new();
    for (name, side) in [("left_ankle_pitch_link", 1.0), ("right_ankle_pitch_link", -1.0)] {
        for x in [heel, toe] {
            for y in [inner, outer] {
                out.push(Bumper { link: robot.link(name), place: [x, side * y, depth] });
            }
        }
    }
    out
}

fn other_bumpers(robot: &Robot) -> Vec<Bumper> {
    let mut out = Vec::new();
    for side in ["left", "right"] {
        out.push(Bumper {
            link: robot.link(&format!("{side}_knee_link")),
            place: [0.07, 0.0, 0.0],
        });
        let hand = robot.link(&format!("{side}_wrist_yaw_link"));
        out.push(Bumper { link: hand, place: [0.19, 0.0, 0.0] });
        let elbow = robot.link(&format!("{side}_elbow_link"));
        out.push(Bumper { link: elbow, place: [-0.05, 0.0, 0.0] });
    }
    let torso = robot.link("torso_link");
    for place in [[-0.1, 0.12, 0.4], [-0.1, -0.12, 0.4], [0.1, 0.12, 0.4], [0.1, -0.12, 0.4]] {
        out.push(Bumper { link: torso, place });
    }
    for place in [[-0.08, 0.1, -0.05], [-0.08, -0.1, -0.05], [0.08, 0.0, -0.08]] {
        out.push(Bumper { link: 0, place });
    }
    let head = robot.link("head_yaw_link");
    for place in [[0.0, 0.0, 0.115], [0.11, 0.0, 0.0], [-0.07, 0.0, 0.0]] {
        out.push(Bumper { link: head, place });
    }
    out
}

struct Contact {
    bumper: usize,
    rows: [Rates; 3],      // out of the surface, then along it twice
    responses: [Rates; 3], // change of all rates per unit of impulse in each direction
    softness: f64,
    wanted: f64, // m/s out of the surface
    impulse: Vec3,
    directions: [Vec3; 3],
}

impl Simulator {
    pub fn new(robot: Robot, state: State, ground: Ground, motors: Motors) -> Simulator {
        let mut bumpers = sole_corners(&robot);
        bumpers.extend(other_bumpers(&robot));
        Simulator {
            contact_forces: vec![[0.0; 3]; bumpers.len()],
            torso: robot.link("torso_link"),
            robot,
            ground,
            motors,
            state,
            time: 0.0,
            bumpers,
            torques: [0.0; JOINTS],
            outside_force: [0.0; 3],
        }
    }

    /// The most torque each motor can give at its present speed.
    fn available(&self, joint: usize, wanted: f64) -> f64 {
        let link = &self.robot.links[joint + 1];
        let rate = self.state.rates[6 + joint];
        let speeding_up = rate * wanted > 0.0;
        let share = rate.abs() / link.most_speed;
        let left = ((1.0 - share) / (1.0 - self.motors.full_until)).clamp(0.0, 1.0);
        wanted.clamp(-link.most_torque, link.most_torque) * if speeding_up { left } else { 1.0 }
    }

    pub fn step(&mut self, commands: &Joints) {
        let follow = 1.0 - (-STEP / self.motors.lag).exp();
        for joint in 0..JOINTS {
            let wanted = self.available(joint, commands[joint]);
            self.torques[joint] += follow * (wanted - self.torques[joint]);
        }
        let pose = self.robot.pose(&self.state);
        let mut mass = self.robot.mass_matrix(&pose);
        let bias = self.robot.inverse_dynamics(&self.state, &pose, &[0.0; DOF]);
        let mut push: Rates = std::array::from_fn(|row| -bias[row]);
        for joint in 0..JOINTS {
            let row = 6 + joint;
            let (stop, stop_stiffness) = self.joint_stop(joint);
            push[row] += self.torques[joint] - self.motors.drag * self.state.rates[row] + stop;
            // Springs and dampers act on the rates at the end of the step, which keeps them stable.
            mass[(row, row)] += self.motors.rotor
                + STEP * self.motors.drag
                + STEP * (STEP * stop_stiffness + STOP_DAMPING * f64::from(stop_stiffness > 0.0));
        }
        if self.outside_force != [0.0; 3] {
            let point = pose.from_pelvis(self.torso, &[0.0, 0.0, 0.2]);
            let row = self.robot.point_row(&pose, self.torso, &point, &self.outside_force);
            for (value, extra) in push.iter_mut().zip(row) {
                *value += extra;
            }
        }
        let factor = mass.cholesky().expect("a mass matrix is always positive definite");
        let change = factor.solve(&push);
        let mut rates: Rates =
            std::array::from_fn(|row| self.state.rates[row] + STEP * change[row]);
        let mut contacts = self.contacts(&pose);
        for contact in &mut contacts {
            contact.responses = contact.rows.map(|row| factor.solve(&row));
        }
        solve_contacts(&mut contacts, &mut rates, self.ground.friction);
        self.contact_forces.fill([0.0; 3]);
        for contact in &contacts {
            self.contact_forces[contact.bumper] = std::array::from_fn(|axis| {
                (0..3).map(|k| contact.directions[k][axis] * contact.impulse[k]).sum::<f64>() / STEP
            });
        }
        self.state.rates = rates;
        self.state.advance(STEP);
        self.time += STEP;
    }

    /// Torque of the end stop, and its stiffness while it is touched.
    fn joint_stop(&self, joint: usize) -> (f64, f64) {
        let link = &self.robot.links[joint + 1];
        let angle = self.state.joints[joint];
        let beyond = angle - angle.clamp(link.lowest, link.highest);
        if beyond == 0.0 {
            return (0.0, 0.0);
        }
        let rate = self.state.rates[6 + joint];
        (-STOP_STIFFNESS * (beyond + STEP * rate) - STOP_DAMPING * rate, STOP_STIFFNESS)
    }

    fn contacts(&self, pose: &Pose) -> Vec<Contact> {
        const NEAR: f64 = 0.005; // m
        let mut out = Vec::new();
        for (index, bumper) in self.bumpers.iter().enumerate() {
            let point = pose.in_world(bumper.link, &bumper.place);
            let (depth, normal) = self.ground.depth(&point);
            if depth < -NEAR {
                continue;
            }
            let along = if normal[2] > 0.5 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
            let directions = [normal, along, [0.0, 1.0, 0.0]];
            let here = minus(&point, &self.state.position);
            let rows = directions
                .map(|direction| self.robot.point_row(pose, bumper.link, &here, &direction));
            let give = self.ground.stiffness * STEP + self.ground.damping;
            // Before it touches, a point may move toward the surface as far as it is away.
            let wanted =
                if depth > 0.0 { self.ground.stiffness * depth / give } else { depth / STEP };
            out.push(Contact {
                bumper: index,
                rows,
                responses: [[0.0; DOF]; 3],
                softness: 1.0 / (STEP * give),
                wanted,
                impulse: [0.0; 3],
                directions,
            });
        }
        out
    }

    pub fn feet_load(&self) -> [f64; 2] {
        [0, 4].map(|first| self.contact_forces[first..first + 4].iter().map(|f| f[2]).sum())
    }

    /// Lying, or about to be.
    pub fn has_fallen(&self) -> bool {
        let hands = |bumper: &Bumper| self.robot.links[bumper.link].name.contains("wrist");
        let touches = self.bumpers.iter().zip(&self.contact_forces).skip(SOLE_CORNERS);
        let low = self.state.position[2] < self.ground.height(self.state.position[0]) + LYING;
        low || touches.filter(|(bumper, _)| !hands(bumper)).any(|(_, force)| *force != [0.0; 3])
    }
}

const LYING: f64 = 0.3; // m from the floor to the pelvis
const STOP_STIFFNESS: f64 = 2000.0; // Nm/rad
const STOP_DAMPING: f64 = 20.0; // Nms/rad

/// Finds impulses that keep every point out of the ground and inside its friction cone, by
/// correcting one contact after the other until they agree.
fn solve_contacts(contacts: &mut [Contact], rates: &mut Rates, friction: f64) {
    let weights: Vec<Matrix<3, 1>> = contacts
        .iter()
        .map(|contact| {
            Matrix(std::array::from_fn(|k| [dot(&contact.rows[k], &contact.responses[k])]))
        })
        .collect();
    for _ in 0..SOLVER_ROUNDS {
        for (contact, weight) in contacts.iter_mut().zip(&weights) {
            let before = contact.impulse;
            let speed = dot(&contact.rows[0], rates);
            let miss = contact.wanted - speed - contact.softness * before[0];
            contact.impulse[0] = (before[0] + miss / (weight[(0, 0)] + contact.softness)).max(0.0);
            apply(contact, rates, 0, contact.impulse[0] - before[0]);
            for k in 1..3 {
                contact.impulse[k] -= dot(&contact.rows[k], rates) / weight[(k, 0)];
            }
            let sliding = contact.impulse[1].hypot(contact.impulse[2]);
            let most = friction * contact.impulse[0];
            if sliding > most {
                contact.impulse[1] *= most / sliding;
                contact.impulse[2] *= most / sliding;
            }
            for (k, old) in before.iter().enumerate().skip(1) {
                apply(contact, rates, k, contact.impulse[k] - old);
            }
        }
    }
}

fn apply(contact: &Contact, rates: &mut Rates, direction: usize, impulse: f64) {
    for (rate, response) in rates.iter_mut().zip(&contact.responses[direction]) {
        *rate += impulse * response;
    }
}
