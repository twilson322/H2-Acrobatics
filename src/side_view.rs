//! The robot seen from the side, for planning. Both legs move together and so do both arms, which
//! leaves seven rigid parts and nine degrees of freedom.

use crate::dual::{Dual, Number};
use crate::limbs::{Limbs, Stance};
use crate::matrix::{Matrix, Vector};
use crate::robot::{GRAVITY, JOINTS, Robot, State};
use crate::simulator::SOLE;
use crate::space::{Inertia, Mat3, rotation_about};

pub const PARTS: usize = 7;
/// Forward, up, pitch of the pelvis, then the joints in the order of `Part`.
pub const FREE: usize = 9;
pub const MOTORS: usize = 6;
/// Positions and rates.
pub const STATE: usize = 2 * FREE;

pub type Shape = Vector<FREE>;
pub type SideState = Vector<STATE>;
pub type SideTorques = Vector<MOTORS>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Pelvis,
    Thigh,
    Shin,
    Foot,
    Torso,
    UpperArm,
    Forearm,
}

pub const PITCH: usize = 2;
pub const HIP: usize = 3;
pub const KNEE: usize = 4;
pub const ANKLE: usize = 5;
pub const WAIST: usize = 6;
pub const SHOULDER: usize = 7;
pub const ELBOW: usize = 8;

/// Forward and up.
pub type Flat = [f64; 2];

#[derive(Clone, Copy, Debug)]
struct Body {
    parent: usize,
    /// Where it is hinged to its parent, seen from the parent's own hinge.
    hinge: Flat,
    mass: f64,
    center: Flat,
    inertia: f64, // about the center
}

#[derive(Clone, Debug)]
pub struct SideView {
    bodies: [Body; PARTS],
    pub most_torque: SideTorques,
    pub lowest: SideTorques,
    pub highest: SideTorques,
    pub most_speed: SideTorques,
    pub heel: Flat,
    pub toe: Flat,
    rotor: f64,
}

/// What the soles do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contact {
    Flat,
    Toes,
    Air,
}

/// Rows of the ground's push: at the heel up, at the toes up, and forward at the toes.
pub const PUSHES: usize = 3;
pub type Pushes = Vector<PUSHES>;

#[derive(Clone, Copy)]
struct Moving<T> {
    place: [T; 2],
    velocity: [T; 2],
    change: [T; 2],
}

struct Chain<T> {
    /// Of each part's hinge.
    hinges: [Moving<T>; PARTS],
    turns: [(T, T); PARTS],
    rates: [T; PARTS],
    changes: [T; PARTS],
}

/// How a point that is fixed to a turning part moves, relative to the part's hinge.
fn fixed_to<T: Number>(chain: &Chain<T>, part: usize, point: &Flat) -> Moving<T> {
    let (sine, cosine) = chain.turns[part];
    let along = cosine.scaled(point[0]) + sine.scaled(point[1]);
    let up = cosine.scaled(point[1]) - sine.scaled(point[0]);
    let (rate, change) = (chain.rates[part], chain.changes[part]);
    let hinge = &chain.hinges[part];
    Moving {
        place: [hinge.place[0] + along, hinge.place[1] + up],
        velocity: [hinge.velocity[0] + rate * up, hinge.velocity[1] - rate * along],
        change: [
            hinge.change[0] + change * up - rate * rate * along,
            hinge.change[1] - change * along - rate * rate * up,
        ],
    }
}

/// The state after one short step or landing, with how it depends on what came before.
pub struct Outcome {
    pub accelerations: Shape,
    pub pushes: Pushes,
}

pub struct Slopes {
    pub accelerations_by_state: Matrix<FREE, STATE>,
    pub accelerations_by_torque: Matrix<FREE, MOTORS>,
    pub pushes_by_state: Matrix<PUSHES, STATE>,
    pub pushes_by_torque: Matrix<PUSHES, MOTORS>,
}

const UNKNOWNS: usize = FREE + PUSHES;
/// How quickly the sole is pulled back if numerical drift lifts it off the ground.
const PULL_BACK: f64 = 20.0; // 1/s

impl SideView {
    pub fn of(robot: &Robot) -> SideView {
        let limbs = Limbs::of(robot);
        let [heel, toe, .., depth] = SOLE;
        let mut state = State {
            position: [0.0; 3],
            rotation: Mat3::identity(),
            joints: [0.0; JOINTS],
            rates: [0.0; 6 + JOINTS],
        };
        // Limbs are measured in the middle of their range, where they spend most of a jump.
        const TYPICAL: Shape = [0.0, 0.0, 0.0, -0.9, 1.2, -0.4, 0.0, -0.6, 0.6];
        limbs.pose(&TYPICAL, &Stance::straight(), &mut state.joints);
        let pose = robot.pose(&state);
        let mut bodies =
            [Body { parent: 0, hinge: [0.0; 2], mass: 0.0, center: [0.0; 2], inertia: 0.0 }; PARTS];
        let shape = |index: usize| -> f64 { TYPICAL[index] };
        let pitch = [
            0.0,
            shape(HIP),
            shape(HIP) + shape(KNEE),
            shape(HIP) + shape(KNEE) + shape(ANKLE),
            shape(WAIST),
            shape(WAIST) + shape(SHOULDER),
            shape(WAIST) + shape(SHOULDER) + shape(ELBOW),
        ];
        let knee = robot.links[robot.link("left_knee_link")].offset;
        let shin = {
            let (roll, pitch) =
                (robot.link("left_ankle_roll_link"), robot.link("left_ankle_pitch_link"));
            [
                robot.links[roll].offset[0] + robot.links[pitch].offset[0],
                robot.links[roll].offset[2] + robot.links[pitch].offset[2],
            ]
        };
        let elbow = robot.links[robot.link("left_elbow_link")].offset;
        let waist = pose.origins[robot.link("torso_link")];
        let mut hinges = [[0.0; 2]; PARTS];
        hinges[Part::Thigh as usize] = limbs.hip_hinge;
        hinges[Part::Shin as usize] =
            [knee[0] + limbs.hip_to_thigh[0], knee[2] + limbs.hip_to_thigh[1]];
        hinges[Part::Foot as usize] = shin;
        hinges[Part::Torso as usize] = [waist[0], waist[2]];
        hinges[Part::UpperArm as usize] = limbs.shoulder_hinge;
        hinges[Part::Forearm as usize] =
            [elbow[0] + limbs.shoulder_to_arm[0], elbow[2] + limbs.shoulder_to_arm[1]];
        for (part, body) in bodies.iter_mut().enumerate() {
            body.parent = match part {
                0 | 1 | 4 => 0,
                _ => part - 1,
            };
            body.hinge = hinges[part];
        }
        // Hinges in the pelvis's directions, to see each part's mass from its own hinge.
        let mut places = [[0.0; 2]; PARTS];
        for part in 1..PARTS {
            let parent = bodies[part].parent;
            let (sine, cosine) = pitch[parent].sin_cos();
            let [x, z] = hinges[part];
            places[part] = [
                places[parent][0] + cosine * x + sine * z,
                places[parent][1] + cosine * z - sine * x,
            ];
        }
        for part in 0..PARTS {
            let mut whole = Inertia::ZERO;
            for (index, link) in robot.links.iter().enumerate() {
                if limbs.part_of(index) as usize == part {
                    let placed = link.inertia.placed(&pose.rotations[index], &pose.origins[index]);
                    whole = whole.plus(&placed);
                }
            }
            let back = rotation_about(&[0.0, 1.0, 0.0], -pitch[part]);
            let own = whole.placed(&back, &{
                let origin = back.times(&[places[part][0], 0.0, places[part][1]]);
                origin.map(|value| -value)
            });
            // Left and right halves of a pair lie side by side, which does not count from the side.
            let center = own.center();
            bodies[part].mass = own.mass;
            bodies[part].center = [center[0], center[2]];
            bodies[part].inertia = own.about_center()[(1, 1)];
        }
        SideView {
            bodies,
            most_torque: limbs.most_torque,
            lowest: limbs.lowest,
            highest: limbs.highest,
            most_speed: limbs.most_speed,
            heel: [heel, depth],
            toe: [toe, depth],
            rotor: 0.02, // of the two motors that move a pair of limbs
        }
    }

    pub fn mass(&self) -> f64 {
        self.bodies.iter().map(|body| body.mass).sum()
    }

    fn chain<T: Number>(
        &self,
        shape: &[T; FREE],
        rates: &[T; FREE],
        changes: &[T; FREE],
    ) -> Chain<T> {
        let zero = T::constant(0.0);
        let pelvis = Moving {
            place: [shape[0], shape[1]],
            velocity: [rates[0], rates[1]],
            change: [changes[0], changes[1]],
        };
        let mut angles = [shape[2]; PARTS];
        let mut chain = Chain {
            hinges: [pelvis; PARTS],
            turns: [(zero, zero); PARTS],
            rates: [rates[2]; PARTS],
            changes: [changes[2]; PARTS],
        };
        chain.turns[0] = angles[0].sin_cos();
        for part in 1..PARTS {
            let body = &self.bodies[part];
            let own = part + 2;
            angles[part] = angles[body.parent] + shape[own];
            chain.rates[part] = chain.rates[body.parent] + rates[own];
            chain.changes[part] = chain.changes[body.parent] + changes[own];
            chain.hinges[part] = fixed_to(&chain, body.parent, &body.hinge);
            chain.turns[part] = angles[part].sin_cos();
        }
        chain
    }

    /// Forces that the motion asks for, minus what gravity and the ground's pushes give.
    fn missing_forces<T: Number>(
        &self,
        chain: &Chain<T>,
        changes: &[T; FREE],
        pushes: &Pushes,
    ) -> [T; FREE] {
        let zero = T::constant(0.0);
        let mut loads = [[zero; 3]; PARTS]; // forward, up, and torque about the part's hinge
        let about = |chain: &Chain<T>, part: usize, point: &[T; 2], force: &[T; 2]| {
            let hinge = &chain.hinges[part].place;
            (point[1] - hinge[1]) * force[0] - (point[0] - hinge[0]) * force[1]
        };
        for (part, body) in self.bodies.iter().enumerate() {
            let center = fixed_to(chain, part, &body.center);
            let force = [
                center.change[0].scaled(body.mass),
                (center.change[1] + T::constant(GRAVITY)).scaled(body.mass),
            ];
            let torque = about(chain, part, &center.place, &force);
            loads[part] = [force[0], force[1], torque + chain.changes[part].scaled(body.inertia)];
        }
        let foot = Part::Foot as usize;
        let ground = [(self.heel, [0.0, pushes[0]]), (self.toe, [pushes[2], pushes[1]])];
        for (point, force) in ground {
            let place = fixed_to(chain, foot, &point).place;
            let force = force.map(T::constant);
            let torque = about(chain, foot, &place, &force);
            loads[foot] =
                [loads[foot][0] - force[0], loads[foot][1] - force[1], loads[foot][2] - torque];
        }
        let mut out = [zero; FREE];
        for part in (1..PARTS).rev() {
            let own = part + 2;
            out[own] = loads[part][2] + changes[own].scaled(self.rotor);
            let parent = self.bodies[part].parent;
            let [forward, up, torque] = loads[part];
            let moved = about(chain, parent, &chain.hinges[part].place, &[forward, up]);
            loads[parent] = [
                loads[parent][0] + forward,
                loads[parent][1] + up,
                loads[parent][2] + torque + moved,
            ];
        }
        out[..3].copy_from_slice(&loads[0]);
        out
    }

    /// Accelerations of the soles that should be zero, in the order of the pushes.
    fn sole_changes<T: Number>(&self, chain: &Chain<T>, contact: Contact) -> [T; PUSHES] {
        let foot = Part::Foot as usize;
        let steady = |point: &Moving<T>, axis: usize| {
            point.change[axis] + point.velocity[axis].scaled(PULL_BACK)
        };
        let zero = T::constant(0.0);
        let toe = fixed_to(chain, foot, &self.toe);
        match contact {
            Contact::Air => [zero; PUSHES],
            Contact::Toes => [zero, steady(&toe, 1), steady(&toe, 0)],
            Contact::Flat => {
                let heel = fixed_to(chain, foot, &self.heel);
                [steady(&heel, 1), steady(&toe, 1), steady(&toe, 0)]
            }
        }
    }

    /// Mass matrix and the directions of the pushes, as one system of equations.
    fn system(&self, state: &SideState, contact: Contact) -> [[f64; UNKNOWNS]; UNKNOWNS] {
        let shape: Shape = std::array::from_fn(|k| state[k]);
        let still = [0.0; FREE];
        let mut out = [[0.0; UNKNOWNS]; UNKNOWNS];
        let resting = self.chain(&shape, &still, &still);
        let base = self.missing_forces(&resting, &still, &[0.0; PUSHES]);
        for column in 0..FREE {
            let mut changes = still;
            changes[column] = 1.0;
            let chain = self.chain(&shape, &still, &changes);
            let forces = self.missing_forces(&chain, &changes, &[0.0; PUSHES]);
            for row in 0..FREE {
                out[row][column] = forces[row] - base[row];
            }
            let soles = self.sole_changes(&chain, contact);
            for (row, change) in soles.iter().enumerate() {
                out[FREE + row][column] = *change;
                out[column][FREE + row] = -change;
            }
        }
        for row in 0..PUSHES {
            if out[FREE + row][..FREE].iter().all(|value| *value == 0.0) {
                out[FREE + row][FREE + row] = 1.0;
            }
        }
        out
    }

    pub fn accelerate(
        &self,
        state: &SideState,
        torques: &SideTorques,
        contact: Contact,
    ) -> Outcome {
        self.solve(state, torques, contact).0
    }

    fn solve(
        &self,
        state: &SideState,
        torques: &SideTorques,
        contact: Contact,
    ) -> (Outcome, Factored) {
        let shape: Shape = std::array::from_fn(|k| state[k]);
        let rates: Shape = std::array::from_fn(|k| state[FREE + k]);
        let factored = Factored::new(self.system(state, contact));
        let still = [0.0; FREE];
        let chain = self.chain(&shape, &rates, &still);
        let forces = self.missing_forces(&chain, &still, &[0.0; PUSHES]);
        let soles = self.sole_changes(&chain, contact);
        let mut right = [0.0; UNKNOWNS];
        for row in 0..FREE {
            right[row] = -forces[row] + if row >= 3 { torques[row - 3] } else { 0.0 };
        }
        for row in 0..PUSHES {
            right[FREE + row] = -soles[row];
        }
        let found = factored.solve(&right);
        let outcome = Outcome {
            accelerations: std::array::from_fn(|k| found[k]),
            pushes: std::array::from_fn(|k| found[FREE + k]),
        };
        (outcome, factored)
    }

    pub fn accelerate_with_slopes(
        &self,
        state: &SideState,
        torques: &SideTorques,
        contact: Contact,
    ) -> (Outcome, Slopes) {
        let (outcome, factored) = self.solve(state, torques, contact);
        let variable = |k: usize| Dual::<STATE>::variable(state[k], k);
        let shape = std::array::from_fn(variable);
        let rates = std::array::from_fn(|k| variable(FREE + k));
        let changes = outcome.accelerations.map(Dual::constant);
        let chain = self.chain(&shape, &rates, &changes);
        let forces = self.missing_forces(&chain, &changes, &outcome.pushes);
        let soles = self.sole_changes(&chain, contact);
        let mut slopes = Slopes {
            accelerations_by_state: Matrix::ZERO,
            accelerations_by_torque: Matrix::ZERO,
            pushes_by_state: Matrix::ZERO,
            pushes_by_torque: Matrix::ZERO,
        };
        for column in 0..STATE {
            let mut right = [0.0; UNKNOWNS];
            for row in 0..FREE {
                right[row] = -forces[row].slopes[column];
            }
            for row in 0..PUSHES {
                right[FREE + row] = -soles[row].slopes[column];
            }
            let found = factored.solve(&right);
            for row in 0..FREE {
                slopes.accelerations_by_state[(row, column)] = found[row];
            }
            for row in 0..PUSHES {
                slopes.pushes_by_state[(row, column)] = found[FREE + row];
            }
        }
        for column in 0..MOTORS {
            let mut right = [0.0; UNKNOWNS];
            right[3 + column] = 1.0;
            let found = factored.solve(&right);
            for row in 0..FREE {
                slopes.accelerations_by_torque[(row, column)] = found[row];
            }
            for row in 0..PUSHES {
                slopes.pushes_by_torque[(row, column)] = found[FREE + row];
            }
        }
        (outcome, slopes)
    }

    /// Rates right after flat soles hit the ground, and how they depend on the state before.
    pub fn land(&self, state: &SideState) -> (Shape, Matrix<FREE, STATE>) {
        let factored = Factored::new(self.system(state, Contact::Flat));
        let before: Shape = std::array::from_fn(|k| state[FREE + k]);
        let solve = |rates: &Shape| {
            let mut right = [0.0; UNKNOWNS];
            for row in 0..FREE {
                right[row] = (0..FREE).map(|k| factored.original[row][k] * rates[k]).sum();
            }
            factored.solve(&right)
        };
        let found = solve(&before);
        let after: Shape = std::array::from_fn(|k| found[k]);
        let blow: Pushes = std::array::from_fn(|k| found[FREE + k]);
        // The momentum balance, with the change of the rates in the place of accelerations.
        let shape = std::array::from_fn(|k| Dual::<FREE>::variable(state[k], k));
        let still = [Dual::constant(0.0); FREE];
        let jump: [Dual<FREE>; FREE] =
            std::array::from_fn(|k| Dual::constant(after[k] - before[k]));
        let resting = self.chain(&shape, &still, &still);
        let weight = self.missing_forces(&resting, &still, &[0.0; PUSHES]);
        let chain = self.chain(&shape, &still, &jump);
        let balance = self.missing_forces(&chain, &jump, &blow);
        let stopped = self.chain(&shape, &still, &after.map(Dual::constant));
        let soles = self.sole_changes(&stopped, Contact::Flat);
        let mut slopes = Matrix::ZERO;
        for column in 0..FREE {
            let mut right = [0.0; UNKNOWNS];
            for row in 0..FREE {
                right[row] = weight[row].slopes[column] - balance[row].slopes[column];
            }
            for row in 0..PUSHES {
                right[FREE + row] = -soles[row].slopes[column];
            }
            let found = factored.solve(&right);
            let mut unit = [0.0; FREE];
            unit[column] = 1.0;
            let by_rate = solve(&unit);
            for row in 0..FREE {
                slopes[(row, column)] = found[row];
                slopes[(row, FREE + column)] = by_rate[row];
            }
        }
        (after, slopes)
    }

    /// Place and velocity of a point on the foot, with their slopes by the state: forward and up,
    /// then the same for the velocity.
    pub fn sole_point(&self, state: &SideState, point: &Flat) -> [Dual<STATE>; 4] {
        let variable = |k: usize| Dual::<STATE>::variable(state[k], k);
        let shape = std::array::from_fn(variable);
        let rates = std::array::from_fn(|k| variable(FREE + k));
        let chain = self.chain(&shape, &rates, &[Dual::constant(0.0); FREE]);
        let moving = fixed_to(&chain, Part::Foot as usize, point);
        [moving.place[0], moving.place[1], moving.velocity[0], moving.velocity[1]]
    }

    /// Where a point on the foot is.
    pub fn sole_place(&self, state: &SideState, point: &Flat) -> Flat {
        let shape: Shape = std::array::from_fn(|k| state[k]);
        let chain = self.chain(&shape, &[0.0; FREE], &[0.0; FREE]);
        fixed_to(&chain, Part::Foot as usize, point).place
    }

    /// Center of mass, its velocity, and the spin of the whole robot about it.
    pub fn center_and_spin(&self, state: &SideState) -> (Flat, Flat, f64) {
        let shape: Shape = std::array::from_fn(|k| state[k]);
        let rates: Shape = std::array::from_fn(|k| state[FREE + k]);
        let chain = self.chain(&shape, &rates, &[0.0; FREE]);
        let mass = self.mass();
        let moving: Vec<Moving<f64>> =
            (0..PARTS).map(|part| fixed_to(&chain, part, &self.bodies[part].center)).collect();
        let mean = |pick: &dyn Fn(&Moving<f64>) -> f64| {
            moving.iter().zip(&self.bodies).map(|(m, b)| b.mass * pick(m)).sum::<f64>() / mass
        };
        let place = [mean(&|m| m.place[0]), mean(&|m| m.place[1])];
        let velocity = [mean(&|m| m.velocity[0]), mean(&|m| m.velocity[1])];
        let spin = moving
            .iter()
            .zip(&self.bodies)
            .enumerate()
            .map(|(part, (m, b))| {
                let arm = [m.place[0] - place[0], m.place[1] - place[1]];
                b.inertia * chain.rates[part]
                    + b.mass * (arm[1] * m.velocity[0] - arm[0] * m.velocity[1])
            })
            .sum();
        (place, velocity, spin)
    }

    /// Hinges of the parts, for drawing.
    pub fn hinges(&self, state: &SideState) -> [Flat; PARTS] {
        let shape: Shape = std::array::from_fn(|k| state[k]);
        self.chain(&shape, &[0.0; FREE], &[0.0; FREE]).hinges.map(|hinge| hinge.place)
    }
}

/// A system of equations, factored with row exchanges.
struct Factored {
    original: [[f64; UNKNOWNS]; UNKNOWNS],
    factors: [[f64; UNKNOWNS]; UNKNOWNS],
    order: [usize; UNKNOWNS],
}

impl Factored {
    fn new(original: [[f64; UNKNOWNS]; UNKNOWNS]) -> Factored {
        let mut factors = original;
        let mut order: [usize; UNKNOWNS] = std::array::from_fn(|k| k);
        for column in 0..UNKNOWNS {
            let pivot = (column..UNKNOWNS)
                .max_by(|&a, &b| factors[a][column].abs().total_cmp(&factors[b][column].abs()))
                .unwrap_or(column);
            factors.swap(column, pivot);
            order.swap(column, pivot);
            let top = factors[column];
            for row in factors.iter_mut().skip(column + 1) {
                let share = row[column] / top[column];
                row[column] = share;
                for (value, above) in row.iter_mut().zip(&top).skip(column + 1) {
                    *value -= share * above;
                }
            }
        }
        Factored { original, factors, order }
    }

    fn solve(&self, right: &[f64; UNKNOWNS]) -> [f64; UNKNOWNS] {
        let mut out: [f64; UNKNOWNS] = std::array::from_fn(|k| right[self.order[k]]);
        for row in 1..UNKNOWNS {
            let known: f64 = (0..row).map(|k| self.factors[row][k] * out[k]).sum();
            out[row] -= known;
        }
        for row in (0..UNKNOWNS).rev() {
            let known: f64 = (row + 1..UNKNOWNS).map(|k| self.factors[row][k] * out[k]).sum();
            out[row] = (out[row] - known) / self.factors[row][row];
        }
        out
    }
}
