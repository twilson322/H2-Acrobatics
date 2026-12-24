//! The whole robot: 31 joints and a body that floats freely.
//!
//! Motions and loads are taken about the pelvis, at the place where it is right now. That keeps
//! numbers small however far the robot has jumped.

use crate::matrix::{Matrix, Vector, minus, plus, times};
use crate::space::{Inertia, Load, Mat3, Motion, Vec3, cross, orthonormal, rotation_about};
use crate::urdf::{self, Link};

pub const JOINTS: usize = 31;
/// Three ways to shift, three to turn, and the joints.
pub const DOF: usize = 6 + JOINTS;
pub const GRAVITY: f64 = 9.81;

pub type Joints = Vector<JOINTS>;
pub type Rates = Vector<DOF>;

#[derive(Clone, Debug)]
pub struct Robot {
    pub links: Vec<Link>,
}

#[derive(Clone, Copy, Debug)]
pub struct State {
    pub position: Vec3,
    pub rotation: Mat3,
    pub joints: Joints,
    /// Velocity of the pelvis, its turning rate (both in the world's directions), joint rates.
    pub rates: Rates,
}

impl State {
    pub fn joint_rates(&self) -> Joints {
        std::array::from_fn(|joint| self.rates[6 + joint])
    }

    /// Moves on with the current rates.
    pub fn advance(&mut self, seconds: f64) {
        let turn: Vec3 = std::array::from_fn(|axis| self.rates[3 + axis]);
        let speed = crate::space::norm(&turn);
        if speed > 1e-12 {
            let step = rotation_about(&times(&turn, 1.0 / speed), speed * seconds);
            self.rotation = orthonormal(&(&step * &self.rotation));
        }
        for axis in 0..3 {
            self.position[axis] += seconds * self.rates[axis];
        }
        for joint in 0..JOINTS {
            self.joints[joint] += seconds * self.rates[6 + joint];
        }
    }
}

/// Where every link is, and how each degree of freedom moves it.
pub struct Pose {
    pub rotations: Vec<Mat3>,
    /// Of each link's joint, seen from the pelvis.
    pub origins: Vec<Vec3>,
    axes: Vec<Motion>,
    inertias: Vec<Inertia>,
    pelvis: Vec3,
}

impl Robot {
    pub fn read(text: &str) -> Result<Robot, String> {
        let links = urdf::read(text)?;
        if links.len() != JOINTS + 1 {
            return Err(format!("expected {JOINTS} joints, found {}", links.len() - 1));
        }
        Ok(Robot { links })
    }

    pub fn joint(&self, name: &str) -> usize {
        let index = self.links.iter().position(|link| link.joint == name);
        index.unwrap_or_else(|| panic!("the robot has no joint {name}")) - 1
    }

    pub fn link(&self, name: &str) -> usize {
        let index = self.links.iter().position(|link| link.name == name);
        index.unwrap_or_else(|| panic!("the robot has no link {name}"))
    }

    pub fn mass(&self) -> f64 {
        self.links.iter().map(|link| link.inertia.mass).sum()
    }

    /// Bolts an extra mass to a link.
    pub fn load(&mut self, link: usize, mass: f64, place: &Vec3) {
        let extra = Inertia::new(mass, place, &Matrix::ZERO);
        self.links[link].inertia = self.links[link].inertia.plus(&extra);
    }

    pub fn pose(&self, state: &State) -> Pose {
        let mut pose = Pose {
            rotations: vec![state.rotation],
            origins: vec![[0.0; 3]],
            axes: vec![Motion::default()],
            inertias: Vec::with_capacity(self.links.len()),
            pelvis: state.position,
        };
        for (index, link) in self.links.iter().enumerate().skip(1) {
            let parent = link.parent.unwrap_or(0);
            let before = &pose.rotations[parent] * &link.turned;
            let origin = plus(&pose.rotations[parent].times(&link.offset), &pose.origins[parent]);
            let axis = before.times(&link.axis);
            pose.rotations.push(&before * &rotation_about(&link.axis, state.joints[index - 1]));
            pose.origins.push(origin);
            pose.axes.push(Motion { turn: axis, shift: cross(&origin, &axis) });
        }
        for (link, (rotation, origin)) in
            self.links.iter().zip(pose.rotations.iter().zip(&pose.origins))
        {
            pose.inertias.push(link.inertia.placed(rotation, origin));
        }
        pose
    }

    fn parent(&self, link: usize) -> usize {
        self.links[link].parent.unwrap_or(0)
    }

    pub fn mass_matrix(&self, pose: &Pose) -> Matrix<DOF, DOF> {
        let mut carried = pose.inertias.clone();
        for link in (1..carried.len()).rev() {
            let parent = self.parent(link);
            carried[parent] = carried[parent].plus(&carried[link]);
        }
        let mut out = Matrix::ZERO;
        let mut set = |row: usize, column: usize, value: f64| {
            out[(row, column)] = value;
            out[(column, row)] = value;
        };
        for column in 0..6 {
            let load = carried[0].times(&pelvis_motion(column));
            for row in 0..=column {
                set(row, column, pelvis_motion(row).power(&load));
            }
        }
        for link in 1..carried.len() {
            let load = carried[link].times(&pose.axes[link]);
            let mut other = link;
            while other > 0 {
                set(5 + other, 5 + link, pose.axes[other].power(&load));
                other = self.parent(other);
            }
            for row in 0..6 {
                set(row, 5 + link, pelvis_motion(row).power(&load));
            }
        }
        out
    }

    /// The generalized forces that give these accelerations, without any contact.
    pub fn inverse_dynamics(&self, state: &State, pose: &Pose, accelerations: &Rates) -> Rates {
        let part = |values: &Rates, from: usize| -> Vec3 {
            std::array::from_fn(|axis| values[from + axis])
        };
        let (velocity, turn) = (part(&state.rates, 0), part(&state.rates, 3));
        let mut motions = vec![Motion { turn, shift: velocity }];
        let mut shift = plus(&part(accelerations, 0), &cross(&velocity, &turn));
        shift[2] += GRAVITY;
        let mut changes = vec![Motion { turn: part(accelerations, 3), shift }];
        for link in 1..self.links.len() {
            let parent = self.parent(link);
            let own = pose.axes[link].scaled(state.rates[5 + link]);
            let motion = motions[parent].plus(&own);
            let change = changes[parent]
                .plus(&pose.axes[link].scaled(accelerations[5 + link]))
                .plus(&motion.carries(&own));
            motions.push(motion);
            changes.push(change);
        }
        let mut loads: Vec<Load> = (0..self.links.len())
            .map(|link| {
                let inertia = &pose.inertias[link];
                inertia.times(&changes[link]).plus(&inertia.gyroscopic(&motions[link]))
            })
            .collect();
        let mut out = [0.0; DOF];
        for link in (1..self.links.len()).rev() {
            out[5 + link] = pose.axes[link].power(&loads[link]);
            let parent = self.parent(link);
            loads[parent] = loads[parent].plus(&loads[link]);
        }
        for (row, value) in out.iter_mut().take(6).enumerate() {
            *value = pelvis_motion(row).power(&loads[0]);
        }
        out
    }

    /// How fast a point fixed to a link moves along a direction, per unit of each rate.
    pub fn point_row(&self, pose: &Pose, link: usize, point: &Vec3, direction: &Vec3) -> Rates {
        let load = Load::at(point, direction);
        let mut out = [0.0; DOF];
        for (row, value) in out.iter_mut().take(6).enumerate() {
            *value = pelvis_motion(row).power(&load);
        }
        let mut link = link;
        while link > 0 {
            out[5 + link] = pose.axes[link].power(&load);
            link = self.parent(link);
        }
        out
    }

    /// Center of mass, and how much the whole robot turns about it, in the world.
    pub fn center_and_spin(&self, state: &State, pose: &Pose) -> (Vec3, Vec3) {
        let mut whole = Inertia::ZERO;
        let mut momentum = Load::default();
        let mut motions = vec![Motion {
            turn: std::array::from_fn(|axis| state.rates[3 + axis]),
            shift: std::array::from_fn(|axis| state.rates[axis]),
        }];
        for (link, inertia) in pose.inertias.iter().enumerate() {
            if link > 0 {
                let own = pose.axes[link].scaled(state.rates[5 + link]);
                motions.push(motions[self.parent(link)].plus(&own));
            }
            whole = whole.plus(inertia);
            momentum = momentum.plus(&inertia.times(&motions[link]));
        }
        let center = whole.center();
        let spin = minus(&momentum.torque, &cross(&center, &momentum.force));
        (plus(&center, &state.position), spin)
    }
}

impl Pose {
    /// A point fixed to a link, seen from the pelvis.
    pub fn from_pelvis(&self, link: usize, place: &Vec3) -> Vec3 {
        plus(&self.rotations[link].times(place), &self.origins[link])
    }

    pub fn in_world(&self, link: usize, place: &Vec3) -> Vec3 {
        plus(&self.from_pelvis(link, place), &self.pelvis)
    }
}

fn pelvis_motion(index: usize) -> Motion {
    let mut motion = Motion::default();
    if index < 3 {
        motion.shift[index] = 1.0;
    } else {
        motion.turn[index - 3] = 1.0;
    }
    motion
}
