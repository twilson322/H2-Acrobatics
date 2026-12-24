//! Translates between the side view and the 31 joints.
//!
//! The robot's hips and shoulders are tilted, so swinging a leg straight forward takes three joints
//! at once.

use crate::matrix::{Matrix, dot, plus};
use crate::robot::{JOINTS, Joints, Pose, Robot, State};
use crate::side_view::{
    ANKLE, ELBOW, FREE, Flat, HIP, KNEE, MOTORS, Part, SHOULDER, STATE, Shape, SideState,
    SideTorques, WAIST,
};
use crate::space::{Mat3, Vec3, cross, rotation_about, rotation_vector};

const SIDES: [&str; 2] = ["left", "right"];
const SIDEWAYS: Vec3 = [0.0, 1.0, 0.0];

/// Three joints in a row that together turn a limb any way.
#[derive(Clone, Debug)]
struct Ball {
    joints: [usize; 3],
    turned: [Mat3; 3],
    axes: [Vec3; 3],
    offsets: [Vec3; 3],
}

impl Ball {
    fn of(robot: &Robot, names: [String; 3]) -> Ball {
        let joints = names.map(|name| robot.joint(&name));
        let link = |joint: usize| &robot.links[joint + 1];
        Ball {
            joints,
            turned: joints.map(|joint| link(joint).turned),
            axes: joints.map(|joint| link(joint).axis),
            offsets: joints.map(|joint| link(joint).offset),
        }
    }

    /// Rotation of the last link, axes of the joints, and place of the last joint.
    fn forward(&self, angles: &Vec3) -> (Mat3, [Vec3; 3], Vec3) {
        let mut rotation = Mat3::identity();
        let mut axes = [[0.0; 3]; 3];
        let mut place = [0.0; 3];
        for k in 0..3 {
            place = plus(&place, &rotation.times(&self.offsets[k]));
            let before = &rotation * &self.turned[k];
            axes[k] = before.times(&self.axes[k]);
            rotation = &before * &rotation_about(&self.axes[k], angles[k]);
        }
        (rotation, axes, place)
    }

    /// Angles that turn the last link to a target, starting the search from a guess.
    fn reach(&self, target: &Mat3, guess: &Vec3) -> Vec3 {
        let mut angles = *guess;
        for _ in 0..12 {
            let (rotation, axes, _) = self.forward(&angles);
            let miss = rotation_vector(&(target * &rotation.transposed()));
            if dot(&miss, &miss) < 1e-20 {
                break;
            }
            angles = plus(&angles, &combination(&axes, &miss));
        }
        angles
    }
}

/// How much of each of three directions adds up to a vector.
fn combination(axes: &[Vec3; 3], vector: &Vec3) -> Vec3 {
    let normals = [cross(&axes[1], &axes[2]), cross(&axes[2], &axes[0]), cross(&axes[0], &axes[1])];
    let volume = dot(&axes[0], &normals[0]);
    normals.map(|normal| dot(&normal, vector) / volume)
}

pub fn pitched(angle: f64) -> Mat3 {
    rotation_about(&SIDEWAYS, angle)
}

pub fn pitch_of(rotation: &Mat3) -> f64 {
    rotation[(0, 2)].atan2(rotation[(2, 2)])
}

/// Angle closest to `near` that points the same way.
fn unwound(angle: f64, near: f64) -> f64 {
    let turn = std::f64::consts::TAU;
    angle + turn * ((near - angle) / turn).round()
}

/// What the legs do sideways, which the side view knows nothing about.
#[derive(Clone, Debug)]
pub struct Stance {
    pub legs: Mat3,
    pub sole_tilt: f64,
}

impl Stance {
    pub fn straight() -> Stance {
        Stance { legs: Mat3::identity(), sole_tilt: 0.0 }
    }
}

#[derive(Clone, Debug)]
pub struct Limbs {
    ankle_rolls: [usize; 2],
    hips: [Ball; 2],
    shoulders: [Ball; 2],
    /// Joints with one axis: knees, ankles, waist and elbows, with their places in the side view.
    simple: Vec<(usize, usize)>,
    parts: Vec<Part>,
    /// The last link of each limb's part, to measure its pitch from.
    markers: [[usize; 2]; 4],
    foot: [usize; 2],
    torso: usize,
    /// The point about which the thigh seems to swing, seen from the side, and from there to the
    /// thigh's own frame.
    pub hip_hinge: Flat,
    pub hip_to_thigh: Flat,
    pub shoulder_hinge: Flat,
    pub shoulder_to_arm: Flat,
    pub most_torque: SideTorques,
    pub lowest: SideTorques,
    pub highest: SideTorques,
    pub most_speed: SideTorques,
}

impl Limbs {
    pub fn of(robot: &Robot) -> Limbs {
        let hips = SIDES.map(|side| {
            Ball::of(robot, ["pitch", "roll", "yaw"].map(|axis| format!("{side}_hip_{axis}_joint")))
        });
        let shoulders = SIDES.map(|side| {
            let names =
                ["pitch", "roll", "yaw"].map(|axis| format!("{side}_shoulder_{axis}_joint"));
            Ball::of(robot, names)
        });
        let mut simple = vec![(robot.joint("waist_pitch_joint"), WAIST)];
        for side in SIDES {
            simple.push((robot.joint(&format!("{side}_knee_joint")), KNEE));
            simple.push((robot.joint(&format!("{side}_ankle_pitch_joint")), ANKLE));
            simple.push((robot.joint(&format!("{side}_elbow_joint")), ELBOW));
        }
        let (hip_hinge, hip_to_thigh) = hinge_of(&hips[0], -1.4, 0.4);
        let (shoulder_hinge, shoulder_to_arm) = hinge_of(&shoulders[0], -2.4, 1.2);
        let limit = |name: &str| &robot.links[robot.joint(name) + 1];
        let (hip, knee, ankle, bend, shoulder, elbow) = (
            limit("left_hip_pitch_joint"),
            limit("left_knee_joint"),
            limit("left_ankle_pitch_joint"),
            limit("waist_pitch_joint"),
            limit("left_shoulder_pitch_joint"),
            limit("left_elbow_joint"),
        );
        let limited = [hip, knee, ankle, bend, shoulder, elbow];
        let pairs = [2.0, 2.0, 2.0, 1.0, 2.0, 2.0];
        let mut lowest = limited.map(|link| link.lowest);
        let mut highest = limited.map(|link| link.highest);
        // Beyond these the tilted joints that help to swing the limb reach their own stops.
        lowest[HIP - 3] = -1.4;
        highest[HIP - 3] = 0.9;
        lowest[SHOULDER - 3] = -2.5;
        highest[SHOULDER - 3] = 1.5;
        Limbs {
            ankle_rolls: SIDES.map(|side| robot.joint(&format!("{side}_ankle_roll_joint"))),
            hips,
            shoulders,
            simple,
            parts: robot.links.iter().map(|link| part_named(&link.name)).collect(),
            markers: ["hip_yaw", "knee", "shoulder_yaw", "elbow"]
                .map(|part| SIDES.map(|side| robot.link(&format!("{side}_{part}_link")))),
            foot: SIDES.map(|side| robot.link(&format!("{side}_ankle_pitch_link"))),
            torso: robot.link("torso_link"),
            hip_hinge,
            hip_to_thigh,
            shoulder_hinge,
            shoulder_to_arm,
            most_torque: std::array::from_fn(|k| pairs[k] * limited[k].most_torque),
            lowest,
            highest,
            most_speed: limited.map(|link| link.most_speed),
        }
    }

    pub fn part_of(&self, link: usize) -> Part {
        self.parts[link]
    }

    /// The joint angles for a shape, with the legs turned sideways by `stance` and tilted soles.
    /// Joints that already hold a similar shape make it faster.
    pub fn pose(&self, shape: &Shape, stance: &Stance, joints: &mut Joints) {
        let limbs = [
            (&self.hips, &stance.legs * &pitched(shape[HIP])),
            (&self.shoulders, pitched(shape[SHOULDER])),
        ];
        for (balls, target) in limbs {
            for ball in balls {
                let guess = ball.joints.map(|joint| joints[joint]);
                let found = ball.reach(&target, &guess);
                for (joint, value) in ball.joints.iter().zip(found) {
                    joints[*joint] = value;
                }
            }
        }
        for (joint, place) in &self.simple {
            joints[*joint] = shape[*place];
        }
        for joint in self.ankle_rolls {
            joints[joint] = stance.sole_tilt;
        }
    }

    /// Joint rates that go with the rates of a shape, for joints that hold that shape.
    pub fn rates(&self, joints: &Joints, rates: &Shape) -> Joints {
        let mut out = [0.0; JOINTS];
        for (balls, rate) in [(&self.hips, rates[HIP]), (&self.shoulders, rates[SHOULDER])] {
            for ball in balls {
                let (_, axes, _) = ball.forward(&ball.joints.map(|joint| joints[joint]));
                let found = combination(&axes, &[0.0, rate, 0.0]);
                for (joint, value) in ball.joints.iter().zip(found) {
                    out[*joint] = value;
                }
            }
        }
        for (joint, place) in &self.simple {
            out[*joint] = rates[*place];
        }
        out
    }

    /// Joint torques that do the same work as torques of the side view, shared by both sides.
    pub fn torques(&self, joints: &Joints, torques: &SideTorques) -> Joints {
        let mut out = [0.0; JOINTS];
        for (balls, torque) in
            [(&self.hips, torques[HIP - 3]), (&self.shoulders, torques[SHOULDER - 3])]
        {
            for ball in balls {
                let (_, axes, _) = ball.forward(&ball.joints.map(|joint| joints[joint]));
                for (joint, axis) in ball.joints.iter().zip(axes) {
                    out[*joint] = 0.5 * torque * axis[1];
                }
            }
        }
        for (joint, place) in &self.simple {
            let share = if *place == WAIST { 1.0 } else { 0.5 };
            out[*joint] = share * torques[*place - 3];
        }
        out
    }

    /// The side view of the whole robot. `near` is a similar state, which tells how often the robot
    /// has already turned over.
    pub fn seen(&self, state: &State, pose: &Pose, near: &SideState) -> SideState {
        let mut out = [0.0; STATE];
        out[0] = state.position[0];
        out[1] = state.position[2];
        out[2] = unwound(pitch_of(&state.rotation), near[2]);
        let pelvis_rate = state.rates[4];
        let mean = |values: [f64; 2]| 0.5 * (values[0] + values[1]);
        let pitch = |link: usize| {
            unwound(pitch_of(&(&state.rotation.transposed() * &pose.rotations[link])), 0.0)
        };
        let [thigh, shin, arm, fore] = self.markers.map(|pair| mean(pair.map(pitch)));
        let foot = mean(self.foot.map(pitch));
        let torso = pitch(self.torso);
        out[HIP] = thigh;
        out[KNEE] = unwound(shin - thigh, 1.0);
        out[ANKLE] = unwound(foot - shin, 0.0);
        out[WAIST] = torso;
        out[SHOULDER] = unwound(arm - torso, -0.5);
        out[ELBOW] = unwound(fore - arm, 1.0);
        out[FREE] = state.rates[0];
        out[FREE + 1] = state.rates[2];
        out[FREE + 2] = pelvis_rate;
        let joint_rates = state.joint_rates();
        for (balls, place) in [(&self.hips, HIP), (&self.shoulders, SHOULDER)] {
            out[FREE + place] = mean([0, 1].map(|side| {
                let ball = &balls[side];
                let (_, axes, _) = ball.forward(&ball.joints.map(|joint| state.joints[joint]));
                ball.joints
                    .iter()
                    .zip(axes)
                    .map(|(joint, axis)| joint_rates[*joint] * axis[1])
                    .sum()
            }));
        }
        for (joint, place) in &self.simple {
            let share = if *place == WAIST { 1.0 } else { 0.5 };
            out[FREE + place] += share * joint_rates[*joint];
        }
        out
    }
}

fn part_named(link: &str) -> Part {
    let has = |names: &[&str]| names.iter().any(|name| link.contains(name));
    if has(&["hip"]) {
        Part::Thigh
    } else if has(&["knee"]) {
        Part::Shin
    } else if has(&["ankle"]) {
        Part::Foot
    } else if has(&["shoulder"]) {
        Part::UpperArm
    } else if has(&["elbow", "wrist", "hand"]) {
        Part::Forearm
    } else if has(&["torso", "head"]) {
        Part::Torso
    } else {
        Part::Pelvis
    }
}

/// Fits one hinge to the path that the end of three tilted joints takes as the limb swings.
fn hinge_of(ball: &Ball, from: f64, to: f64) -> (Flat, Flat) {
    const SAMPLES: usize = 40;
    let mut gram = Matrix::<4, 4>::ZERO;
    let mut right = [0.0; 4];
    let mut angles = [0.0; 3];
    for sample in 0..=SAMPLES {
        let angle = from + (to - from) * sample as f64 / SAMPLES as f64;
        angles = ball.reach(&pitched(angle), &angles);
        let (_, _, place) = ball.forward(&angles);
        let (sine, cosine) = angle.sin_cos();
        let rows = [([1.0, 0.0, cosine, sine], place[0]), ([0.0, 1.0, -sine, cosine], place[2])];
        for (row, value) in rows {
            for i in 0..4 {
                right[i] += row[i] * value;
                for j in 0..4 {
                    gram[(i, j)] += row[i] * row[j];
                }
            }
        }
    }
    let found = gram.cholesky().map_or([0.0; 4], |factor| factor.solve(&right));
    ([found[0], found[1]], [found[2], found[3]])
}

const _: () = assert!(MOTORS + 3 == FREE);
