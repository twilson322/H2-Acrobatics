//! Rotations, and motion and force of rigid bodies seen from the world's origin.

use crate::matrix::{Matrix, Vector, dot, minus, plus, times};

pub type Vec3 = Vector<3>;
pub type Mat3 = Matrix<3, 3>;

pub fn cross(a: &Vec3, b: &Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn norm(a: &Vec3) -> f64 {
    dot(a, a).sqrt()
}

pub fn rotation_about(axis: &Vec3, angle: f64) -> Mat3 {
    let [x, y, z] = *axis;
    let (s, c) = angle.sin_cos();
    let k = 1.0 - c;
    Matrix([
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [x * y * k + z * s, c + y * y * k, y * z * k - x * s],
        [x * z * k - y * s, y * z * k + x * s, c + z * z * k],
    ])
}

/// Fixed-axis roll, pitch and yaw, as robot description files give them.
pub fn from_roll_pitch_yaw([roll, pitch, yaw]: Vec3) -> Mat3 {
    let turn = |axis: Vec3, angle| rotation_about(&axis, angle);
    &(&turn([0.0, 0.0, 1.0], yaw) * &turn([0.0, 1.0, 0.0], pitch)) * &turn([1.0, 0.0, 0.0], roll)
}

/// The rotation vector: its direction is the axis and its length the angle.
pub fn rotation_vector(rotation: &Mat3) -> Vec3 {
    let m = &rotation.0;
    let twice_sine = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let cosine = (0.5 * (m[0][0] + m[1][1] + m[2][2] - 1.0)).clamp(-1.0, 1.0);
    let sine = 0.5 * norm(&twice_sine);
    let angle = sine.atan2(cosine);
    if sine > 1e-6 {
        return times(&twice_sine, 0.5 * angle / sine);
    }
    if cosine > 0.0 {
        return times(&twice_sine, 0.5);
    }
    // Half a turn: the axis is the largest column of rotation + identity.
    let column = (0..3).max_by(|&a, &b| m[a][a].total_cmp(&m[b][b])).unwrap_or(0);
    let mut axis: Vec3 = std::array::from_fn(|row| m[row][column]);
    axis[column] += 1.0;
    times(&axis, std::f64::consts::PI / norm(&axis))
}

/// Removes the drift that repeated small rotations leave behind.
pub fn orthonormal(rotation: &Mat3) -> Mat3 {
    let columns = rotation.transposed();
    let x = times(&columns.0[0], 1.0 / norm(&columns.0[0]));
    let y = minus(&columns.0[1], &times(&x, dot(&x, &columns.0[1])));
    let y = times(&y, 1.0 / norm(&y));
    Matrix([x, y, cross(&x, &y)]).transposed()
}

/// Turning rate, and the velocity of the point of the body that is at the world's origin.
#[derive(Clone, Copy, Debug, Default)]
pub struct Motion {
    pub turn: Vec3,
    pub shift: Vec3,
}

impl Motion {
    pub fn plus(&self, other: &Motion) -> Motion {
        Motion { turn: plus(&self.turn, &other.turn), shift: plus(&self.shift, &other.shift) }
    }

    pub fn scaled(&self, factor: f64) -> Motion {
        Motion { turn: times(&self.turn, factor), shift: times(&self.shift, factor) }
    }

    /// How fast a motion that is fixed to a body moving with `self` changes.
    pub fn carries(&self, other: &Motion) -> Motion {
        Motion {
            turn: cross(&self.turn, &other.turn),
            shift: plus(&cross(&self.turn, &other.shift), &cross(&self.shift, &other.turn)),
        }
    }

    pub fn at(&self, point: &Vec3) -> Vec3 {
        plus(&self.shift, &cross(&self.turn, point))
    }

    pub fn power(&self, load: &Load) -> f64 {
        dot(&self.turn, &load.torque) + dot(&self.shift, &load.force)
    }
}

/// A force, and its torque about the world's origin.
#[derive(Clone, Copy, Debug, Default)]
pub struct Load {
    pub torque: Vec3,
    pub force: Vec3,
}

impl Load {
    pub fn at(point: &Vec3, force: &Vec3) -> Load {
        Load { torque: cross(point, force), force: *force }
    }

    pub fn plus(&self, other: &Load) -> Load {
        Load { torque: plus(&self.torque, &other.torque), force: plus(&self.force, &other.force) }
    }

    pub fn minus(&self, other: &Load) -> Load {
        Load { torque: minus(&self.torque, &other.torque), force: minus(&self.force, &other.force) }
    }
}

/// Mass, mass times center, and inertia about the origin of the frame it is given in. Bodies that
/// are joined add up.
#[derive(Clone, Copy, Debug)]
pub struct Inertia {
    pub mass: f64,
    pub moment: Vec3,
    pub about_origin: Mat3,
}

impl Inertia {
    pub const ZERO: Inertia = Inertia { mass: 0.0, moment: [0.0; 3], about_origin: Matrix::ZERO };

    pub fn new(mass: f64, center: &Vec3, about_center: &Mat3) -> Inertia {
        Inertia {
            mass,
            moment: times(center, mass),
            about_origin: *about_center + spread(mass, center),
        }
    }

    pub fn center(&self) -> Vec3 {
        times(&self.moment, 1.0 / self.mass)
    }

    pub fn about_center(&self) -> Mat3 {
        self.about_origin - spread(self.mass, &self.center())
    }

    pub fn plus(&self, other: &Inertia) -> Inertia {
        Inertia {
            mass: self.mass + other.mass,
            moment: plus(&self.moment, &other.moment),
            about_origin: self.about_origin + other.about_origin,
        }
    }

    /// The same body seen from a frame in which its own frame is turned and shifted.
    pub fn placed(&self, rotation: &Mat3, position: &Vec3) -> Inertia {
        if self.mass == 0.0 {
            return *self;
        }
        let center = plus(&rotation.times(&self.center()), position);
        let turned = &(rotation * &self.about_center()) * &rotation.transposed();
        Inertia::new(self.mass, &center, &turned)
    }

    pub fn times(&self, motion: &Motion) -> Load {
        Load {
            torque: plus(
                &self.about_origin.times(&motion.turn),
                &cross(&self.moment, &motion.shift),
            ),
            force: plus(&times(&motion.shift, self.mass), &cross(&motion.turn, &self.moment)),
        }
    }

    /// The load that the body's own momentum needs while it moves.
    pub fn gyroscopic(&self, motion: &Motion) -> Load {
        let momentum = self.times(motion);
        Load {
            torque: plus(
                &cross(&motion.turn, &momentum.torque),
                &cross(&motion.shift, &momentum.force),
            ),
            force: cross(&motion.turn, &momentum.force),
        }
    }
}

/// Inertia of a point mass about the origin.
fn spread(mass: f64, center: &Vec3) -> Mat3 {
    let square = dot(center, center);
    Matrix(std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            let diagonal = if row == column { square } else { 0.0 };
            mass * (diagonal - center[row] * center[column])
        })
    }))
}
