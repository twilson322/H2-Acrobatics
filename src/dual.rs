//! Numbers that carry their own derivatives, so that equations are written once and never
//! differentiated by hand.

use std::ops::{Add, Mul, Neg, Sub};

pub trait Number:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    fn constant(value: f64) -> Self;
    fn sin_cos(self) -> (Self, Self);

    fn scaled(self, factor: f64) -> Self {
        self * Self::constant(factor)
    }
}

impl Number for f64 {
    fn constant(value: f64) -> f64 {
        value
    }

    fn sin_cos(self) -> (f64, f64) {
        f64::sin_cos(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Dual<const N: usize> {
    pub value: f64,
    pub slopes: [f64; N],
}

impl<const N: usize> Dual<N> {
    pub fn variable(value: f64, index: usize) -> Self {
        let mut slopes = [0.0; N];
        slopes[index] = 1.0;
        Self { value, slopes }
    }

    fn with(self, value: f64, slope: f64) -> Self {
        Self { value, slopes: self.slopes.map(|old| old * slope) }
    }
}

impl<const N: usize> Number for Dual<N> {
    fn constant(value: f64) -> Self {
        Self { value, slopes: [0.0; N] }
    }

    fn sin_cos(self) -> (Self, Self) {
        let (sine, cosine) = self.value.sin_cos();
        (self.with(sine, cosine), self.with(cosine, -sine))
    }

    fn scaled(self, factor: f64) -> Self {
        self.with(self.value * factor, factor)
    }
}

impl<const N: usize> Add for Dual<N> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            slopes: std::array::from_fn(|k| self.slopes[k] + other.slopes[k]),
        }
    }
}

impl<const N: usize> Sub for Dual<N> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self {
            value: self.value - other.value,
            slopes: std::array::from_fn(|k| self.slopes[k] - other.slopes[k]),
        }
    }
}

#[allow(clippy::suspicious_arithmetic_impl)] // the product rule adds
impl<const N: usize> Mul for Dual<N> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self {
            value: self.value * other.value,
            slopes: std::array::from_fn(|k| {
                self.slopes[k] * other.value + self.value * other.slopes[k]
            }),
        }
    }
}

impl<const N: usize> Neg for Dual<N> {
    type Output = Self;

    fn neg(self) -> Self {
        self.with(-self.value, -1.0)
    }
}
