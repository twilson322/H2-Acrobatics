//! Small matrices whose size is known at compile time.

use std::ops::{Add, AddAssign, Index, IndexMut, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix<const R: usize, const C: usize>(pub [[f64; C]; R]);

pub type Vector<const N: usize> = [f64; N];

impl<const R: usize, const C: usize> Matrix<R, C> {
    pub const ZERO: Self = Self([[0.0; C]; R]);

    pub fn transposed(&self) -> Matrix<C, R> {
        let mut out = Matrix::ZERO;
        for (row, values) in self.0.iter().enumerate() {
            for (column, value) in values.iter().enumerate() {
                out.0[column][row] = *value;
            }
        }
        out
    }

    pub fn times(&self, vector: &Vector<C>) -> Vector<R> {
        std::array::from_fn(|row| dot(&self.0[row], vector))
    }

    /// The product of this matrix's transpose with a vector.
    pub fn transposed_times(&self, vector: &Vector<R>) -> Vector<C> {
        let mut out = [0.0; C];
        for (row, value) in self.0.iter().zip(vector) {
            for (sum, entry) in out.iter_mut().zip(row) {
                *sum += entry * value;
            }
        }
        out
    }

    pub fn scaled(&self, factor: f64) -> Self {
        Self(self.0.map(|row| row.map(|value| value * factor)))
    }
}

impl<const N: usize> Matrix<N, N> {
    pub fn identity() -> Self {
        Self::diagonal(&[1.0; N])
    }

    pub fn diagonal(values: &Vector<N>) -> Self {
        let mut out = Self::ZERO;
        for (index, value) in values.iter().enumerate() {
            out.0[index][index] = *value;
        }
        out
    }

    pub fn symmetrized(&self) -> Self {
        Self(std::array::from_fn(|row| {
            std::array::from_fn(|column| 0.5 * (self.0[row][column] + self.0[column][row]))
        }))
    }

    /// The lower triangular factor, or nothing if the matrix is not positive definite.
    pub fn cholesky(&self) -> Option<Cholesky<N>> {
        let mut lower = Self::ZERO;
        for column in 0..N {
            let pivot = self.0[column][column]
                - lower.0[column][..column].iter().map(|value| value * value).sum::<f64>();
            if pivot <= 0.0 || !pivot.is_finite() {
                return None;
            }
            let root = pivot.sqrt();
            lower.0[column][column] = root;
            for row in column + 1..N {
                let known: f64 = lower.0[row][..column]
                    .iter()
                    .zip(&lower.0[column][..column])
                    .map(|(a, b)| a * b)
                    .sum();
                lower.0[row][column] = (self.0[row][column] - known) / root;
            }
        }
        Some(Cholesky { lower })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Cholesky<const N: usize> {
    lower: Matrix<N, N>,
}

impl<const N: usize> Cholesky<N> {
    pub fn solve(&self, right: &Vector<N>) -> Vector<N> {
        let lower = &self.lower.0;
        let mut out = *right;
        for row in 0..N {
            let known = dot_slices(&lower[row][..row], &out[..row]);
            out[row] = (out[row] - known) / lower[row][row];
        }
        for row in (0..N).rev() {
            let known: f64 = (row + 1..N).map(|below| lower[below][row] * out[below]).sum();
            out[row] = (out[row] - known) / lower[row][row];
        }
        out
    }

    pub fn solve_columns<const C: usize>(&self, right: &Matrix<N, C>) -> Matrix<N, C> {
        let columns = right.transposed();
        Matrix(columns.0.map(|column| self.solve(&column))).transposed()
    }
}

impl<const R: usize, const K: usize, const C: usize> Mul<&Matrix<K, C>> for &Matrix<R, K> {
    type Output = Matrix<R, C>;

    fn mul(self, right: &Matrix<K, C>) -> Matrix<R, C> {
        let mut out = Matrix::ZERO;
        for (sums, left_row) in out.0.iter_mut().zip(&self.0) {
            for (factor, right_row) in left_row.iter().zip(&right.0) {
                if *factor == 0.0 {
                    continue;
                }
                for (sum, value) in sums.iter_mut().zip(right_row) {
                    *sum += factor * value;
                }
            }
        }
        out
    }
}

impl<const R: usize, const C: usize> Add for Matrix<R, C> {
    type Output = Self;

    fn add(mut self, other: Self) -> Self {
        self += other;
        self
    }
}

impl<const R: usize, const C: usize> AddAssign for Matrix<R, C> {
    fn add_assign(&mut self, other: Self) {
        for (row, other_row) in self.0.iter_mut().zip(&other.0) {
            for (value, other_value) in row.iter_mut().zip(other_row) {
                *value += other_value;
            }
        }
    }
}

impl<const R: usize, const C: usize> Neg for Matrix<R, C> {
    type Output = Self;

    fn neg(self) -> Self {
        self.scaled(-1.0)
    }
}

impl<const R: usize, const C: usize> Sub for Matrix<R, C> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl<const R: usize, const C: usize> Index<(usize, usize)> for Matrix<R, C> {
    type Output = f64;

    fn index(&self, (row, column): (usize, usize)) -> &f64 {
        &self.0[row][column]
    }
}

impl<const R: usize, const C: usize> IndexMut<(usize, usize)> for Matrix<R, C> {
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut f64 {
        &mut self.0[row][column]
    }
}

pub fn dot<const N: usize>(a: &Vector<N>, b: &Vector<N>) -> f64 {
    dot_slices(a, b)
}

fn dot_slices(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub fn plus<const N: usize>(a: &Vector<N>, b: &Vector<N>) -> Vector<N> {
    std::array::from_fn(|index| a[index] + b[index])
}

pub fn minus<const N: usize>(a: &Vector<N>, b: &Vector<N>) -> Vector<N> {
    std::array::from_fn(|index| a[index] - b[index])
}

pub fn times<const N: usize>(a: &Vector<N>, factor: f64) -> Vector<N> {
    a.map(|value| value * factor)
}
