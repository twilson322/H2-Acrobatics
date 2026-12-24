//! Finds the cheapest motion that obeys the laws of physics and a list of limits.
//!
//! This is iterative LQR with multiple shooting. The motion may start with breaks in it, which the
//! first full steps close (Mastalli and others, 2020). Limits enter through an augmented
//! Lagrangian (Howell and others, 2019).

use crate::matrix::{Matrix, Vector, dot, minus, plus, times};

/// A limit that should stay at or below zero, or exactly at zero if it is an equation.
#[derive(Clone, Copy, Debug)]
pub struct Limit<const X: usize, const U: usize> {
    pub value: f64,
    pub by_state: Vector<X>,
    pub by_control: Vector<U>,
    pub exact: bool,
}

/// A cost and its first and second derivatives.
#[derive(Clone, Copy, Debug)]
pub struct Cost<const X: usize, const U: usize> {
    pub value: f64,
    pub by_state: Vector<X>,
    pub by_control: Vector<U>,
    pub state_state: Matrix<X, X>,
    pub control_control: Matrix<U, U>,
    pub control_state: Matrix<U, X>,
}

impl<const X: usize, const U: usize> Cost<X, U> {
    pub const ZERO: Self = Self {
        value: 0.0,
        by_state: [0.0; X],
        by_control: [0.0; U],
        state_state: Matrix::ZERO,
        control_control: Matrix::ZERO,
        control_state: Matrix::ZERO,
    };

    /// Adds half of a weight times the square of a value.
    pub fn add_square(
        &mut self,
        weight: f64,
        value: f64,
        by_state: &Vector<X>,
        by_control: &Vector<U>,
    ) {
        self.value += 0.5 * weight * value * value;
        self.add_curved(weight * value, weight, by_state, by_control);
    }

    fn add_curved(&mut self, slope: f64, curve: f64, by_state: &Vector<X>, by_control: &Vector<U>) {
        for (row, a) in by_state.iter().enumerate().filter(|(_, a)| **a != 0.0) {
            self.by_state[row] += slope * a;
            for (sum, b) in self.state_state.0[row].iter_mut().zip(by_state) {
                *sum += curve * a * b;
            }
        }
        for (row, a) in by_control.iter().enumerate().filter(|(_, a)| **a != 0.0) {
            self.by_control[row] += slope * a;
            for (sum, b) in self.control_control.0[row].iter_mut().zip(by_control) {
                *sum += curve * a * b;
            }
            for (sum, b) in self.control_state.0[row].iter_mut().zip(by_state) {
                *sum += curve * a * b;
            }
        }
    }
}

pub struct Expansion<const X: usize, const U: usize> {
    pub next: Vector<X>,
    pub next_by_state: Matrix<X, X>,
    pub next_by_control: Matrix<X, U>,
    pub cost: Cost<X, U>,
    pub limits: Vec<Limit<X, U>>,
}

pub trait Problem<const X: usize, const U: usize> {
    /// Number of steps. The last state comes after the last step.
    fn steps(&self) -> usize;
    fn next(&self, step: usize, state: &Vector<X>, control: &Vector<U>) -> Vector<X>;
    fn expand(&self, step: usize, state: &Vector<X>, control: &Vector<U>) -> Expansion<X, U>;
    fn cost(&self, step: usize, state: &Vector<X>, control: &Vector<U>) -> f64;
    fn limits(&self, step: usize, state: &Vector<X>, control: &Vector<U>) -> Vec<(f64, bool)>;
    fn last_cost(&self, state: &Vector<X>) -> Cost<X, U>;
}

#[derive(Clone, Debug)]
pub struct Motion<const X: usize, const U: usize> {
    pub states: Vec<Vector<X>>,
    pub controls: Vec<Vector<U>>,
    /// How the controls answer to a state that is off.
    pub gains: Vec<Matrix<U, X>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub rounds: usize,     // of raising the price of broken limits
    pub iterations: usize, // in each round
    pub first_price: f64,
    pub price_growth: f64,
    pub tolerance: f64, // largest limit violation that is accepted
}

#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub iterations: usize,
    pub cost: f64,
    pub worst_limit: f64,
    pub worst_break: f64,
}

#[derive(Clone)]
pub struct Optimizer<const X: usize, const U: usize> {
    pub motion: Motion<X, U>,
    multipliers: Vec<Vec<f64>>,
    pub price: f64,
    /// Added to the curvature by the controls when a step does not help.
    damping: f64,
}

struct Sweep<const U: usize> {
    moves: Vec<Vector<U>>,
    promised: (f64, f64), // first and second order change of the cost
}

const STEP_SIZES: [f64; 7] = [1.0, 0.6, 0.3, 0.15, 0.07, 0.03, 0.01];
const MOST_DAMPING: f64 = 1e8;

impl<const X: usize, const U: usize> Optimizer<X, U> {
    pub fn new(states: Vec<Vector<X>>, controls: Vec<Vector<U>>) -> Self {
        let steps = controls.len();
        assert_eq!(states.len(), steps + 1, "a motion has one more state than controls");
        Self {
            motion: Motion { states, controls, gains: vec![Matrix::ZERO; steps] },
            multipliers: vec![Vec::new(); steps],
            price: 1.0,
            damping: 1e-6,
        }
    }

    pub fn solve(&mut self, problem: &impl Problem<X, U>, settings: &Settings) -> Report {
        self.price = settings.first_price;
        let mut iterations = 0;
        loop {
            for _ in 0..settings.iterations {
                iterations += 1;
                if !self.improve(problem) {
                    break;
                }
            }
            let report = self.report(problem, iterations);
            let done = report.worst_limit < settings.tolerance && report.worst_break < 1e-6;
            if done || iterations >= settings.rounds * settings.iterations {
                return report;
            }
            self.raise_prices(problem, settings.price_growth);
        }
    }

    pub fn report(&self, problem: &impl Problem<X, U>, iterations: usize) -> Report {
        let Motion { states, controls, .. } = &self.motion;
        let mut report = Report { iterations, cost: 0.0, worst_limit: 0.0, worst_break: 0.0 };
        for step in 0..controls.len() {
            let (state, control) = (&states[step], &controls[step]);
            report.cost += problem.cost(step, state, control);
            for (value, exact) in problem.limits(step, state, control) {
                let broken = if exact { value.abs() } else { value };
                report.worst_limit = report.worst_limit.max(broken);
            }
            let jump = minus(&problem.next(step, state, control), &states[step + 1]);
            report.worst_break = jump.iter().fold(report.worst_break, |most, g| most.max(g.abs()));
        }
        report.cost += problem.last_cost(&states[controls.len()]).value;
        report
    }

    /// One iteration. Says whether it is worth going on.
    pub fn improve(&mut self, problem: &impl Problem<X, U>) -> bool {
        let steps = problem.steps();
        let Motion { states, controls, .. } = &self.motion;
        let mut expansions: Vec<Expansion<X, U>> =
            (0..steps).map(|step| problem.expand(step, &states[step], &controls[step])).collect();
        let breaks: Vec<Vector<X>> =
            (0..steps).map(|step| minus(&expansions[step].next, &states[step + 1])).collect();
        let broken: f64 = breaks.iter().flatten().map(|jump| jump.abs()).sum();
        let mut before = problem.last_cost(&states[steps]).value;
        for (step, expansion) in expansions.iter_mut().enumerate() {
            self.add_limits(step, expansion);
            before += expansion.cost.value;
        }
        loop {
            let Some(sweep) = self.sweep(problem, &expansions, &breaks) else {
                if !self.dampen() {
                    return false;
                }
                continue;
            };
            for size in STEP_SIZES {
                let Some((motion, after)) = self.roll_out(problem, &sweep, &breaks, size) else {
                    continue;
                };
                let promised = size * sweep.promised.0 + 0.5 * size * size * sweep.promised.1;
                let closes = broken > 1e-9;
                // While the motion still has breaks, closing them may cost something.
                let allowed = if closes { before.abs() * 2.0 + 1e3 } else { 0.0 };
                if after - before <= 0.05 * promised.min(0.0) + allowed {
                    self.motion = motion;
                    self.damping = (self.damping / 4.0).max(1e-9);
                    return closes || before - after > 1e-4 * before.abs().max(1.0);
                }
            }
            if !self.dampen() {
                return false;
            }
        }
    }

    fn dampen(&mut self) -> bool {
        self.damping = (self.damping * 10.0).max(1e-6);
        self.damping < MOST_DAMPING
    }

    /// The price of a limit, its slope and its curvature.
    fn charge(&self, multiplier: f64, value: f64, exact: bool) -> (f64, f64, f64) {
        let push = multiplier + self.price * value;
        if exact || push > 0.0 {
            ((push * push - multiplier * multiplier) / (2.0 * self.price), push, self.price)
        } else {
            (-multiplier * multiplier / (2.0 * self.price), 0.0, 0.0)
        }
    }

    fn add_limits(&mut self, step: usize, expansion: &mut Expansion<X, U>) {
        self.multipliers[step].resize(expansion.limits.len(), 0.0);
        for (index, limit) in expansion.limits.iter().enumerate() {
            let (value, slope, curve) =
                self.charge(self.multipliers[step][index], limit.value, limit.exact);
            expansion.cost.value += value;
            if curve > 0.0 {
                expansion.cost.add_curved(slope, curve, &limit.by_state, &limit.by_control);
            }
        }
    }

    /// Works backward through the motion and finds how every control should change.
    fn sweep(
        &mut self,
        problem: &impl Problem<X, U>,
        expansions: &[Expansion<X, U>],
        breaks: &[Vector<X>],
    ) -> Option<Sweep<U>> {
        let last = problem.last_cost(&self.motion.states[expansions.len()]);
        let (mut slope, mut curve) = (last.by_state, last.state_state);
        let mut sweep = Sweep { moves: vec![[0.0; U]; expansions.len()], promised: (0.0, 0.0) };
        for (step, expansion) in expansions.iter().enumerate().rev() {
            let (by_state, by_control) = (&expansion.next_by_state, &expansion.next_by_control);
            let cost = &expansion.cost;
            let ahead = plus(&slope, &curve.times(&breaks[step]));
            let state_slope = plus(&cost.by_state, &by_state.transposed_times(&ahead));
            let control_slope = plus(&cost.by_control, &by_control.transposed_times(&ahead));
            let curve_state = &curve * by_state;
            let curve_control = &curve * by_control;
            let state_transposed = by_state.transposed();
            let control_transposed = by_control.transposed();
            let state_curve = cost.state_state + &state_transposed * &curve_state;
            let mixed = cost.control_state + &control_transposed * &curve_state;
            let mut control_curve = cost.control_control + &control_transposed * &curve_control;
            for k in 0..U {
                control_curve[(k, k)] += self.damping * (1.0 + control_curve[(k, k)]);
            }
            let factor = control_curve.cholesky()?;
            let change = times(&factor.solve(&control_slope), -1.0);
            let gain = -factor.solve_columns(&mixed);
            sweep.promised.0 += dot(&change, &control_slope);
            sweep.promised.1 += dot(&change, &control_curve.times(&change));
            slope = plus(&state_slope, &gain.transposed_times(&control_slope));
            curve = (state_curve + &gain.transposed() * &mixed).symmetrized();
            sweep.moves[step] = change;
            self.motion.gains[step] = gain;
        }
        Some(sweep)
    }

    fn roll_out(
        &self,
        problem: &impl Problem<X, U>,
        sweep: &Sweep<U>,
        breaks: &[Vector<X>],
        size: f64,
    ) -> Option<(Motion<X, U>, f64)> {
        let old = &self.motion;
        let steps = old.controls.len();
        let mut states = Vec::with_capacity(steps + 1);
        let mut controls = Vec::with_capacity(steps);
        let mut cost = 0.0;
        let mut state = old.states[0];
        for step in 0..steps {
            let off = minus(&state, &old.states[step]);
            let answer = plus(&times(&sweep.moves[step], size), &old.gains[step].times(&off));
            let control = plus(&old.controls[step], &answer);
            cost += problem.cost(step, &state, &control);
            for (index, (value, exact)) in
                problem.limits(step, &state, &control).into_iter().enumerate()
            {
                cost += self.charge(self.multipliers[step][index], value, exact).0;
            }
            let next = problem.next(step, &state, &control);
            states.push(state);
            controls.push(control);
            state = minus(&next, &times(&breaks[step], 1.0 - size));
            if !cost.is_finite() || state.iter().any(|value| value.abs() > 1e4) {
                return None;
            }
        }
        cost += problem.last_cost(&state).value;
        states.push(state);
        Some((Motion { states, controls, gains: old.gains.clone() }, cost))
    }

    fn raise_prices(&mut self, problem: &impl Problem<X, U>, growth: f64) {
        for step in 0..self.motion.controls.len() {
            let limits =
                problem.limits(step, &self.motion.states[step], &self.motion.controls[step]);
            self.multipliers[step].resize(limits.len(), 0.0);
            for (multiplier, (value, exact)) in self.multipliers[step].iter_mut().zip(limits) {
                let push = *multiplier + self.price * value;
                *multiplier = if exact { push } else { push.max(0.0) };
            }
        }
        self.price *= growth;
    }
}
