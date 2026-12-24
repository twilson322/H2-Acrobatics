//! What a jump or flip has to do, as a problem for the optimizer.

use crate::dual::Dual;
use crate::matrix::{Matrix, dot, plus, times};
use crate::optimizer::{Cost, Expansion, Limit, Motion, Optimizer, Problem, Report, Settings};
use crate::robot::GRAVITY;
use crate::side_view::{
    Contact, FREE, KNEE, MOTORS, PUSHES, STATE, Shape, SideState, SideTorques, SideView, Slopes,
};

pub const STEP: f64 = 0.01; // s
/// A body that spins fast needs finer steps than the torques.
const PARTS_OF_STEP: usize = 2;
const PART: f64 = STEP / PARTS_OF_STEP as f64;
const TURN: f64 = std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trick {
    /// Full turns, backward if negative.
    pub flips: f64,
    /// How far the center of mass rises in the air, in m.
    pub rise: f64,
    /// How far forward the feet land, in m.
    pub distance: f64,
    /// Height of the place it lands on, in m.
    pub landing_height: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Move {
    Push(Contact),
    Fly,
    /// The instant at which the soles hit the ground.
    Land,
    Settle,
}

const CROUCH_SECONDS: f64 = 0.7;
const TOES_SECONDS: f64 = 0.06;
const SETTLE_SECONDS: f64 = 1.5;
/// Used while planning, so that the floor may be a little more slippery than expected.
const PLANNED_FRICTION: f64 = 0.5;
const LEAST_PUSH: f64 = 60.0; // N under each end of the soles
const TORQUE_SHARE: f64 = 0.85; // of the most, to leave some for corrections
const SPEED_SHARE: f64 = 0.7; // of the most
const CLEARANCE: f64 = 0.03; // m
/// Price of leaving the bent-legged shape in which a landing is softest.
const LANDING_HOLD: f64 = 30.0;
/// Price of joint rates. Without it the torques shake, and then the steps are too coarse.
const CALM: f64 = 0.02;
/// Prices of leaving a finished plan while it is carried out: places, then rates.
const FOLLOW: SideState = [
    20.0, 50.0, 50.0, 10.0, 10.0, 10.0, 10.0, 3.0, 3.0, 2.0, 2.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.03,
    0.03,
];
const FOLLOW_TORQUE: f64 = 2e-5;
const LEAN_WEIGHT: f64 = 60.0;
const SPOT_WEIGHT: f64 = 100.0;
const LANDING_SLACK: f64 = 0.35; // m that the landing may move while in the air
const FOLLOW_LIMIT_PRICE: f64 = 1000.0;
const PLANNED_SLACK: f64 = 0.005; // m

pub const STANDING: Shape = [0.0, 0.0, 0.0, -0.35, 0.7, -0.35, 0.0, 0.1, 0.5];
const LANDING: Shape = [0.0, 0.0, 0.0, -0.7, 1.0, -0.4, 0.1, 0.0, 0.5];
const TUCKED: Shape = [0.0, 0.0, 0.0, -1.35, 2.2, -0.6, 0.35, -0.7, 0.9];

#[derive(Clone)]
pub struct Plan {
    side: SideView,
    pub trick: Trick,
    moves: Vec<Move>,
    start: SideState,
    finish: SideState,
    toe_x: f64,
    first_in_air: usize,
    flight_steps: usize,
    /// How far the feet may land from the target, in m.
    spot_slack: f64,
    /// From the toes back to the pelvis when standing.
    pelvis_back: f64,
    /// A finished plan that new ones should stay close to.
    nominal: Option<Motion<STATE, MOTORS>>,
}

/// A standing robot whose toes are at a place on the floor.
pub fn standing(side: &SideView, toe_x: f64, height: f64, pitch: f64) -> SideState {
    let mut state = [0.0; STATE];
    state[..FREE].copy_from_slice(&STANDING);
    let toe = side.sole_point(&state, &side.toe);
    state[0] = toe_x - toe[0].value;
    state[1] = height - toe[1].value;
    // Lean the whole robot over its feet, joint by joint, until its center is above them.
    for _ in 0..20 {
        let (center, ..) = side.center_and_spin(&state);
        let wanted = toe_x - 0.5 * (side.toe[0] - side.heel[0]) - 0.01;
        let miss = center[0] - wanted;
        state[5] += 0.8 * miss;
        state[3] -= 0.8 * miss;
        let toe = side.sole_point(&state, &side.toe);
        state[0] += toe_x - toe[0].value;
        state[1] += height - toe[1].value;
    }
    state[2] += pitch;
    if pitch != 0.0 {
        let level = side.sole_point(&state, &side.toe);
        state[0] += toe_x - level[0].value;
        state[1] += height - level[1].value;
    }
    state
}

impl Plan {
    pub fn new(side: &SideView, trick: Trick) -> Plan {
        let up = (2.0 * trick.rise / GRAVITY).sqrt();
        let down = (2.0 * (trick.rise - trick.landing_height).max(0.02) / GRAVITY).sqrt();
        let count = |seconds: f64| (seconds / STEP).round() as usize;
        let flight_steps = count(up + down);
        let mut moves = vec![Move::Push(Contact::Flat); count(CROUCH_SECONDS)];
        moves.extend(vec![Move::Push(Contact::Toes); count(TOES_SECONDS)]);
        let first_in_air = moves.len();
        moves.extend(vec![Move::Fly; flight_steps]);
        moves.push(Move::Land);
        moves.extend(vec![Move::Settle; count(SETTLE_SECONDS)]);
        let toe_x = side.toe[0];
        let pitch = TURN * trick.flips;
        let finish = standing(side, toe_x + trick.distance, trick.landing_height, pitch);
        Plan {
            pelvis_back: finish[0] - toe_x - trick.distance,
            spot_slack: PLANNED_SLACK,
            nominal: None,
            start: standing(side, toe_x, 0.0, 0.0),
            finish,
            side: side.clone(),
            trick,
            moves,
            toe_x,
            first_in_air,
            flight_steps,
        }
    }

    pub fn idle(&self) -> Motion<STATE, MOTORS> {
        let states = (0..=self.moves.len()).map(|step| self.sketch(step)).collect();
        Optimizer::new(states, vec![[0.0; MOTORS]; self.moves.len()]).motion
    }

    pub fn takeoff(&self) -> usize {
        self.first_in_air
    }

    pub fn touchdown(&self) -> usize {
        self.first_in_air + self.flight_steps
    }

    pub fn contact(&self, step: usize) -> Contact {
        match self.moves[step] {
            Move::Push(contact) => contact,
            Move::Fly | Move::Land => Contact::Air,
            Move::Settle => Contact::Flat,
        }
    }

    /// Share of the flight that has passed, below 0 before it and above 1 after it.
    fn flown(&self, step: usize) -> f64 {
        (step as f64 - self.first_in_air as f64) / self.flight_steps as f64
    }

    /// A rough idea of the motion, which the optimizer starts from and is gently held to.
    fn sketch(&self, step: usize) -> SideState {
        let share = self.flown(step);
        if share <= 0.0 {
            let mut out = self.start;
            // Down and up again.
            let depth = (std::f64::consts::PI
                * (1.0 + share * self.flight_steps as f64 / self.first_in_air as f64))
                .sin();
            for joint in 3..6 {
                out[joint] += 0.9 * depth * (TUCKED[joint] - STANDING[joint]) * 0.7;
            }
            out[1] -= 0.2 * depth;
            return out;
        }
        if self.moves.get(step) == Some(&Move::Land) {
            let mut out = self.finish;
            out[3..FREE].copy_from_slice(&LANDING[3..]);
            return out;
        }
        if share >= 1.0 {
            return self.finish;
        }
        let mut out = [0.0; STATE];
        let seconds = self.flight_steps as f64 * STEP;
        let tuck = if self.trick.flips == 0.0 { 0.45 } else { 1.0 };
        let folded = tuck * (std::f64::consts::PI * share).sin();
        for k in 0..FREE {
            out[k] = self.start[k] + share * (self.finish[k] - self.start[k]);
            out[FREE + k] = (self.finish[k] - self.start[k]) / seconds;
        }
        for joint in 3..FREE {
            out[joint] = STANDING[joint] + folded * (TUCKED[joint] - STANDING[joint]);
        }
        let time = share * seconds;
        let speed = (2.0 * GRAVITY * self.trick.rise).sqrt();
        out[1] = self.start[1] + speed * time - 0.5 * GRAVITY * time * time;
        out[FREE + 1] = speed - GRAVITY * time;
        out
    }

    /// The state and torques that cost nothing.
    fn wanted(&self, step: usize) -> (SideState, SideTorques) {
        match &self.nominal {
            Some(motion) => (motion.states[step], motion.controls[step]),
            None => (self.sketch(step), [0.0; MOTORS]),
        }
    }

    /// How much leaving that state costs, for each part of it.
    fn hold(&self, step: usize) -> SideState {
        if self.nominal.is_some() {
            let mut weights = FOLLOW;
            if self.moves[step] == Move::Settle {
                // The feet may have landed elsewhere, and `lean` takes care of that.
                weights[0] = 0.0;
            }
            return weights;
        }
        let mut weights = [0.0; STATE];
        let (shape, rate) = match self.moves[step] {
            Move::Push(_) => (0.3, CALM),
            Move::Fly => (0.5, CALM),
            Move::Land => (LANDING_HOLD, CALM),
            Move::Settle => (1.0, 0.05),
        };
        for joint in 3..FREE {
            weights[joint] = shape;
            weights[FREE + joint] = rate;
        }
        match self.moves[step] {
            Move::Fly => weights[FREE + 2] = 0.05,
            Move::Settle => {
                weights[1..3].copy_from_slice(&[1.0, 4.0]);
                weights[FREE..FREE + 3].copy_from_slice(&[1.0, 2.0, 1.0]);
            }
            Move::Push(_) | Move::Land => {}
        }
        weights
    }

    /// The feet should land near the target, and then the pelvis should come to rest at the right
    /// place over them. Gives a weight, how far off it is, and the slopes of that.
    fn lean(&self, step: usize, state: &SideState) -> Option<(f64, f64, SideState)> {
        match self.moves[step] {
            Move::Settle => {
                let (off, slopes) = self.pelvis_off(state);
                let Some(motion) = &self.nominal else { return Some((3.0, off, slopes)) };
                let planned = self.pelvis_off(&motion.states[step]).0;
                Some((LEAN_WEIGHT, off - planned, slopes))
            }
            Move::Land => {
                let toe = self.side.sole_point(state, &self.side.toe)[0];
                Some((SPOT_WEIGHT, toe.value - self.toe_x - self.trick.distance, toe.slopes))
            }
            Move::Push(_) | Move::Fly => None,
        }
    }

    fn pelvis_off(&self, state: &SideState) -> (f64, SideState) {
        let toe = self.side.sole_point(state, &self.side.toe)[0];
        let mut slopes = toe.slopes.map(|slope| -slope);
        slopes[0] += 1.0;
        (state[0] - toe.value - self.pelvis_back, slopes)
    }

    fn torque_price(&self, step: usize) -> SideTorques {
        const PRICE: SideTorques = [1e-5, 1e-5, 1.5e-4, 1e-4, 1e-4, 4e-4];
        match (self.moves[step], &self.nominal) {
            (Move::Land, _) => [1e-2; MOTORS],
            (_, Some(_)) => [FOLLOW_TORQUE; MOTORS],
            _ => PRICE,
        }
    }

    /// Limits on the state alone.
    fn state_limits(&self, step: usize, state: &SideState, out: &mut Vec<Limit<STATE, MOTORS>>) {
        let mut add = |value: f64, by_state: SideState, exact: bool| {
            out.push(Limit { value, by_state, by_control: [0.0; MOTORS], exact });
        };
        let mut one = |place: usize, limit: f64, sign: f64| {
            let mut slope = [0.0; STATE];
            slope[place] = sign;
            add(sign * (state[place] - limit), slope, false);
        };
        for joint in 0..MOTORS {
            let fastest = SPEED_SHARE * self.side.most_speed[joint];
            one(3 + joint, self.side.highest[joint] - 0.03, 1.0);
            one(3 + joint, self.side.lowest[joint] + 0.03, -1.0);
            one(FREE + 3 + joint, fastest, 1.0);
            one(FREE + 3 + joint, -fastest, -1.0);
        }
        one(KNEE, 0.12, -1.0); // a straight knee cannot push
        let height = self.trick.landing_height;
        match self.moves[step] {
            Move::Land => {
                let toe = self.side.sole_point(state, &self.side.toe);
                let heel = self.side.sole_point(state, &self.side.heel);
                let target = self.toe_x + self.trick.distance;
                let back = toe[0].slopes.map(|slope| -slope);
                // On a box the heels must not hang over the edge.
                let shortest =
                    if height > 0.0 { self.spot_slack.min(0.06) } else { self.spot_slack };
                add(toe[0].value - target - self.spot_slack, toe[0].slopes, false);
                add(target - shortest - toe[0].value, back, false);
                add(toe[1].value - height, toe[1].slopes, true);
                add(heel[1].value - height, heel[1].slopes, true);
            }
            Move::Fly => {
                let share = self.flown(step);
                let points = [self.side.toe, self.side.heel]
                    .map(|point| self.side.sole_point(state, &point));
                let near_ends = step < self.first_in_air + 5 || step + 5 > self.touchdown();
                let climbing = height > 0.0 && share < 0.45;
                for [x, z, ..] in points {
                    let floor = if climbing { 0.0 } else { height };
                    let clear = if near_ends { -0.01 } else { CLEARANCE };
                    let above: Dual<STATE> = z;
                    add(floor + clear - above.value, above.slopes.map(|slope| -slope), false);
                    if climbing {
                        add(x.value - (self.box_front() - CLEARANCE), x.slopes, false);
                    }
                }
            }
            Move::Push(_) | Move::Settle => {}
        }
    }

    /// The front of a box that leaves room for the heels to land on it.
    pub fn box_front(&self) -> f64 {
        self.toe_x + self.trick.distance - (self.side.toe[0] - self.side.heel[0]) - 0.12
    }

    /// Limits on the ground's push, as values and their slopes by the push.
    fn push_limits(contact: Contact) -> Vec<([f64; PUSHES], f64)> {
        let grip = PLANNED_FRICTION;
        match contact {
            Contact::Air => Vec::new(),
            Contact::Toes => vec![
                ([0.0, -1.0, 0.0], LEAST_PUSH),
                ([0.0, -grip, 1.0], 0.0),
                ([0.0, -grip, -1.0], 0.0),
            ],
            Contact::Flat => vec![
                ([-1.0, 0.0, 0.0], LEAST_PUSH),
                ([0.0, -1.0, 0.0], LEAST_PUSH),
                ([-grip, -grip, 1.0], 0.0),
                ([-grip, -grip, -1.0], 0.0),
            ],
        }
    }

    /// A finished motion with gains that bring the robot back to it, rather than find a new one.
    pub fn follow(&self, motion: Motion<STATE, MOTORS>) -> Motion<STATE, MOTORS> {
        let mut optimizer = Optimizer::new(motion.states.clone(), motion.controls.clone());
        optimizer.price = FOLLOW_LIMIT_PRICE;
        let close = Plan { spot_slack: LANDING_SLACK, nominal: Some(motion), ..self.clone() };
        optimizer.improve(&close);
        optimizer.motion
    }

    /// Moves on by the midpoint rule, with the slopes of the result.
    fn part_of_step(
        &self,
        state: &SideState,
        torques: &SideTorques,
        contact: Contact,
        accelerations: &Shape,
        slopes: &Slopes,
    ) -> (SideState, Matrix<STATE, STATE>, Matrix<STATE, MOTORS>) {
        let middle = plus(state, &times(&changes(state, accelerations), 0.5 * PART));
        let (halfway, halfway_slopes) = self.side.accelerate_with_slopes(&middle, torques, contact);
        let next = plus(state, &times(&changes(&middle, &halfway.accelerations), PART));
        let (by_state, by_torque) = change_slopes(slopes);
        let (by_middle, by_middle_torque) = change_slopes(&halfway_slopes);
        let middle_by_state = Matrix::identity() + by_state.scaled(0.5 * PART);
        let next_by_state = Matrix::identity() + (&by_middle * &middle_by_state).scaled(PART);
        let next_by_torque =
            (by_middle_torque + (&by_middle * &by_torque).scaled(0.5 * PART)).scaled(PART);
        (next, next_by_state, next_by_torque)
    }

    /// Plans the trick from a standing start.
    pub fn solve(&self, settings: &Settings) -> (Optimizer<STATE, MOTORS>, Report) {
        let states = (0..=self.steps()).map(|step| self.sketch(step.min(self.steps()))).collect();
        let mut optimizer = Optimizer::new(states, vec![[0.0; MOTORS]; self.steps()]);
        let report = optimizer.solve(self, settings);
        (optimizer, report)
    }
}

pub const THOROUGH: Settings =
    Settings { rounds: 9, iterations: 12, first_price: 10.0, price_growth: 3.0, tolerance: 8e-3 };

/// Torques and pushes count in hundreds of N and Nm, so that all limits are of similar size.
const FORCE_SCALE: f64 = 0.01;

impl Problem<STATE, MOTORS> for Plan {
    fn steps(&self) -> usize {
        self.moves.len()
    }

    fn next(&self, step: usize, state: &SideState, torques: &SideTorques) -> SideState {
        let mut out = *state;
        if self.moves[step] == Move::Land {
            out[FREE..].copy_from_slice(&self.side.land(state).0);
            return out;
        }
        let contact = self.contact(step);
        let change = |state: &SideState| {
            let accelerations = self.side.accelerate(state, torques, contact).accelerations;
            changes(state, &accelerations)
        };
        (0..PARTS_OF_STEP).fold(*state, |state, _| {
            let middle = plus(&state, &times(&change(&state), 0.5 * PART));
            plus(&state, &times(&change(&middle), PART))
        })
    }

    fn cost(&self, step: usize, state: &SideState, torques: &SideTorques) -> f64 {
        let ((sketch, effort), hold, price) =
            (self.wanted(step), self.hold(step), self.torque_price(step));
        let off: f64 = (0..STATE).map(|k| hold[k] * (state[k] - sketch[k]).powi(2)).sum();
        let effort: f64 = (0..MOTORS).map(|k| price[k] * (torques[k] - effort[k]).powi(2)).sum();
        0.5 * (off + effort)
            + self.lean(step, state).map_or(0.0, |(weight, off, _)| 0.5 * weight * off * off)
    }

    fn limits(&self, step: usize, state: &SideState, torques: &SideTorques) -> Vec<(f64, bool)> {
        let mut limits = Vec::new();
        self.state_limits(step, state, &mut limits);
        let mut out: Vec<(f64, bool)> = limits.iter().map(|l| (l.value, l.exact)).collect();
        if self.moves[step] == Move::Land {
            return out;
        }
        for (torque, most) in torques.iter().zip(&self.side.most_torque) {
            out.push((FORCE_SCALE * (torque - TORQUE_SHARE * most), false));
            out.push((FORCE_SCALE * (-torque - TORQUE_SHARE * most), false));
        }
        let limits = Self::push_limits(self.contact(step));
        if !limits.is_empty() {
            let pushes = self.side.accelerate(state, torques, self.contact(step)).pushes;
            for (slopes, constant) in limits {
                out.push((FORCE_SCALE * (dot(&slopes, &pushes) + constant), false));
            }
        }
        out
    }

    fn expand(
        &self,
        step: usize,
        state: &SideState,
        torques: &SideTorques,
    ) -> Expansion<STATE, MOTORS> {
        let mut cost = Cost::ZERO;
        let ((sketch, effort), hold, price) =
            (self.wanted(step), self.hold(step), self.torque_price(step));
        for k in 0..STATE {
            cost.by_state[k] = hold[k] * (state[k] - sketch[k]);
            cost.state_state[(k, k)] = hold[k];
        }
        for k in 0..MOTORS {
            cost.by_control[k] = price[k] * (torques[k] - effort[k]);
            cost.control_control[(k, k)] = price[k];
        }
        if let Some((weight, off, slopes)) = self.lean(step, state) {
            cost.add_square(weight, off, &slopes, &[0.0; MOTORS]);
        }
        cost.value = self.cost(step, state, torques);
        let mut limits = Vec::new();
        self.state_limits(step, state, &mut limits);
        if self.moves[step] == Move::Land {
            let mut next = *state;
            let mut next_by_state = Matrix::ZERO;
            let next_by_control = Matrix::ZERO;
            let (rates, slopes) = self.side.land(state);
            next[FREE..].copy_from_slice(&rates);
            for row in 0..FREE {
                next_by_state[(row, row)] = 1.0;
                next_by_state.0[FREE + row] = slopes.0[row];
            }
            return Expansion { next, next_by_state, next_by_control, cost, limits };
        }
        let contact = self.contact(step);
        let (outcome, slopes) = self.side.accelerate_with_slopes(state, torques, contact);
        let (mut next, mut next_by_state, mut next_by_control) =
            self.part_of_step(state, torques, contact, &outcome.accelerations, &slopes);
        for _ in 1..PARTS_OF_STEP {
            let (outcome, slopes) = self.side.accelerate_with_slopes(&next, torques, contact);
            let (later, by_state, by_control) =
                self.part_of_step(&next, torques, contact, &outcome.accelerations, &slopes);
            next = later;
            next_by_control = by_control + &by_state * &next_by_control;
            next_by_state = &by_state * &next_by_state;
        }
        for joint in 0..MOTORS {
            for sign in [1.0, -1.0] {
                let mut by_control = [0.0; MOTORS];
                by_control[joint] = sign * FORCE_SCALE;
                let most = TORQUE_SHARE * self.side.most_torque[joint];
                limits.push(Limit {
                    value: FORCE_SCALE * (sign * torques[joint] - most),
                    by_state: [0.0; STATE],
                    by_control,
                    exact: false,
                });
            }
        }
        for (slope, constant) in Self::push_limits(contact) {
            let scaled = slope.map(|value| value * FORCE_SCALE);
            limits.push(Limit {
                value: dot(&scaled, &outcome.pushes) + FORCE_SCALE * constant,
                by_state: slopes.pushes_by_state.transposed_times(&scaled),
                by_control: slopes.pushes_by_torque.transposed_times(&scaled),
                exact: false,
            });
        }
        Expansion { next, next_by_state, next_by_control, cost, limits }
    }

    fn last_cost(&self, state: &SideState) -> Cost<STATE, MOTORS> {
        let mut cost = Cost::ZERO;
        let (off, slopes) = self.pelvis_off(state);
        cost.add_square(200.0, off, &slopes, &[0.0; MOTORS]);
        for k in 1..STATE {
            let mut slope = [0.0; STATE];
            slope[k] = 1.0;
            let weight = if k < FREE { 200.0 } else { 20.0 };
            cost.add_square(weight, state[k] - self.finish[k], &slope, &[0.0; MOTORS]);
        }
        cost
    }
}

/// How a state changes with time.
fn changes(state: &SideState, accelerations: &Shape) -> SideState {
    std::array::from_fn(|k| if k < FREE { state[FREE + k] } else { accelerations[k - FREE] })
}

fn change_slopes(slopes: &Slopes) -> (Matrix<STATE, STATE>, Matrix<STATE, MOTORS>) {
    let (mut by_state, mut by_torque) = (Matrix::ZERO, Matrix::ZERO);
    for row in 0..FREE {
        by_state[(row, FREE + row)] = 1.0;
        by_state.0[FREE + row] = slopes.accelerations_by_state.0[row];
        by_torque.0[FREE + row] = slopes.accelerations_by_torque.0[row];
    }
    (by_state, by_torque)
}
