use h2::matrix::Matrix;
use h2::optimizer::{Cost, Expansion, Limit, Optimizer, Problem, Settings};

/// Pushes a cart from 0 to 1 m and stops it there, with a limit on the push.
struct Cart {
    most_push: f64,
}

const STEPS: usize = 100;
const STEP: f64 = 0.02;
const EFFORT: f64 = 1e-3;

impl Problem<2, 1> for Cart {
    fn steps(&self) -> usize {
        STEPS
    }

    fn next(&self, _: usize, state: &[f64; 2], push: &[f64; 1]) -> [f64; 2] {
        [state[0] + STEP * state[1] + 0.5 * STEP * STEP * push[0], state[1] + STEP * push[0]]
    }

    fn expand(&self, step: usize, state: &[f64; 2], push: &[f64; 1]) -> Expansion<2, 1> {
        let mut cost = Cost::ZERO;
        cost.add_square(EFFORT, push[0], &[0.0; 2], &[1.0]);
        let limit = |sign: f64| Limit {
            value: sign * push[0] - self.most_push,
            by_state: [0.0; 2],
            by_control: [sign],
            exact: false,
        };
        Expansion {
            next: self.next(step, state, push),
            next_by_state: Matrix([[1.0, STEP], [0.0, 1.0]]),
            next_by_control: Matrix([[0.5 * STEP * STEP], [STEP]]),
            cost,
            limits: vec![limit(1.0), limit(-1.0)],
        }
    }

    fn cost(&self, _: usize, _: &[f64; 2], push: &[f64; 1]) -> f64 {
        0.5 * EFFORT * push[0] * push[0]
    }

    fn limits(&self, _: usize, _: &[f64; 2], push: &[f64; 1]) -> Vec<(f64, bool)> {
        vec![(push[0] - self.most_push, false), (-push[0] - self.most_push, false)]
    }

    fn last_cost(&self, state: &[f64; 2]) -> Cost<2, 1> {
        let mut cost = Cost::ZERO;
        cost.add_square(1e4, state[0] - 1.0, &[1.0, 0.0], &[0.0]);
        cost.add_square(1e4, state[1], &[0.0, 1.0], &[0.0]);
        cost
    }
}

const SETTINGS: Settings =
    Settings { rounds: 12, iterations: 10, first_price: 0.1, price_growth: 4.0, tolerance: 1e-5 };

fn solve(most_push: f64) -> Optimizer<2, 1> {
    let cart = Cart { most_push };
    let sketch = (0..=STEPS).map(|step| [step as f64 / STEPS as f64, 0.0]).collect();
    let mut optimizer = Optimizer::new(sketch, vec![[0.0]; STEPS]);
    let report = optimizer.solve(&cart, &SETTINGS);
    assert!(report.worst_break < 1e-9 && report.worst_limit < 1e-3, "{report:?}");
    optimizer
}

#[test]
fn without_a_limit_it_finds_the_known_best_push() {
    // The least effort for this move falls in a straight line from 6 to -6 times d/T^2.
    let time = STEPS as f64 * STEP;
    let controls = solve(100.0).motion.controls;
    for (step, push) in controls.iter().enumerate() {
        let share = (step as f64 + 0.5) / STEPS as f64;
        let best = 6.0 * (1.0 - 2.0 * share) / (time * time);
        assert!((push[0] - best).abs() < 0.01, "{step}: {} {best}", push[0]);
    }
}

#[test]
fn a_tight_limit_is_kept_and_the_cart_still_arrives() {
    let motion = solve(1.1).motion;
    let end = motion.states[STEPS];
    assert!((end[0] - 1.0).abs() < 1e-3 && end[1].abs() < 1e-3, "{end:?}");
    assert!(motion.controls.iter().all(|push| push[0].abs() < 1.1 + 1e-3));
}
