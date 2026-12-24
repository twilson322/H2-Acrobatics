//! Runs every experiment behind the results and writes them to the results folder.
//!
//!     cargo run --release --bin study

use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use h2::optimizer::{Motion, Report};
use h2::performer::{Performer, Skills};
use h2::rehearsal::{Feel, Prepared, prepare};
use h2::robot::Robot;
use h2::side_view::{MOTORS, STATE, SideView};
use h2::simulator::{STEP, Simulator};
use h2::trial::{Surprise, Trial};
use h2::trick::{Plan, THOROUGH, Trick};

const POSSIBLE: f64 = 0.02; // largest broken limit of a plan that the robot can do
const SAMPLES: usize = 60;

const TRICKS: [(&str, Trick); 5] = [
    ("Jump", Trick { flips: 0.0, rise: 0.30, distance: 0.30, landing_height: 0.0 }),
    ("Box Jump", Trick { flips: 0.0, rise: 0.65, distance: 0.70, landing_height: 0.5 }),
    ("Front Flip", Trick { flips: 1.0, rise: 0.60, distance: 0.40, landing_height: 0.0 }),
    ("Backflip", Trick { flips: -1.0, rise: 0.60, distance: -0.20, landing_height: 0.0 }),
    ("High Backflip", Trick { flips: -1.0, rise: 0.70, distance: -0.20, landing_height: 0.0 }),
];

const SKILL_SETS: [(&str, Skills); 5] = [
    ("Only Joint Angles", Skills::NONE),
    ("All but Feedback", Skills { feedback: false, ..Skills::ALL }),
    ("All but Steering", Skills { steering: false, ..Skills::ALL }),
    ("All but Reaching", Skills { reaching: false, ..Skills::ALL }),
    ("Everything", Skills::ALL),
];

struct Solved {
    plan: Plan,
    motion: Motion<STATE, MOTORS>,
    report: Report,
}

struct Lab {
    robot: Robot,
    side: SideView,
}

impl Lab {
    fn solve(&self, trick: Trick) -> Solved {
        let plan = Plan::new(&self.side, trick);
        let (optimizer, report) = plan.solve(&THOROUGH);
        Solved { plan, motion: optimizer.motion, report }
    }

    fn lands(&self, solved: &Solved, skills: Skills, surprise: &Surprise) -> bool {
        Trial::new(&self.robot, &self.robot, &solved.plan, &solved.motion, skills, surprise).lands()
    }

    /// The robot weighs itself, feels the floor and rehearses, and only then does the trick.
    fn lands_prepared(&self, trick: Trick, surprise: &Surprise, errors: [f64; 3]) -> bool {
        let feel = Feel::of(&self.robot, surprise, errors);
        let Prepared { known, plan, motion, .. } = prepare(&self.robot, &feel, trick, Skills::ALL);
        Trial::new(&self.robot, &known, &plan, &motion, Skills::ALL, surprise).lands()
    }

    fn share_landed(&self, solved: &Solved, skills: Skills, surprises: &[Surprise]) -> f64 {
        let landed = in_parallel(surprises, |surprise| self.lands(solved, skills, surprise));
        landed.iter().filter(|landed| **landed).count() as f64 / surprises.len() as f64
    }
}

/// Does the same work for every item, on all processors.
fn in_parallel<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut results: Vec<(usize, R)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else { return done };
                        done.push((index, work(item)));
                    }
                })
            })
            .collect();
        workers.into_iter().flat_map(|worker| worker.join().expect("no worker panics")).collect()
    });
    results.sort_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, result)| result).collect()
}

/// Uniform random numbers, the same ones in every run.
struct Dice(u64);

impl Dice {
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        low + (high - low) * (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Every trouble at once. Half of the floors are soft, up to that of a gym mat.
fn random_surprises(with_box: bool) -> Vec<Surprise> {
    let mut dice = Dice(0x5EED_1234_ABCD);
    (0..SAMPLES)
        .map(|sample| Surprise {
            load: dice.between(-2.0, 6.0),
            load_place: [dice.between(-0.2, -0.05), dice.between(0.05, 0.35)],
            friction: dice.between(0.5, 1.0),
            box_error: if with_box { dice.between(-0.03, 0.03) } else { 0.0 },
            shove: [dice.between(-8.0, 8.0), dice.between(-8.0, 8.0)],
            softness: if sample % 2 == 0 { 0.0 } else { dice.between(0.005, 0.02) },
        })
        .collect()
}

/// Errors of what the robot feels: its load in kg and in m, and the give of the floor as a share.
fn random_errors() -> Vec<[f64; 3]> {
    let mut dice = Dice(0xFEE1_5678);
    (0..SAMPLES)
        .map(|_| [dice.between(-0.4, 0.4), dice.between(-0.004, 0.004), dice.between(-0.15, 0.15)])
        .collect()
}

/// Tricks of every size: which ones the planner finds possible, and which ones the robot lands.
fn map_tricks(lab: &Lab) -> String {
    const ROWS: usize = 9;
    let line = |from: f64, to: f64, count: usize| -> Vec<f64> {
        (0..count).map(|k| from + (to - from) * k as f64 / (count - 1) as f64).collect()
    };
    let maps = [
        ("Backflip", -1.0, line(0.4, 0.8, ROWS), line(-0.6, 0.1, 8)),
        ("Front Flip", 1.0, line(0.4, 0.8, ROWS), line(0.0, 0.8, 9)),
        ("Jump", 0.0, line(0.1, 0.8, 8), line(-0.4, 1.2, 9)),
    ];
    let mut out = Vec::new();
    for (name, flips, rises, distances) in maps {
        let cells: Vec<Trick> = rises
            .iter()
            .flat_map(|&rise| {
                distances.iter().map(move |&distance| Trick {
                    flips,
                    rise,
                    distance,
                    landing_height: 0.0,
                })
            })
            .collect();
        let results = in_parallel(&cells, |trick| {
            let solved = lab.solve(*trick);
            let possible = solved.report.worst_limit < POSSIBLE;
            let landed = possible
                && (lab.lands(&solved, Skills::ALL, &Surprise::NONE)
                    || lab.lands_prepared(*trick, &Surprise::NONE, [0.0; 3]));
            (possible, landed)
        });
        let as_row = |pick: fn(&(bool, bool)) -> bool| {
            numbers(results.iter().map(|result| f64::from(u8::from(pick(result)))))
        };
        out.push(format!(
            "{{\"name\":\"{name}\",\"rises\":{},\"distances\":{},\"possible\":{},\"landed\":{}}}",
            numbers(rises),
            numbers(distances),
            as_row(|result| result.0),
            as_row(|result| result.1),
        ));
        println!("map of {name} done");
    }
    format!("[{}]", out.join(","))
}

/// Higher and higher boxes, each with the smallest rise that the robot can land.
fn climb_boxes(lab: &Lab) -> String {
    let heights: Vec<f64> = (1..=10).map(|k| 0.1 * f64::from(k)).collect();
    let rows = in_parallel(&heights, |&height| {
        let landing = [0.10, 0.15, 0.20, 0.25].into_iter().find(|extra| {
            let trick =
                Trick { flips: 0.0, rise: height + extra, distance: 0.8, landing_height: height };
            let solved = lab.solve(trick);
            solved.report.worst_limit < POSSIBLE && lab.lands(&solved, Skills::ALL, &Surprise::NONE)
        });
        landing.map_or(-1.0, |extra| height + extra)
    });
    println!("boxes done");
    format!("{{\"heights\":{},\"rises\":{}}}", numbers(heights), numbers(rows))
}

fn compare_skills(lab: &Lab, solved: &[Solved]) -> String {
    let mut rows = Vec::new();
    for (name, skills) in SKILL_SETS {
        let shares = TRICKS.iter().zip(solved).map(|((_, trick), solved)| {
            lab.share_landed(solved, skills, &random_surprises(trick.landing_height > 0.0))
        });
        let shares: Vec<f64> = shares.collect();
        println!("{name}: {shares:?}");
        rows.push(format!("{{\"name\":\"{name}\",\"landed\":{}}}", numbers(shares)));
    }
    let errors = random_errors();
    let prepared: Vec<f64> = TRICKS
        .iter()
        .map(|(name, trick)| {
            let surprises = random_surprises(trick.landing_height > 0.0);
            let tries: Vec<_> = surprises.iter().zip(&errors).collect();
            let landed = in_parallel(&tries, |(surprise, errors)| {
                lab.lands_prepared(*trick, surprise, **errors)
            });
            let share = landed.iter().filter(|landed| **landed).count() as f64 / SAMPLES as f64;
            println!("prepared {name}: {share:.2}");
            share
        })
        .collect();
    rows.push(format!("{{\"name\":\"Prepared\",\"landed\":{}}}", numbers(prepared)));
    let names: Vec<String> = TRICKS.iter().map(|(name, _)| format!("\"{name}\"")).collect();
    format!(
        "{{\"samples\":{SAMPLES},\"tricks\":[{}],\"skills\":[{}]}}",
        names.join(","),
        rows.join(",")
    )
}

/// One surprise at a time, from none to too much, for a robot that prepares for what it can feel.
fn sweep_surprises(lab: &Lab) -> String {
    let steps = |from: f64, to: f64| -> Vec<f64> {
        (0..=10).map(|k| from + (to - from) * f64::from(k) / 10.0).collect()
    };
    type Change = fn(f64) -> Surprise;
    let sweeps: [(&str, Vec<f64>, Change); 6] = [
        ("load", steps(0.0, 20.0), |load| Surprise { load, ..Surprise::NONE }),
        ("softness", steps(0.0, 0.04), |softness| Surprise { softness, ..Surprise::NONE }),
        ("friction", steps(0.8, 0.2), |friction| Surprise { friction, ..Surprise::NONE }),
        ("push", steps(0.0, 40.0), |push| Surprise { shove: [push, 0.0], ..Surprise::NONE }),
        ("side", steps(0.0, 40.0), |push| Surprise { shove: [0.0, push], ..Surprise::NONE }),
        ("boxError", steps(-0.10, 0.10), |box_error| Surprise { box_error, ..Surprise::NONE }),
    ];
    let mut out = Vec::new();
    for (name, values, change) in sweeps {
        let rows: Vec<String> = TRICKS
            .iter()
            .filter(|(_, trick)| name != "boxError" || trick.landing_height > 0.0)
            .map(|(_, trick)| {
                let landed = in_parallel(&values, |value| {
                    f64::from(u8::from(lab.lands_prepared(*trick, &change(*value), [0.0; 3])))
                });
                numbers(landed)
            })
            .collect();
        out.push(format!(
            "\"{name}\":{{\"values\":{},\"landed\":[{}]}}",
            numbers(values),
            rows.join(",")
        ));
        println!("sweep of {name} done");
    }
    format!("{{{}}}", out.join(","))
}

/// Twist of the backflip over time, with and without steering, and the planned and actual height.
fn trace_backflip(lab: &Lab, solved: &Solved) -> String {
    const EVERY: usize = 20; // steps
    const SECONDS: f64 = 2.4;
    let trace = |skills: Skills| {
        let mut trial = Trial::new(
            &lab.robot,
            &lab.robot,
            &solved.plan,
            &solved.motion,
            skills,
            &Surprise::NONE,
        );
        let mut rows = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        while trial.simulator.time < SECONDS {
            let simulator = &trial.simulator;
            let load: f64 = simulator.feet_load().iter().sum();
            let values =
                [simulator.time, trial.twist().to_degrees(), simulator.state.position[2], load];
            for (row, value) in rows.iter_mut().zip(values) {
                row.push(value);
            }
            (0..EVERY).for_each(|_| trial.step());
        }
        rows
    };
    let [seconds, steered, height, load] = trace(Skills::ALL);
    let [_, free, ..] = trace(Skills { steering: false, ..Skills::ALL });
    let at = |step: usize| step as f64 * h2::trick::STEP;
    format!(
        "{{\"seconds\":{},\"steered\":{},\"free\":{},\"height\":{},\"load\":{},\"takeoff\":{},\"touchdown\":{}}}",
        numbers(seconds),
        numbers(steered),
        numbers(free),
        numbers(height),
        numbers(load),
        at(solved.plan.takeoff()),
        at(solved.plan.touchdown()),
    )
}

fn time_everything(lab: &Lab) -> String {
    let began = Instant::now();
    let solved: Vec<Solved> = TRICKS.iter().map(|(_, trick)| lab.solve(*trick)).collect();
    let planning = began.elapsed().as_secs_f64() / solved.len() as f64;
    let began = Instant::now();
    for (_, trick) in &TRICKS {
        prepare(&lab.robot, &Feel::NOTHING, *trick, Skills::ALL);
    }
    let preparing = began.elapsed().as_secs_f64() / TRICKS.len() as f64;
    let Solved { plan, motion, .. } = &solved[3];
    let mut performer = Performer::new(&lab.robot, plan, motion.clone(), Skills::ALL);
    let state = performer.ready();
    const CALLS: usize = 1000;
    let began = Instant::now();
    for _ in 0..CALLS {
        std::hint::black_box(performer.torques(&lab.robot, &state, [400.0; 2], STEP));
    }
    let control = began.elapsed().as_secs_f64() / CALLS as f64;
    println!("a plan takes {planning:.2} s and a control step {:.0} us", control * 1e6);
    format!(
        "{{\"planSeconds\":{planning:.3},\"prepareSeconds\":{preparing:.2},\"controlMicroseconds\":{:.1}}}",
        control * 1e6
    )
}

fn describe_robot(lab: &Lab) -> String {
    let height = {
        let ready = lab.solve(TRICKS[0].1);
        let trial = Trial::new(
            &lab.robot,
            &lab.robot,
            &ready.plan,
            &ready.motion,
            Skills::ALL,
            &Surprise::NONE,
        );
        let Simulator { robot, state, .. } = &trial.simulator;
        robot.pose(state).in_world(robot.link("head_yaw_link"), &[0.0, 0.0, 0.115])[2]
    };
    format!("{{\"mass\":{:.1},\"joints\":31,\"height\":{height:.2}}}", lab.robot.mass())
}

fn numbers(values: impl IntoIterator<Item = f64>) -> String {
    let mut out = String::from("[");
    for value in values {
        let comma = if out.len() > 1 { "," } else { "" };
        write!(out, "{comma}{}", (value * 1e4).round() / 1e4).expect("a string always has room");
    }
    out + "]"
}

fn main() -> std::io::Result<()> {
    let robot = Robot::read(include_str!("../../model/h2.urdf")).expect("the model reads");
    let lab = Lab { side: SideView::of(&robot), robot };
    std::fs::create_dir_all("results")?;
    let save =
        |name: &str, text: String| std::fs::write(format!("results/{name}.json"), text + "\n");
    let solved = in_parallel(&TRICKS, |(_, trick)| lab.solve(*trick));
    save("robot", describe_robot(&lab))?;
    save("timing", time_everything(&lab))?;
    save("backflip", trace_backflip(&lab, &solved[3]))?;
    save("skills", compare_skills(&lab, &solved))?;
    save("surprises", sweep_surprises(&lab))?;
    save("boxes", climb_boxes(&lab))?;
    save("tricks", map_tricks(&lab))
}
