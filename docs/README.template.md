# H2 Acrobatics

A Rust program that plans jumps, box jumps and flips for the Unitree H2, a full-size humanoid robot, and a controller that lands them in simulation. It has no dependencies.

The project is built in four parts:

1. **The planner**: iterative LQR with multiple shooting and an augmented Lagrangian, on a side view of the robot with 9 degrees of freedom. It respects torque, speed, joint and friction limits, and plans a trick in about {planSeconds} s.
2. **The rehearsal**: before a jump the robot weighs itself, feels how much the floor gives, and tries its plan five times in its own simulator with small troubles. If it falls, it plans a slightly higher or lower jump. This takes about {prepareSeconds} s.
3. **The controller**: 1 kHz tracking with the planner's own gains, foot placement for flips that turn too slowly, and steering against twist.
4. **The physics**: all 31 joints with motor lag, speed limits, friction and contact, checked against MuJoCo and Newton.

Project page, with everything running live: {siteUrl}

## Results

- Of {triedTricks} tricks of different height and distance, the planner calls {possibleTricks} possible, and {landedPossible} of those land.
- The highest box it can jump onto is {highestBox} cm.
- With random surprises all at once (a load of -2 to 6 kg anywhere on the back, friction of 0.5 to 1, a floor that gives like a gym mat in half of the tries, a push of up to 8 Ns each way and a box that is up to 3 cm off), {landedAll} of the tries land: {skillsLine}.
- Without weighing and rehearsing, the same controller lands {landedUnprepared}. A robot that only holds the planned joint angles lands {landedPlain}.
- In MuJoCo all {mujocoTricks} tricks land on a firm floor, and {softLanded} of {softAll} land on softer ones. The mass matrix and forces of both agree to {equationDigits} digits.
- In two engines of Newton, Kamino and MuJoCo Warp, {newtonLanded} of {newtonAll} tries land.

## Limits

- It has not run on the robot itself. The controller knows the state exactly, and links and gears do not bend.
- The model gives no motor lag, rotor inertia or drag. Those values are assumptions in `src/simulator.rs`.
- The robot cannot feel a slippery floor or a push before it jumps, so it can only rehearse with a few guesses.
- The plans are symmetric, so there are no twists or one-legged moves.

## Running It

It needs Rust with edition 2024. It was tested with Rust 1.97.

```
cargo test --release
cargo run --release --bin study          # every study, about 1.5 hours on two cores
```

The checks against MuJoCo and Newton also need Python. Newton runs without a graphics card, but slowly:

```
pip install -r requirements.txt
cargo build --release
python3 tools/check_in_mujoco.py
python3 tools/check_in_newton.py
```

`sh tools/build_web.sh <site page folder>` builds the WebAssembly engine, and `python3 tools/export_web_data.py <site page folder> <site projects.json>` writes the page's data and this README from `results/`.

## Layout

- `src/trick.rs`: what a trick has to do, as a problem for the optimizer
- `src/optimizer.rs`: the optimizer, for any problem
- `src/side_view.rs`, `src/dual.rs`: the side view of the robot and its slopes
- `src/performer.rs`, `src/balance.rs`: the controller
- `src/rehearsal.rs`: what the robot feels before a jump, and its rehearsals
- `src/simulator.rs`, `src/robot.rs`: physics of the full robot
- `src/trial.rs`: one try, with or without surprises
- `src/bridge.rs`: functions for the web page, MuJoCo and Newton
- `src/bin/study.rs`: the studies
- `tests`: {testCount} automated tests
- `tools`: the checks against MuJoCo and Newton, the WebAssembly build and the page's data export

## The Robot

`model/h2.urdf` is from [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros), under the BSD 3-Clause license in `model/LICENSE-unitree`.

## References

- Li and Todorov (2004), Iterative linear quadratic regulator design for nonlinear biological movement systems
- Howell, Jackson and Manchester (2019), ALTRO: A fast solver for constrained trajectory optimization
- Mastalli and others (2020), Crocoddyl: An efficient and versatile framework for multi-contact optimal control
- Featherstone (2008), Rigid Body Dynamics Algorithms, Springer
