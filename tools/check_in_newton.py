"""Lets the same controller do its tricks in Newton, the simulator from NVIDIA, Google DeepMind and
Disney Research.

    cargo build --release && python3 tools/check_in_newton.py

Newton holds several physics engines behind one model. Each has its own way to solve joints and
contacts, so a trick that lands in all of them does not depend on the details of any.
"""

import json
import re
import sys

import newton
import numpy as np
import warp as wp
from check_in_mujoco import (
    ALL_SKILLS,
    DRAG,
    FALLEN_BELOW,
    FULL_UNTIL,
    HOME,
    JOINTS,
    MOTOR_LAG,
    ROTOR,
    SECONDS,
    SOLE,
    TRICKS,
    load_library,
)

STEP = 0.001
FRICTION = 0.8
TOUCHING = 400.0  # N, what a foot reports while it is on the floor


def kamino(model):
    """Loose enough for a processor without a graphics card, and still far below a millimeter."""
    config = newton.solvers.SolverKamino.Config()
    config.padmm.primal_tolerance = config.padmm.dual_tolerance = 1e-4
    config.padmm.max_iterations = 40
    return newton.solvers.SolverKamino(model, config)


SOLVERS = {
    "Kamino": kamino,
    "MuJoCo Warp": lambda model: newton.solvers.SolverMuJoCo(model, use_mujoco_contacts=False),
}


def robot_text():
    text = (HOME / "model/h2.urdf").read_text()
    for part in ("visual", "collision"):
        text = re.sub(rf"<{part}>.*?</{part}>", "", text, flags=re.S)
    return re.sub(r"<mujoco>.*?</mujoco>", "", text, flags=re.S)


def build_model(box):
    """The robot on four small balls under each foot, in front of a box if the trick needs one."""
    builder = newton.ModelBuilder()
    surface = newton.ModelBuilder.ShapeConfig(density=0, ke=2e5, kd=2e3, kf=2e3, mu=FRICTION)
    builder.add_urdf(
        robot_text(), floating=True, enable_self_collisions=False, collapse_fixed_joints=True
    )
    for index, label in enumerate(builder.body_label):
        side = re.search(r"(left|right)_ankle_pitch_link$", label)
        if not side:
            continue
        sign = 1 if side[1] == "left" else -1
        for x in (SOLE["heel"], SOLE["toe"]):
            for y in (SOLE["inner"], SOLE["outer"]):
                place = wp.transform((x, sign * y, SOLE["depth"] + 0.005), wp.quat_identity())
                builder.add_shape_sphere(index, xform=place, radius=0.005, cfg=surface)
    builder.add_ground_plane(cfg=surface)
    if box:
        front, height = box
        place = wp.transform((front + 0.6, 0, height / 2), wp.quat_identity())
        builder.add_shape_box(-1, xform=place, hx=0.6, hy=1.0, hz=height / 2, cfg=surface)
    builder.joint_armature[6:] = [ROTOR] * (len(builder.joint_armature) - 6)
    effort = int(newton.JointTargetMode.EFFORT)
    builder.joint_target_mode[6:] = [effort] * (builder.joint_dof_count - 6)
    return builder.finalize()


class Robot:
    """The robot in one of Newton's engines, addressed in the joint order of the Rust code."""

    def __init__(self, library, shared, box, make_solver):
        self.library, self.shared = library, shared
        self.model = build_model(box)
        self.solver = make_solver(self.model)
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        self.now, self.next = self.model.state(), self.model.state()
        self.commands = self.model.control()

        names = [self.joint_name(k) for k in range(JOINTS)]
        labels = [label.split("/")[-1] for label in self.model.joint_label]
        places = [labels.index(name) for name in names]
        self.coordinates = self.model.joint_q_start.numpy()[places]
        self.rows = self.model.joint_qd_start.numpy()[places]
        self.most_torque = np.array([urdf_limit(name, "effort") for name in names])
        self.most_speed = np.array([urdf_limit(name, "velocity") for name in names])
        self.torque = np.zeros(JOINTS)
        self.pelvis_center = self.model.body_com.numpy()[0]
        shapes = range(self.model.shape_count)
        on_body, places = self.model.shape_body.numpy(), self.model.shape_transform.numpy()
        self.soles = [
            [(on_body[k], places[k][:3]) for k in shapes if self.is_part_of(on_body[k], side)]
            for side in ("left", "right")
        ]
        self.box = box

    def joint_name(self, joint):
        count = self.library.joint_name(joint)
        return "".join(map(chr, self.shared[:count].astype(int)))

    def is_part_of(self, body, side):
        return body >= 0 and self.model.body_label[body].endswith(f"{side}_ankle_pitch_link")

    def start(self, position, rotation, joints):
        places = self.now.joint_q.numpy()
        places[:3] = position
        places[3:7] = quaternion(rotation)
        places[self.coordinates] = joints
        self.now.joint_q.assign(places)
        self.now.joint_qd.zero_()
        newton.eval_fk(self.model, self.now.joint_q, self.now.joint_qd, self.now)

    def share_state(self):
        pelvis, moving = self.now.body_q.numpy()[0], self.now.body_qd.numpy()[0]
        rotation = matrix(pelvis[3:7])
        turning = moving[3:]
        # Newton gives the speed of the pelvis's center of mass, the controller uses its joint.
        speed = moving[:3] - np.cross(turning, rotation @ self.pelvis_center)
        self.rates = self.now.joint_qd.numpy()[self.rows]
        joints = self.now.joint_q.numpy()[self.coordinates]
        values = np.concatenate([pelvis[:3], rotation.ravel(), joints, speed, turning, self.rates])
        self.shared[: len(values)] = values

    def feet_load(self):
        """The controller only asks whether a foot has landed."""
        bodies = self.now.body_q.numpy()

        def touches(body, place):
            x, _, z = bodies[body][:3] + matrix(bodies[body][3:7]) @ place
            floor = self.box[1] if self.box and x > self.box[0] else 0.0
            return z - floor < 0.006

        return [TOUCHING * any(touches(*corner) for corner in sole) for sole in self.soles]

    def drive(self, wanted):
        """The same motor limits and drag as in the Rust simulator."""
        left = np.clip((1 - np.abs(self.rates) / self.most_speed) / (1 - FULL_UNTIL), 0, 1)
        wanted = np.clip(wanted, -self.most_torque, self.most_torque)
        wanted = wanted * np.where(self.rates * wanted > 0, left, 1.0)
        self.torque += (1 - np.exp(-STEP / MOTOR_LAG)) * (wanted - self.torque)
        forces = np.zeros(self.model.joint_dof_count, dtype=np.float32)
        forces[self.rows] = self.torque - DRAG * self.rates
        self.commands.joint_f.assign(forces)

    def step(self):
        self.now.clear_forces()
        self.pipeline.collide(self.now, self.contacts)
        self.solver.step(self.now, self.next, self.commands, self.contacts, STEP)
        self.now, self.next = self.next, self.now

    def stands(self, height):
        pelvis = self.now.body_q.numpy()[0]
        return bool(pelvis[2] - height > FALLEN_BELOW and matrix(pelvis[3:7])[2, 2] > 0.7)


def urdf_limit(name, kind):
    text = (HOME / "model/h2.urdf").read_text()
    joint = re.search(rf'<joint name="{name}".*?</joint>', text, flags=re.S).group()
    return float(re.search(rf'{kind}="([^"]+)"', joint).group(1))


def matrix(quaternion):
    return np.array(wp.quat_to_matrix(wp.quat(*map(float, quaternion)))).reshape(3, 3)


def quaternion(rotation):
    return np.array(wp.quat_from_matrix(wp.mat33(*map(float, rotation.ravel()))))


def perform(library, shared, trick, make_solver):
    *_, height = trick
    library.prepare_trick(*map(float, trick), 0.0, 0.0)
    robot = Robot(library, shared, (shared[3], height) if height else None, make_solver)
    library.take_control(ALL_SKILLS)
    robot.start(
        shared[:3].copy(), shared[3:12].reshape(3, 3).copy(), shared[12 : 12 + JOINTS].copy()
    )
    for _ in range(int(SECONDS / STEP)):
        robot.share_state()
        library.control(*robot.feet_load(), STEP)
        robot.drive(shared[:JOINTS].copy())
        robot.step()
    return robot.stands(height)


def main(*chosen):
    library, shared = load_library()
    tricks = {}
    for name, trick in TRICKS.items():
        if chosen and name not in chosen:
            continue
        tricks[name] = {
            solver: perform(library, shared, trick, make) for solver, make in SOLVERS.items()
        }
        print(f"{name:18}", tricks[name], flush=True)
    (HOME / "results/newton.json").write_text(json.dumps(tricks, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
