"""Checks the robot's equations against MuJoCo, then lets the same controller do tricks there.

    cargo build --release && python3 tools/check_in_mujoco.py

MuJoCo shares no code with this project. It has its own model reader, contacts and time stepping,
so a trick that lands in both does not depend on the details of either.
"""

import ctypes
import json
import re
from pathlib import Path

import mujoco
import numpy as np

HOME = Path(__file__).resolve().parents[1]
TRICKS = {
    "Jump": (0, 0.30, 0.30, 0.0),
    "Box jump, 30 cm": (0, 0.50, 0.60, 0.30),
    "Box jump, 50 cm": (0, 0.65, 0.70, 0.50),
    "Front flip": (1, 0.60, 0.40, 0.0),
    "Long front flip": (1, 0.70, 0.60, 0.0),
    "Backflip": (-1, 0.60, -0.20, 0.0),
    "High backflip": (-1, 0.70, -0.20, 0.0),
}
JOINTS = 31
STEP = 0.001
ALL_SKILLS = 7
SECONDS = 4.5
ROTOR, DRAG, MOTOR_LAG, FULL_UNTIL = 0.01, 0.05, 0.003, 0.7
SOLE = {"heel": -0.078, "toe": 0.158, "inner": -0.003, "outer": 0.078, "depth": -0.054}
FALLEN_BELOW = 0.45  # m from the pelvis to the floor
# How long MuJoCo's floor takes to push back. Its default is 0.02 s, which feels like a gym mat.
FLOORS = {"firm": 0.005, "medium": 0.01, "soft": 0.02}


def load_library():
    library = ctypes.CDLL(str(HOME / "target/release/libh2.so"))
    library.shared_numbers.restype = ctypes.POINTER(ctypes.c_double)
    library.plan_trick.argtypes = [ctypes.c_double] * 4
    library.prepare_trick.argtypes = [ctypes.c_double] * 6
    for call in (library.plan_trick, library.prepare_trick):
        call.restype = ctypes.c_double
    library.control.argtypes = [ctypes.c_double] * 3
    library.take_control.argtypes = [ctypes.c_uint32]
    library.numbers_per_frame.restype = ctypes.c_size_t
    library.joint_name.restype = ctypes.c_size_t
    library.joint_name.argtypes = [ctypes.c_size_t]
    library.perform_trick.argtypes = [ctypes.c_double] * 5 + [ctypes.c_uint32]
    library.perform_trick.restype = ctypes.c_size_t
    shared = np.ctypeslib.as_array(library.shared_numbers(), (4000,))
    return library, shared


def build_model(box, floor_seconds):
    """The robot without its meshes, on a floor, with the soles as four small balls per foot."""
    text = (HOME / "model/h2.urdf").read_text()
    text = re.sub(r"<(visual|collision)>.*?</\1>", "", text, flags=re.S)
    text = re.sub(r"<mujoco>.*?</mujoco>", "", text, flags=re.S)
    text = re.sub(
        r"(<robot[^>]*>)",
        r'\1<mujoco><compiler fusestatic="false" discardvisual="true"/></mujoco>',
        text,
        count=1,
    )
    spec = mujoco.MjSpec.from_string(text)
    spec.option.timestep = STEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Keeps the grip firm on a soft floor. Otherwise the feet creep sideways, which mats do not do.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    pelvis = spec.worldbody.first_body()
    if not pelvis.joints:
        pelvis.add_freejoint()
    floor = {"friction": [0.8, 0.005, 0.0001]}
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[9, 9, 0.1], **floor)
    if box:
        front, height = box
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.6, 1.0, height / 2],
            pos=[front + 0.6, 0, height / 2],
            **floor,
        )
    for side, sign in (("left", 1), ("right", -1)):
        foot = spec.body(f"{side}_ankle_pitch_link")
        for x in (SOLE["heel"], SOLE["toe"]):
            for y in (SOLE["inner"], SOLE["outer"]):
                foot.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.005, 0, 0],
                    pos=[x, sign * y, SOLE["depth"] + 0.005],
                    mass=0,
                    **floor,
                )
    model = spec.compile()
    model.dof_armature[6:] = ROTOR
    model.dof_damping[6:] = DRAG
    model.geom_solref[:] = [floor_seconds, 1]
    return model


class Twin:
    """The MuJoCo robot, addressed in the joint order of the Rust code."""

    def __init__(self, library, shared, box=None, floor_seconds=0.005):
        self.library, self.shared = library, shared
        self.model = build_model(box, floor_seconds)
        self.data = mujoco.MjData(self.model)
        names = ["".join(map(chr, self.read(library.joint_name(k)))) for k in range(JOINTS)]
        ids = [self.model.joint(name).id for name in names]
        self.places, self.rows = self.model.jnt_qposadr[ids], self.model.jnt_dofadr[ids]
        self.most_torque = np.array([self.urdf_limit(name, "effort") for name in names])
        self.most_speed = np.array([self.urdf_limit(name, "velocity") for name in names])
        self.torque = np.zeros(JOINTS)
        self.feet = [
            [g for g in range(self.model.ngeom) if self.geom_body(g) == f"{side}_ankle_pitch_link"]
            for side in ("left", "right")
        ]

    def read(self, count):
        return self.shared[:count].astype(int)

    @staticmethod
    def urdf_limit(name, kind):
        text = (HOME / "model/h2.urdf").read_text()
        joint = re.search(rf'<joint name="{name}".*?</joint>', text, flags=re.S).group()
        return float(re.search(rf'{kind}="([^"]+)"', joint).group(1))

    def geom_body(self, geom):
        return self.model.body(self.model.geom_bodyid[geom]).name

    def set_state(self, position, rotation, joints, velocity, joint_rates):
        """Velocity is that of the pelvis and its turning, both in the world."""
        data = self.data
        data.qpos[:3] = position
        mujoco.mju_mat2Quat(data.qpos[3:7], rotation.ravel())
        data.qpos[self.places] = joints
        data.qvel[:3] = velocity[:3]
        data.qvel[3:6] = rotation.T @ velocity[3:]
        data.qvel[self.rows] = joint_rates
        mujoco.mj_forward(self.model, data)

    def share_state(self):
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.data.qpos[3:7])
        turning = rotation.reshape(3, 3) @ self.data.qvel[3:6]
        state = [
            self.data.qpos[:3],
            rotation,
            self.data.qpos[self.places],
            self.data.qvel[:3],
            turning,
            self.data.qvel[self.rows],
        ]
        values = np.concatenate(state)
        self.shared[: len(values)] = values

    def feet_load(self):
        load, force = [0.0, 0.0], np.empty(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            for side, geoms in enumerate(self.feet):
                if contact.geom1 in geoms or contact.geom2 in geoms:
                    mujoco.mj_contactForce(self.model, self.data, index, force)
                    load[side] += force[0]
        return load

    def drive(self, wanted):
        """The same motor limits as in the Rust simulator."""
        rate = self.data.qvel[self.rows]
        left = np.clip((1 - np.abs(rate) / self.most_speed) / (1 - FULL_UNTIL), 0, 1)
        wanted = np.clip(wanted, -self.most_torque, self.most_torque)
        wanted = wanted * np.where(rate * wanted > 0, left, 1.0)
        self.torque += (1 - np.exp(-STEP / MOTOR_LAG)) * (wanted - self.torque)
        self.data.qfrc_applied[self.rows] = self.torque


def compare_equations(library, shared, samples=50):
    """Largest differences in the mass matrix and in the forces, as shares of the largest entry."""
    twin = Twin(library, shared)
    generator = np.random.default_rng(1)
    twin.model.dof_armature[:] = 0
    twin.model.dof_damping[:] = 0
    worst = np.zeros(2)
    for _ in range(samples):
        rotation, _ = np.linalg.qr(generator.normal(size=(3, 3)))
        rotation *= np.sign(np.linalg.det(rotation))
        joints = generator.uniform(-0.5, 0.5, JOINTS)
        velocity = generator.uniform(-2, 2, 6 + JOINTS)
        twin.set_state([0, 0, 3], rotation, joints, velocity[:6], velocity[6:])
        twin.share_state()
        library.dynamics()
        size = 6 + JOINTS
        ours = shared[: size * size].reshape(size, size).copy()
        ours_forces = shared[size * size : size * size + size].copy()

        turn = np.eye(size)  # from our rates to MuJoCo's, whose pelvis turns in its own frame
        order = np.concatenate([np.arange(6), twin.rows])
        turn[3:6, 3:6] = rotation.T
        full = np.zeros((size, size))
        mujoco.mj_fullM(twin.model, twin.data, full)
        theirs = turn.T @ full[np.ix_(order, order)] @ turn
        theirs_forces = turn.T @ twin.data.qfrc_bias[order]
        worst[0] = max(worst[0], np.abs(ours - theirs).max() / np.abs(theirs).max())
        worst[1] = max(
            worst[1], np.abs(ours_forces - theirs_forces).max() / np.abs(theirs_forces).max()
        )
    return worst


def perform(library, shared, trick, floor_seconds):
    *_, height = trick
    # The robot feels how much the floor gives, as it would by standing on it.
    library.prepare_trick(*map(float, trick), 0.0, floor_seconds)
    box = (shared[3], height) if height else None
    twin = Twin(library, shared, box, floor_seconds)
    library.take_control(ALL_SKILLS)
    position, rotation = shared[:3].copy(), shared[3:12].reshape(3, 3).copy()
    twin.set_state(
        position, rotation, shared[12 : 12 + JOINTS].copy(), np.zeros(6), np.zeros(JOINTS)
    )
    for _ in range(int(SECONDS / STEP)):
        twin.share_state()
        library.control(*twin.feet_load(), STEP)
        twin.drive(shared[:JOINTS].copy())
        mujoco.mj_step(twin.model, twin.data)
    upright = twin.data.xmat[1].reshape(3, 3)[2, 2]
    return bool(twin.data.qpos[2] - height > FALLEN_BELOW and upright > 0.7)


def main():
    library, shared = load_library()
    mass, forces = compare_equations(library, shared)
    print(f"Largest difference: mass matrix {mass:.1e}, forces {forces:.1e}")
    tricks = {}
    for name, trick in TRICKS.items():
        tricks[name] = {
            floor: perform(library, shared, trick, seconds) for floor, seconds in FLOORS.items()
        }
        print(f"{name:18}", tricks[name])
    study = {"massDifference": float(mass), "forceDifference": float(forces), "tricks": tricks}
    (HOME / "results/mujoco.json").write_text(json.dumps(study, indent=2) + "\n")


if __name__ == "__main__":
    main()
