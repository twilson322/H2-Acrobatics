"""Writes the H2 page's data, its registry entry and README.md from the saved studies.

    python3 tools/export_web_data.py <site page folder> <site projects.json>

Run from the repository root after `cargo build --release`, the studies, the MuJoCo check and
`cargo test --release > results/tests.txt`. It stops if a study no longer supports a sentence in the
templates.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from check_in_mujoco import ALL_SKILLS, TRICKS, load_library
from page_export import require, study, write

STUDIES = (
    "robot",
    "timing",
    "backflip",
    "skills",
    "surprises",
    "boxes",
    "tricks",
    "mujoco",
    "newton",
)
GRAVITY = 9.81
FIRM = 0.8
OPENING_SECONDS = 2.6
KEEP_EVERY = 3  # frames of the opening scene


def percent(value):
    return f"{100 * value:.0f}%"


def average(values):
    return sum(values) / len(values)


def table(columns, rows):
    return {"type": "table", "columns": columns, "rows": rows}


def load_results():
    return SimpleNamespace(**{name: study(name) for name in STUDIES})


def landed_with(results, skills):
    return next(row["landed"] for row in results.skills["skills"] if row["name"] == skills)


def highest_box(results):
    landed = [
        height
        for height, rise in zip(results.boxes["heights"], results.boxes["rises"], strict=True)
        if rise > 0
    ]
    return max(landed)


def trick_counts(results):
    pairs = [
        pair
        for kind in results.tricks
        for pair in zip(kind["possible"], kind["landed"], strict=True)
    ]
    possible = sum(1 for allowed, _ in pairs if allowed)
    return len(pairs), possible, sum(1 for allowed, landed in pairs if allowed and landed)


TWIST_MOMENT = 0.4  # s after takeoff


def twist_at(results, kind, time):
    trace = results.backflip
    index = next(k for k, seconds in enumerate(trace["seconds"]) if seconds >= time - 1e-9)
    return trace[kind][index]


def twist_in_flight(results, kind):
    return twist_at(results, kind, results.backflip["takeoff"] + TWIST_MOMENT)


def check_claims(results):
    prepared, everything, plain = (
        landed_with(results, name) for name in ("Prepared", "Everything", "Only Joint Angles")
    )
    require(max(plain) < 0.25, "copying joint angles no longer nearly always fails")
    require(average(prepared) > 0.9, "random surprises now fail more often")
    require(average(prepared) > average(everything) + 0.1, "rehearsing no longer helps")
    names = results.skills["tricks"]
    gains = [a - b for a, b in zip(prepared, everything, strict=True)]
    require(names[gains.index(max(gains))] == "Box Jump", "another trick now gains the most")
    require(all(a >= b for a, b in zip(everything, plain, strict=True)), "a trick got worse")
    _, possible, landed = trick_counts(results)
    require(landed / possible > 0.95, "possible tricks no longer nearly always land")
    for kind in results.tricks:
        failures = [
            index // len(kind["distances"])
            for index, allowed in enumerate(kind["possible"])
            if not allowed
        ]
        require(not failures or kind["name"] == "Backflip", f"{kind['name']} now has limits too")
    require(
        twist_in_flight(results, "steered") < 0.6 * twist_in_flight(results, "free"),
        "steering no longer halves the twist in flight",
    )
    require(
        all(floors["firm"] for floors in results.mujoco["tricks"].values()),
        "a trick falls in MuJoCo on a firm floor",
    )
    require(3.6 < max(results.backflip["load"]) / weight(results) < 4.4, "the impact changed")


def weight(results):
    return results.robot["mass"] * GRAVITY


def tricks_table(results):
    rows = []
    for kind in results.tricks:
        width = len(kind["distances"])
        for row, rise in enumerate(kind["rises"]):
            place = slice(row * width, (row + 1) * width)
            rows.append((kind["name"], rise, sum(kind["landed"][place]), width))
    rises = sorted({rise for _, rise, _, _ in rows if rise >= 0.4 - 1e-9})
    names = [kind["name"] for kind in results.tricks]
    cells = {(name, rise): f"{landed:.0f} of {width}" for name, rise, landed, width in rows}
    return table(
        ["Height", *names],
        [
            [f"{100 * rise:.0f} cm", *[cells.get((name, rise), "") for name in names]]
            for rise in rises
        ],
    )


def boxes_table(results):
    rows = [
        [
            f"{100 * height:.0f} cm",
            f"{100 * rise:.0f} cm" if rise > 0 else "None works",
            "Landed" if rise > 0 else "Not possible",
        ]
        for height, rise in zip(results.boxes["heights"], results.boxes["rises"], strict=True)
    ]
    return table(["Box", "Body rises by", "Result"], rows)


def skills_table(results):
    names = {
        "Only Joint Angles": "Only copies joint angles",
        "All but Feedback": "Everything except motion feedback",
        "All but Steering": "Everything except steering",
        "All but Reaching": "Everything except foot placement control",
        "Everything": "Everything, without a test run",
        "Prepared": "Everything, with a test run",
    }
    return table(
        ["The robot uses", *results.skills["tricks"]],
        [
            [names[row["name"]], *[percent(share) for share in row["landed"]]]
            for row in results.skills["skills"]
        ],
    )


def most_before_fall(sweep, trick):
    landed = sweep["landed"][trick]
    first_fall = landed.index(0) if 0 in landed else len(landed)
    return sweep["values"][first_fall - 1], first_fall == len(landed)


def surprises_table(results):
    kinds = (
        ("load", "Load, kg", lambda value: f"{value:.0f}"),
        ("softness", "Mat, ms", lambda value: f"{1000 * value:.0f}"),
        ("push", "Push, Ns", lambda value: f"{value:.0f}"),
        ("side", "Side push, Ns", lambda value: f"{value:.0f}"),
        ("friction", "Friction", lambda value: f"{value:.2f}"),
    )
    rows = []
    for trick, name in enumerate(results.skills["tricks"]):
        cells = []
        for key, _, text in kinds:
            value, never_fell = most_before_fall(results.surprises[key], trick)
            words = "below" if key == "friction" else "over"
            cells.append(f"{words} {text(value)}" if never_fell else text(value))
        rows.append([name, *cells])
    return table(["Trick", *[heading for _, heading, _ in kinds]], rows)


def landing_chart(results):
    trace = results.backflip
    return {
        "type": "line",
        "x": trace["seconds"],
        "xLabel": "Seconds",
        "yLabel": "Push of the floor, times the robot's weight",
        "digits": 1,
        "xDigits": 1,
        "series": [
            {
                "name": "Push of the floor",
                "y": [round(v / weight(results), 2) for v in trace["load"]],
            }
        ],
        "xTicks": [0, 0.4, 0.8, 1.2, 1.6, 2, 2.4],
        "yRange": [0, 5],
        "yTicks": [0, 1, 2, 3, 4, 5],
    }


def twist_chart(results):
    trace = results.backflip
    end = next(k for k, time in enumerate(trace["seconds"]) if time > trace["touchdown"])
    start = next(k for k, time in enumerate(trace["seconds"]) if time >= trace["takeoff"])
    return {
        "type": "line",
        "x": [round(time - trace["takeoff"], 2) for time in trace["seconds"][start:end]],
        "xLabel": "Seconds in the air",
        "yLabel": "Twist in degrees",
        "digits": 1,
        "xDigits": 1,
        "series": [
            {"name": "Without steering", "y": trace["free"][start:end]},
            {"name": "With steering", "y": trace["steered"][start:end]},
        ],
        "xTicks": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        "yRange": [0, 12],
        "yTicks": [0, 3, 6, 9, 12],
    }


def engines_table(results):
    words = {True: "Landed", False: "Fell"}
    engines = list(next(iter(results.newton.values())))
    return table(
        [
            "Trick",
            "MuJoCo, firm floor",
            "MuJoCo, mat",
            "MuJoCo, soft mat",
            *[f"Newton, {engine}" for engine in engines],
        ],
        [
            [
                name,
                *[words[floors[kind]] for kind in ("firm", "medium", "soft")],
                *[words[results.newton[name][engine]] for engine in engines],
            ]
            for name, floors in results.mujoco["tricks"].items()
        ],
    )


def outcomes(study):
    return [landed for engines in study.values() for landed in engines.values()]


def numbers_for_text(results):
    prepared, everything = (landed_with(results, name) for name in ("Prepared", "Everything"))
    soft = [
        landed
        for floors in results.mujoco["tricks"].values()
        for floor, landed in floors.items()
        if floor != "firm"
    ]
    names = results.skills["tricks"]
    box = names.index("Box Jump")
    tried, possible, landed = trick_counts(results)
    trace = results.backflip
    push = [
        load
        for time, load in zip(trace["seconds"], trace["load"], strict=True)
        if time < trace["takeoff"]
    ]
    spare = min(
        rise - height
        for height, rise in zip(results.boxes["heights"], results.boxes["rises"], strict=True)
        if rise > 0
    )
    difference = max(results.mujoco["massDifference"], results.mujoco["forceDifference"])
    return {
        "highestBox": f"{100 * highest_box(results):.0f}",
        "spare": f"{100 * spare:.0f}",
        "planSeconds": f"{results.timing['planSeconds']:.1f}",
        "prepareSeconds": f"{results.timing['prepareSeconds']:.0f}",
        "landedAll": percent(average(prepared)),
        "landedUnprepared": percent(average(everything)),
        "landedPlain": percent(average(landed_with(results, "Only Joint Angles"))),
        "samples": str(results.skills["samples"]),
        "triedTricks": str(tried),
        "possibleTricks": str(possible),
        "landedPossible": str(landed),
        "boxUnprepared": percent(everything[box]),
        "boxAll": percent(prepared[box]),
        "skillsLine": ", ".join(
            f"{percent(share)} ({name.lower()})"
            for name, share in zip(names, prepared, strict=True)
        ),
        "peakLoad": f"{max(trace['load']) / weight(results):.1f}",
        "pushLoad": f"{max(push) / weight(results):.1f}",
        "airSeconds": f"{trace['touchdown'] - trace['takeoff']:.1f}",
        "twistMoment": str(TWIST_MOMENT),
        "twistSteered": f"{twist_in_flight(results, 'steered'):.1f}",
        "twistFree": f"{twist_in_flight(results, 'free'):.1f}",
        "twistEnd": f"{twist_at(results, 'free', trace['touchdown']):.0f}",
        "mujocoTricks": str(len(results.mujoco["tricks"])),
        "softLanded": str(sum(soft)),
        "softAll": str(len(soft)),
        "newtonLanded": str(sum(outcomes(results.newton))),
        "newtonAll": str(len(outcomes(results.newton))),
        "equationDigits": str(min(14, math.floor(-math.log10(difference)))),
        "mass": f"{results.robot['mass']:.0f}",
        "robotHeight": f"{results.robot['height']:.1f}",
    }


def skeleton(library, shared):
    """The joints of the model in the engine's order, for the page's 3D robot."""
    joints = {
        joint.get("name"): joint
        for joint in ElementTree.parse("model/h2.urdf").getroot().iter("joint")
    }

    def numbers(element, key):
        return [float(value) for value in element.get(key).split()]

    rows = []
    count = sum(joint.get("type") == "revolute" for joint in joints.values())
    for index in range(count):
        name = "".join(map(chr, shared[: library.joint_name(index)].astype(int)))
        joint = joints[name]
        origin = joint.find("origin")
        rows.append(
            {
                "link": joint.find("child").get("link"),
                "parent": joint.find("parent").get("link"),
                "offset": numbers(origin, "xyz"),
                "turned": numbers(origin, "rpy"),
                "axis": numbers(joint.find("axis"), "xyz"),
            }
        )
    return rows


def performance(library, shared, trick, seconds):
    library.plan_trick(*map(float, trick))
    width = library.numbers_per_frame()
    count = library.perform_trick(0.0, FIRM, 0.0, 0.0, 0.0, ALL_SKILLS)
    frames = np.ctypeslib.as_array(library.shared_numbers(), (count * width,)).reshape(count, width)
    kept = frames[frames[:, 0] <= seconds][::KEEP_EVERY]
    require(frames[-1, -1] == 0, "the opening backflip fell")
    return {"width": width, "numbers": [round(float(v), 4) for v in kept.ravel()]}


def scenes():
    library, shared = load_library()
    opening = performance(library, shared, TRICKS["Backflip"], OPENING_SECONDS)
    ready = {**opening, "numbers": opening["numbers"][: 2 * opening["width"]]}
    return {"skeleton": skeleton(library, shared), "opening": opening, "ready": ready}


def main(site_folder, registry_path):
    results = load_results()
    check_claims(results)
    charts = {
        "tricks": tricks_table(results),
        "boxes": boxes_table(results),
        "skills": skills_table(results),
        "surprises": surprises_table(results),
        "landing": landing_chart(results),
        "twist": twist_chart(results),
        "mujoco": engines_table(results),
    }
    write("h2-acrobatics", site_folder, registry_path, numbers_for_text(results), charts, scenes())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
