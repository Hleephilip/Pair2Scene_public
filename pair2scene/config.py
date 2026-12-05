"""Small, validated public configuration and directed interaction graphs."""

import copy
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = {
    "PRIOR": {
        "TYPE": "intergen",
        "CHECKPOINT": "checkpoints/intergen.ckpt",
        "NORMALIZATION_DIR": "data",
    },
    "SCENE": {"PEOPLE": 3, "FRAMES": 210, "PROMPT": "", "EDGES": [], "GROUPS": []},
    "SAMPLING": {"STEPS": 50, "CFG_SCALE": 3.5, "SEED": 0, "NUM_SAMPLES": 1},
    "LOSSES": {
        "COL_WEIGHT": 1000.0,
        "RELATED_MARGIN": 0.3,
        "UNRELATED_MARGIN": 0.5,
        "COH_WEIGHT": 100.0,
        "COH_RADIUS": 0.6,
        "SEP_WEIGHT": 100.0,
        "SEP_MARGIN": 1.0,
    },
    "OUTPUT_DIR": "results/intergen_3p",
}


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError("{} must be an integer >= {}".format(name, minimum))


def validate(cfg):
    prior, scene, sampling = cfg["PRIOR"], cfg["SCENE"], cfg["SAMPLING"]
    if prior["TYPE"] not in {"intergen", "in2in"}:
        raise ValueError("PRIOR.TYPE must be intergen or in2in")
    for key in ("CHECKPOINT", "NORMALIZATION_DIR"):
        if not isinstance(prior[key], str) or not prior[key].strip():
            raise ValueError("PRIOR.{} must be a nonempty path".format(key))
    _integer(scene["PEOPLE"], "SCENE.PEOPLE", 2)
    _integer(scene["FRAMES"], "SCENE.FRAMES", 1)
    if scene["FRAMES"] > 5000:
        raise ValueError("SCENE.FRAMES exceeds the pretrained positional encoding limit (5000)")
    if prior["TYPE"] == "in2in" and scene["PEOPLE"] != 2:
        raise ValueError("The in2IN release supports exactly two people")
    _integer(sampling["STEPS"], "SAMPLING.STEPS", 1)
    if not any(len(range(0, 1000, stride)) == sampling["STEPS"] for stride in range(1, 1000)):
        raise ValueError("SAMPLING.STEPS must admit integer-stride DDIM over 1000 timesteps")
    _integer(sampling["SEED"], "SAMPLING.SEED", 0)
    _integer(sampling["NUM_SAMPLES"], "SAMPLING.NUM_SAMPLES", 1)
    if sampling["SEED"] + sampling["NUM_SAMPLES"] - 1 >= 2**32:
        raise ValueError("Sample seeds must be smaller than 2**32")
    if not isinstance(scene["PROMPT"], str):
        raise ValueError("SCENE.PROMPT must be text")
    for name, value in [("SAMPLING.CFG_SCALE", sampling["CFG_SCALE"])] + list(
        cfg["LOSSES"].items()
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("{} must be a finite nonnegative number".format(name))
    if not isinstance(cfg["OUTPUT_DIR"], str) or not cfg["OUTPUT_DIR"].strip():
        raise ValueError("OUTPUT_DIR must be a nonempty path")
    Graph(scene)
    return cfg


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        supplied = yaml.safe_load(handle)
    if not isinstance(supplied, dict):
        raise ValueError("Configuration must be a YAML mapping")
    cfg = copy.deepcopy(DEFAULTS)
    for section, value in supplied.items():
        if section not in cfg:
            raise ValueError("Unknown configuration key: {}".format(section))
        if isinstance(cfg[section], dict):
            if not isinstance(value, dict):
                raise ValueError("{} must be a mapping".format(section))
            unknown = set(value) - set(cfg[section])
            if unknown:
                raise ValueError("Unknown {} keys: {}".format(section, sorted(unknown)))
            cfg[section].update(value)
        else:
            cfg[section] = value
    if cfg["PRIOR"]["TYPE"] == "in2in":
        if "CHECKPOINT" not in supplied.get("PRIOR", {}):
            cfg["PRIOR"]["CHECKPOINT"] = "checkpoints/in2in.pt"
        if "CFG_SCALE" not in supplied.get("SAMPLING", {}):
            cfg["SAMPLING"]["CFG_SCALE"] = 4.0
    return validate(cfg)


class Graph:
    """SOURCE j -> TARGET i conditions person i on person j; preserve edge order."""

    def __init__(self, scene):
        self.people = scene["PEOPLE"]
        self.incoming = [[] for _ in range(self.people)]
        self.texts = {}
        edges = scene["EDGES"]
        if not isinstance(edges, list):
            raise ValueError("SCENE.EDGES must be a list")
        for edge in edges:
            if not isinstance(edge, dict) or set(edge) - {"SOURCE", "TARGET", "TEXT"}:
                raise ValueError("Each edge accepts SOURCE, TARGET and optional TEXT")
            if not {"SOURCE", "TARGET"}.issubset(edge):
                raise ValueError("Each edge requires SOURCE and TARGET")
            source, target = edge["SOURCE"], edge["TARGET"]
            for value in (source, target):
                if type(value) is not int or not 0 <= value < self.people:
                    raise ValueError("Edge person IDs must be integers in [0, PEOPLE)")
            if source == target or (target, source) in self.texts:
                raise ValueError("Self edges and duplicate directed edges are not supported")
            prompt = edge.get("TEXT", scene["PROMPT"])
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Every edge needs TEXT or a nonempty SCENE.PROMPT")
            self.incoming[target].append(source)
            self.texts[(target, source)] = prompt
        if any(not neighbors for neighbors in self.incoming):
            raise ValueError("Every person must have at least one incoming edge")
        self.groups = scene["GROUPS"]
        if not isinstance(self.groups, list):
            raise ValueError("SCENE.GROUPS must be a list of nonempty person-ID lists")
        assigned = set()
        for group in self.groups:
            if not isinstance(group, list) or not group:
                raise ValueError("Groups must be nonempty lists")
            for person in group:
                if type(person) is not int or not 0 <= person < self.people or person in assigned:
                    raise ValueError("Group members must be valid, unique person IDs across groups")
                assigned.add(person)

    def related(self, i, k):
        return (i, k) in self.texts or (k, i) in self.texts
