import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pair2scene.config import ROOT, Graph, load_config, validate
from pair2scene.diffusion import DDIM
from pair2scene.motion import load_motion_joints
from pair2scene.sampler import Pair2SceneSampler, segment_distance


class PublicContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs/intergen_3p.yaml")

    def test_star_direction_and_prompt_override(self):
        self.cfg["SCENE"]["EDGES"][1]["TEXT"] = "Two people bow."
        graph = Graph(self.cfg["SCENE"])
        self.assertEqual(graph.incoming, [[1, 2], [0], [0]])
        self.assertEqual(graph.texts[(0, 2)], "Two people bow.")
        self.assertTrue(graph.related(0, 1))
        self.assertFalse(graph.related(1, 2))

    def test_cycle_and_unassigned_groups(self):
        self.cfg["SCENE"]["EDGES"] = [
            {"SOURCE": 0, "TARGET": 1},
            {"SOURCE": 1, "TARGET": 2},
            {"SOURCE": 2, "TARGET": 0},
        ]
        self.cfg["SCENE"]["GROUPS"] = [[0, 1]]
        validate(self.cfg)
        self.assertEqual(Graph(self.cfg["SCENE"]).incoming, [[2], [0], [1]])

    def test_invalid_graphs_fail_early(self):
        for change in ("self", "duplicate", "outside", "isolated", "groups"):
            cfg = copy.deepcopy(self.cfg)
            if change == "self":
                cfg["SCENE"]["EDGES"][0]["SOURCE"] = 0
            if change == "duplicate":
                cfg["SCENE"]["EDGES"].append(cfg["SCENE"]["EDGES"][0])
            if change == "outside":
                cfg["SCENE"]["EDGES"][0]["SOURCE"] = 3
            if change == "isolated":
                cfg["SCENE"]["EDGES"].pop()
            if change == "groups":
                cfg["SCENE"]["GROUPS"] = [[0, 1], [1, 2]]
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(cfg)

    def test_in2in_has_exactly_two_people(self):
        cfg = load_config(ROOT / "configs/in2in_2p.yaml")
        self.assertEqual(cfg["SAMPLING"]["CFG_SCALE"], 4.0)
        cfg["SCENE"]["PEOPLE"] = 3
        with self.assertRaisesRegex(ValueError, "exactly two"):
            validate(cfg)

    def test_unknown_options_and_nonfinite_weights_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            path.write_text("SAMPLING:\n  TYPO: 50\n")
            with self.assertRaisesRegex(ValueError, "Unknown"):
                load_config(path)
        self.cfg["LOSSES"]["COL_WEIGHT"] = float("nan")
        with self.assertRaises(ValueError):
            validate(self.cfg)

    def test_ddim_mapping_and_final_transition(self):
        schedule = DDIM(50)
        self.assertEqual(schedule.timesteps, list(range(0, 1000, 20)))
        x, clean = torch.randn(1, 3, 262), torch.randn(1, 3, 262)
        self.assertTrue(torch.equal(schedule.transition(x, clean, 0), clean))
        self.assertTrue(torch.isfinite(schedule.noise(x, clean, 0)).all())
        self.assertLess(schedule.alphas[0], 1.0)

    def test_prior_strength_does_not_grow_with_neighbor_count(self):
        backend = SimpleNamespace(
            device=torch.device("cpu"),
            predict=lambda x, other, cond, timestep: torch.ones_like(x),
        )
        sampler = Pair2SceneSampler(backend, None, self.cfg)
        star = Graph(self.cfg["SCENE"])
        samples = [torch.zeros(1, 4, 262) for _ in range(3)]
        conditions = {edge: None for edge in star.texts}
        hub = sampler.prior_gradient(0, samples, samples, star, conditions, 20)
        leaf = sampler.prior_gradient(1, samples, samples, star, conditions, 20)
        self.assertTrue(torch.equal(hub, leaf))
        self.assertGreater(float(hub.norm()), 0)

    def test_refinement_uses_a_shared_scene_snapshot(self):
        sampler = Pair2SceneSampler.__new__(Pair2SceneSampler)
        sampler.prior_gradient = lambda target, proposals, *args: proposals[1 - target]
        sampler.geometry_gradient = lambda target, proposals, *args: (
            torch.zeros_like(proposals[target]),
            {"col": 0, "coh": 0, "sep": 0},
        )
        proposals = [torch.ones(1, 1, 1), torch.full((1, 1, 1), 2.0)]
        result, _ = sampler.refine(proposals, None, SimpleNamespace(people=2), None, 0)
        self.assertEqual([float(x.item()) for x in result], [-1.0, 1.0])
        self.assertEqual([float(x.item()) for x in proposals], [1.0, 2.0])

    def test_degenerate_bones_have_finite_gradients(self):
        a = torch.zeros(1, 3, requires_grad=True)
        b = torch.tensor([[0.1, 0.0, 0.0]])
        distance = segment_distance(a, a, b, b)
        distance.sum().backward()
        self.assertTrue(torch.allclose(distance, torch.tensor([0.1])))
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_motion_archive_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.npz"
            raw = np.arange(2 * 3 * 262, dtype=np.float32).reshape(2, 3, 262)
            np.savez_compressed(path, raw=raw)
            self.assertTrue(
                np.array_equal(load_motion_joints(path), raw[..., :66].reshape(2, 3, 22, 3))
            )
            np.savez_compressed(path, raw=np.full((2, 3, 262), np.nan))
            with self.assertRaises(ValueError):
                load_motion_joints(path)


if __name__ == "__main__":
    unittest.main()
