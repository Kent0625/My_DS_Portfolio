import tempfile
from pathlib import Path
import unittest

import pandas as pd
from PIL import Image
from data import FIVE, load_corpus
from verify_part3 import verify
import numpy as np
import torch
from data import Corpus, partitions
from model import Regressor


class Controls(unittest.TestCase):
    def test_matched_models(self):
        args = (7, torch.zeros(7), torch.ones(7))
        a, b = [
            Regressor(method, *args) for method in ("program_fixed", "random_fixed")
        ]
        for (ka, pa), (kb, pb) in zip(
            a.named_parameters(), b.named_parameters(), strict=True
        ):
            self.assertEqual(ka, kb)
            if ka == "spatial":
                self.assertTrue(torch.equal(pa.sort().values, pb.sort().values))
                self.assertFalse(torch.equal(pa, pb))
                self.assertFalse(pa.requires_grad or pb.requires_grad)
            else:
                self.assertTrue(torch.equal(pa, pb))
        self.assertEqual(a(torch.zeros(2, 5, 1, 16, 16), torch.zeros(2, 7)).shape, (2,))

    def test_group_splits(self):
        groups = np.arange(6).repeat(4)
        corpus = Corpus(None, None, None, groups, groups, None, "test")
        observed = []
        for _, tr, va, te in partitions(corpus, {}):
            self.assertFalse(
                set(groups[tr]) & set(groups[va])
                or set(groups[tr]) & set(groups[te])
                or set(groups[va]) & set(groups[te])
            )
            observed.extend(te)
        self.assertEqual(sorted(observed), list(range(len(groups))))


class OriginalInputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        source = self.root / "simulation_output1"
        source.mkdir()
        results = self.root / "results1"
        results.mkdir()
        rows = []
        for i, split in enumerate(["train", "train", "val", "test"]):
            names = []
            for j in range(5):
                name = f"frame{i}_{j}.png"
                names.append(name)
                Image.fromarray(np.full((16, 16), i * 5 + j, dtype=np.uint8)).save(
                    source / name
                )
            rows.append(
                dict(
                    instance_id=i,
                    base_image=f"base{i}",
                    category="fixture",
                    se_diopters=float(i),
                    split=split,
                    frame_files=";".join(names),
                    **{c: 1.0 for c in [*FIVE, "slope_mean", "slope_var"]},
                )
            )
        self.rows = pd.DataFrame(rows)
        self.rows.drop(columns="split").to_csv(source / "data.csv", index=False)
        self.rows[
            ["instance_id", "base_image", "category", "se_diopters", "split"]
        ].to_csv(results / "splits.csv", index=False)
        self.prediction = results / "fusion_test_predictions.csv"
        pd.DataFrame(
            [
                dict(
                    instance_id=3,
                    se_true=3.0,
                    se_pred_fusion_F5=2.5,
                    se_pred_fusion_F7=3.0,
                )
            ]
        ).to_csv(self.prediction, index=False)

    def test_replay_adapter(self):
        corpus = load_corpus(self.root, "part3", ["slope_mean", "slope_var"])
        self.assertEqual(corpus.frames.shape, (4, 5, 1, 16, 16))
        self.assertEqual(corpus.features.shape, (4, 7))
        five = load_corpus(self.root, "part3")
        self.assertEqual(five.features.shape, (4, 5))
        self.assertEqual(verify(self.root)["F5"]["within050"], 100)
        self.assertEqual(verify(self.root)["F7"]["mae"], 0)

    def test_split_integrity(self):
        self.prediction.write_text(
            "instance_id,se_true,se_pred_fusion_F5,se_pred_fusion_F7\n"
        )
        with self.assertRaisesRegex(ValueError, "Predictions do not match"):
            verify(self.root)
        source = self.root / "simulation_output1"
        (source / "frame3_0.png").write_bytes((source / "frame0_0.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate frame content"):
            load_corpus(self.root, "part3", ["slope_mean", "slope_var"])


if __name__ == "__main__":
    unittest.main()
