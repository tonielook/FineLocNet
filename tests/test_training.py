import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.io as sio
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import nn
from torch.utils.data import Dataset

from main_workbench.inference import CheckpointConfig
from main_workbench.runtime.evaluation import evaluate_predictions, match_predictions
from main_workbench.runtime.runner import evaluate, train


class TinyImages(Dataset):
    def __init__(self, folder, identifiers, config):
        self.identifiers = identifiers

    def __len__(self):
        return len(self.identifiers)

    def __getitem__(self, index):
        return torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.zeros(1, 2, 2)


class TinyModel(nn.Module):
    def __init__(self, options):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, image):
        prediction = image * self.weight
        return prediction, prediction


class ScriptedLoss(nn.Module):
    def __init__(self, validation_losses):
        super().__init__()
        self.validation_losses = iter(validation_losses)

    def forward(self, prediction, target):
        if torch.is_grad_enabled():
            return prediction.square().mean()
        return prediction.sum() * 0 + next(self.validation_losses)


class ZeroOffsetLoss(nn.Module):
    def forward(self, prediction, target, grid):
        return prediction.sum() * 0


class CPUScaler:
    def __init__(self, *args):
        self.value = 1.0

    def get_scale(self):
        return self.value

    def scale(self, loss):
        return loss

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass


class OverflowScaler(CPUScaler):
    def step(self, optimizer):
        pass

    def update(self):
        self.value /= 2


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "20261109-230000_FineLocNet_abcdef"
        self.config = CheckpointConfig(checkpoint_path="")

    def train_cpu(
        self, losses, evaluator=None, scaler=CPUScaler, epochs=10, patience=2
    ):
        from contextlib import nullcontext

        metrics = evaluate_predictions(
            {1: np.array([[1, 2, 3]])}, {1: np.array([[1.2, 2.3, 3.4]])}
        )[0]
        with (
            mock.patch(
                "main_workbench.runtime.runner.require_gpu",
                return_value=torch.device("cpu"),
            ),
            mock.patch(
                "main_workbench.runtime.runner.image_files",
                return_value=[Path("im1.mat"), Path("im2.mat")],
            ),
            mock.patch("main_workbench.runtime.runner.TrainingImages", TinyImages),
            mock.patch("main_workbench.runtime.runner.FineLocNet", TinyModel),
            mock.patch(
                "main_workbench.runtime.runner.MSE3D", return_value=ScriptedLoss(losses)
            ),
            mock.patch(
                "main_workbench.runtime.runner.SubPixelOffsetLoss",
                return_value=ZeroOffsetLoss(),
            ),
            mock.patch("main_workbench.runtime.runner.torch.amp.GradScaler", scaler),
            mock.patch(
                "main_workbench.runtime.runner.torch.amp.autocast",
                side_effect=lambda *args: nullcontext(),
            ),
            mock.patch(
                "main_workbench.runtime.runner.evaluate",
                side_effect=evaluator or (lambda *args: metrics),
            ),
        ):
            return train(
                self.config, self.root / "data", self.output, epochs, 1, 0.01, patience
            )

    def test_early_stop_best_latest_and_tensorboard(self):
        evaluated = []

        def evaluator(model, config, folder, output, device):
            best_weights = torch.load(self.output / "ckpt_best_loss", weights_only=True)
            self.assertEqual(
                float(model.weight.detach()), float(best_weights["weight"])
            )
            evaluated.append(folder)
            return evaluate_predictions({1: np.zeros((1, 3))}, {1: np.ones((1, 3))})[0]

        best = self.train_cpu([0.005, 0.004, 0.00400005, 0.0040001], evaluator)
        self.assertEqual(best.name, "ckpt_best_loss")
        self.assertFalse((self.output / "checkpoint.pt").exists())
        best_metadata = json.loads(best.with_suffix(".json").read_text())
        latest_metadata = json.loads((self.output / "ckpt_latest.json").read_text())
        self.assertEqual(best_metadata["epoch"], 2)
        self.assertEqual(latest_metadata["epoch"], 4)
        self.assertEqual(best_metadata["completed_epochs"], 4)
        self.assertEqual(best_metadata["requested_epochs"], 10)
        self.assertEqual(best_metadata["stop_reason"], "early_stopping")
        self.assertTrue(best_metadata["training_complete"])
        self.assertTrue(best_metadata["evaluation_complete"])
        self.assertEqual(evaluated, [self.root / "data/data_test"])
        with (self.output / "training.csv").open() as handle:
            history = list(csv.DictReader(handle))
        self.assertEqual(len(history), 4)
        self.assertEqual(
            [int(row["epochs_without_improvement"]) for row in history], [0, 0, 1, 2]
        )
        events = EventAccumulator(str(self.output / "tensorboard")).Reload()
        for tag in (
            "Loss/train_total",
            "Loss/validation_total",
            "Loss/train_mse3d",
            "Loss/validation_offset_mse",
            "Training/learning_rate",
            "Training/optimizer_steps",
            "Training/skipped_amp_steps",
            "Training/amp_scale",
            "Training/validation_max_output",
            "Training/epoch_seconds",
            "Training/epochs_without_improvement",
            "Test/recall",
            "Test/precision",
            "Test/rmse_x",
            "Test/rmse_3d",
        ):
            self.assertIn(tag, events.Tags()["scalars"])
        self.assertEqual(
            [event.step for event in events.Scalars("Loss/train_total")], [1, 2, 3, 4]
        )
        self.assertIn("Training/configuration/text_summary", events.Tags()["tensors"])

    def test_small_improvement_still_keeps_actual_best_weights(self):
        best = self.train_cpu([0.005, 0.004, 0.00399995, 0.00399994])
        metadata = json.loads(best.with_suffix(".json").read_text())
        self.assertEqual(metadata["epoch"], 4)
        self.assertEqual(metadata["stop_reason"], "early_stopping")

    def test_maximum_epochs_and_test_failure_preserve_uncompleted_weights(self):
        def failed_evaluation(*args):
            raise RuntimeError("Test decoding failed")

        with self.assertRaisesRegex(RuntimeError, "Test decoding failed"):
            self.train_cpu([0.005, 0.004], failed_evaluation, epochs=2)
        for name in ("ckpt_best_loss", "ckpt_latest"):
            metadata = json.loads((self.output / name).with_suffix(".json").read_text())
            self.assertEqual(metadata["stop_reason"], "maximum_epochs")
            self.assertTrue(metadata["training_finished"])
            self.assertFalse(metadata["training_complete"])
            self.assertFalse(metadata["evaluation_complete"])

    def test_zero_optimizer_updates_cannot_complete(self):
        with self.assertRaisesRegex(RuntimeError, "no optimizer updates"):
            self.train_cpu([0.005, 0.004], scaler=OverflowScaler, epochs=2)
        self.assertFalse((self.output / "ckpt_best_loss").exists())
        metadata = json.loads((self.output / "ckpt_latest.json").read_text())
        self.assertFalse(metadata["training_complete"])

    def test_old_checkpoint_or_new_weights_are_not_overwritten(self):
        self.output.mkdir()
        old = self.output / "checkpoint.pt"
        old.write_bytes(b"preserved old model")
        with self.assertRaises(FileExistsError):
            train(self.config, self.root, self.output, 1, 1, 0.01)
        self.assertEqual(old.read_bytes(), b"preserved old model")

    def test_matcher_preserves_ambiguity_order_and_inclusive_gates(self):
        self.assertEqual(
            match_predictions(
                np.array([[0, 0, 0], [10, 0, 0]]), np.array([[0, 0, 0], [5, 0, 0]])
            ),
            [(1, 1), (0, 0)],
        )
        gt = np.array([[0, 0, 0]])
        self.assertEqual(match_predictions(gt, np.array([[6, 0, 6]])), [(0, 0)])
        for prediction in ([6.00001, 0, 0], [0, 0, 6.00001], [5, 5, 0]):
            self.assertEqual(match_predictions(gt, np.array([prediction])), [])
        self.assertEqual(len(match_predictions(np.vstack([gt, gt]), gt)), 1)

    def test_macro_detection_rates_pooled_rates_and_pair_weighted_rmse(self):
        summary, rows, matches = evaluate_predictions(
            {
                1: np.array([[0, 0, 0]]),
                2: np.array([[0, 0, 0], [20, 0, 0], [40, 0, 0]]),
            },
            {1: np.array([[1, 2, 3], [80, 80, 0]]), 2: np.array([[-1, 0, 2]])},
        )
        self.assertAlmostEqual(summary["recall"], 2 / 3)
        self.assertAlmostEqual(summary["precision"], 0.75)
        self.assertAlmostEqual(summary["pooled_recall"], 0.5)
        self.assertAlmostEqual(summary["pooled_precision"], 2 / 3)
        self.assertEqual(summary["true_positives"], 2)
        self.assertEqual(summary["false_positives"], 1)
        self.assertEqual(summary["false_negatives"], 2)
        self.assertAlmostEqual(summary["rmse_x"], 1)
        self.assertAlmostEqual(summary["rmse_y"], np.sqrt(2))
        self.assertAlmostEqual(summary["rmse_z"], np.sqrt(6.5))
        self.assertAlmostEqual(summary["rmse_3d"], np.sqrt(9.5))
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(matches), 2)

    def test_no_matches_are_explicitly_undefined_not_zero_error(self):
        summary, rows, matches = evaluate_predictions(
            {1: np.zeros((1, 3))}, {1: np.empty((0, 3))}
        )
        self.assertEqual(summary["recall"], 0)
        self.assertEqual(summary["precision"], 0)
        self.assertEqual(summary["false_negatives"], 1)
        for key in ("rmse_x", "rmse_y", "rmse_z", "rmse_3d"):
            self.assertIsNone(summary[key])
        json.dumps(summary, allow_nan=False)
        self.assertEqual(matches, [])
        self.assertEqual(len(rows), 1)

    def test_missing_images_and_nonfinite_coordinates_fail_explicitly(self):
        with self.assertRaises(ValueError):
            evaluate_predictions({1: np.zeros((1, 3))}, {})
        with self.assertRaises(ValueError):
            match_predictions(np.zeros((1, 3)), np.array([[np.nan, 0, 0]]))

    def test_evaluation_writes_all_test_images_predictions_and_matched_errors(self):
        folder = self.root / "data_test"
        (folder / "noise").mkdir(parents=True)
        for identifier in (1, 2):
            sio.savemat(
                folder / "noise" / f"im{identifier}.mat", {"g": np.ones((176, 176))}
            )
        (folder / "label.txt").write_text("1 80 80 0 10\n2 80 80 0 10\n")
        output = self.root / "evaluation"
        decoder = mock.Mock(
            side_effect=[
                (np.array([[80.2, 80.3, 0.4]]), np.array([10]), None),
                (None, None, None),
            ]
        )
        with mock.patch(
            "main_workbench.runtime.runner.FineLocNetPostprocess", return_value=decoder
        ):
            metrics = evaluate(
                TinyModel(None), self.config, folder, output, torch.device("cpu")
            )
        self.assertEqual(metrics["n_images"], 2)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["rmse_3d"], np.sqrt(0.29))
        saved = json.loads((output / "metrics.json").read_text())
        self.assertEqual(saved, metrics)
        for filename, expected_rows in (
            ("metrics.csv", 1),
            ("per_image.csv", 2),
            ("localizations.csv", 1),
            ("matched_errors.csv", 1),
        ):
            with (output / filename).open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), expected_rows)
