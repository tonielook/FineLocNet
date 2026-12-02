import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile
import torch
from PyQt5 import QtCore, QtGui, QtWidgets

from main_workbench import _analysis, _widgets, report
from main_workbench.adaptation import stage_targets
from main_workbench.app import MainWindow
from main_workbench.inference import CheckpointConfig
from main_workbench.modality import detect_tiff_modality
from main_workbench.project import Project
from main_workbench.roi import Roi
from main_workbench.registration import (
    calculate_relative_tracks,
    relative_msd_per_track,
    save_relative_analysis,
)
from main_workbench import pipeline
from main_workbench.runtime.runner import load_model, model_options
from main_workbench.runtime.targets import batch_xyz_to_boolean_grid_with_offsets
from main_workbench.track_editing import detect_jump_outliers
from main_workbench.viewer import EnsembleWidget


class WorkbenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.preferences = QtCore.QSettings(
            str(self.root / "preferences.ini"), QtCore.QSettings.IniFormat
        )
        preferences = mock.patch(
            "main_workbench.app._user_settings", return_value=self.preferences
        )
        preferences.start()
        self.addCleanup(preferences.stop)
        raw = self.root / "raw"
        raw.mkdir()
        rng = np.random.RandomState(3)
        self.dna = rng.randint(100, 300, (16, 192, 192), dtype=np.uint16)
        self.dna[:, 48:53, 48:53] += 1500
        self.single = raw / "single.tif"
        self.dual = raw / "dual.tif"
        tifffile.imwrite(
            self.single,
            self.dna,
            imagej=True,
            metadata={"axes": "TYX", "finterval": 0.5},
        )
        dual = np.stack((self.dna // 2, self.dna), axis=1)
        tifffile.imwrite(
            self.dual,
            dual,
            imagej=True,
            metadata={
                "axes": "TCYX",
                "finterval": 0.5,
                "Info": "Channel name #1 = cell\nChannel name #2 = DNA\n",
            },
        )
        self.project = Project(self.root / "project")
        for path in (self.single, self.dual):
            settings = self.project.add_video(path)
            settings.pixel_size_nm = 100.0
            settings.frame_interval_s = 0.5
            settings.roles_confirmed = True
        self.project.save()

    def result(self, path=None):
        return self.project.result(path or self.single)

    def wait_for_video(self, window):
        deadline = time.monotonic() + 10
        while window._video_worker is not None or window._pending_video is not None:
            self.application.processEvents()
            self.assertLess(time.monotonic(), deadline, "Video reader did not finish")
            time.sleep(0.005)
        self.assertFalse(window._video_loading)

    def close_window(self, window):
        if not window.close():
            self.wait_for_video(window)
            window.close()

    def open_window(self, *args):
        window = MainWindow(*args)
        self.addCleanup(self.close_window, window)
        self.wait_for_video(window)
        return window

    def save_rois(self, result):
        metadata = result.load_meta()
        metadata.update(
            rois=[Roi(0, 0, 0, 176, []).to_dict()],
            manual_rois_used=False,
            frame_shape=[192, 192],
            n_frames=16,
            pixel_size_nm=100.0,
            frame_interval_s=0.5,
        )
        result.save_meta(metadata)

    def tracks(self, result):
        self.save_rois(result)
        rows = []
        for identifier, start in ((2, 50.0), (7, 120.0)):
            for frame in range(1, 17):
                rows.append(
                    dict(
                        frame=frame,
                        id=identifier,
                        x=(start + frame * 0.1) * 100,
                        y=(60 + frame * 0.05) * 100,
                        z=frame * 3.0,
                    )
                )
        tracks = pd.DataFrame(rows)
        result.tracks_path.parent.mkdir(parents=True, exist_ok=True)
        _analysis.save_cleaned_tracks(
            result, tracks, self.project.videos[str(result.video_path)].acquisition()
        )
        result.save_ensemble_bead_ids({2, 7})
        return tracks

    def chart(self, videos=None):
        widget = EnsembleWidget(self.project.result)
        self.addCleanup(widget.close)
        widget.set_videos([str(path) for path in (videos or [self.single])])
        return widget

    def test_pretrained_model_is_safe_and_strictly_loadable(self):
        configuration = CheckpointConfig.from_checkpoint()
        model = load_model(configuration, torch.device("cpu"))
        manifest = json.loads(
            Path(configuration.checkpoint_path).with_suffix(".json").read_text()
        )
        self.assertEqual(len(model.state_dict()), manifest["tensor_count"])
        self.assertEqual(manifest["tensor_count"], 87)
        self.assertEqual(
            hashlib.sha256(
                Path(configuration.checkpoint_path).read_bytes()
            ).hexdigest(),
            manifest["weight_sha256"],
        )

    def test_bundled_checkpoint_is_the_requested_september_model(self):
        checkpoint = Path(CheckpointConfig.from_checkpoint().checkpoint_path)
        manifest = json.loads(checkpoint.with_suffix(".json").read_text())
        self.assertEqual(manifest["source_training_date"], "2026-09-20")
        self.assertEqual(manifest["source_epoch"], 198)
        self.assertEqual(manifest["tensor_count"], 87)
        self.assertEqual(
            manifest["source_checkpoint_sha256"],
            "7641a25b72fecf35daca01567beccce349b8e057d27fe146a52e60b780a91f23",
        )
        self.assertEqual(
            hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "6fc4985b9f71d277b2422cbc5c5a479290a20a4e079bbbbab3ce504143d03bd8",
        )

    def test_calibration_and_roles_must_be_confirmed(self):
        settings = self.project.videos[str(self.single)]
        settings.roles_confirmed = False
        with self.assertRaisesRegex(ValueError, "Confirm"):
            settings.validate()
        settings.roles_confirmed = True
        settings.pixel_size_nm = 0
        with self.assertRaisesRegex(ValueError, "pixel size"):
            settings.validate()
        settings.pixel_size_nm = 100
        settings.frame_interval_s = float("nan")
        with self.assertRaisesRegex(ValueError, "frame interval"):
            settings.validate()

    def test_channel_roles_are_explicit_and_project_local(self):
        single = self.result()
        dual = self.result(self.dual)
        np.testing.assert_array_equal(single.read_stack(), self.dna)
        self.assertIsNone(single.read_cell_stack())
        np.testing.assert_array_equal(dual.read_stack(), self.dna)
        np.testing.assert_array_equal(dual.read_cell_stack(), self.dna // 2)
        settings = self.project.videos[str(self.dual)]
        settings.dna_channel, settings.cell_channel = 0, 1
        switched = self.result(self.dual)
        self.assertNotEqual(switched.root, dual.root)
        np.testing.assert_array_equal(switched.read_stack(), self.dna // 2)
        self.assertTrue(switched.root.is_relative_to(self.project.root))
        self.assertFalse(any(self.single.parent.glob("*results*")))

    def test_single_channel_registration_follows_masked_texture_not_independent_dna_motion(
        self,
    ):
        from scipy.ndimage import gaussian_filter

        absolute = self.result()
        self.tracks(absolute)
        absolute_tracks = absolute.load_tracks()
        texture = 2000 + 1000 * gaussian_filter(
            np.random.RandomState(17).normal(size=(192, 192)), 2.5
        )
        yy, xx = np.mgrid[:192, :192]
        stack, rows = [], []
        for frame in range(5):
            x, y = 96 + 5 * frame, 96 - frame
            image = np.roll(np.roll(texture, 2 * frame, axis=1), -frame, axis=0)
            image = image + 9000 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 4.5)
            stack.append(image)
            rows.append(dict(frame=frame + 1, id=1, x=x * 100.0, y=y * 100.0, z=200.0))
        tifffile.imwrite(
            self.single,
            np.asarray(stack, dtype=np.float32),
            photometric="minisblack",
            metadata={"axes": "TYX"},
        )
        settings = self.project.videos[str(self.single)]
        settings.cell_channel = 0
        settings.validate()
        result = self.result()
        self.assertNotEqual(result.root, absolute.root)
        tracks = pd.DataFrame(rows)
        result.root.mkdir(parents=True, exist_ok=True)
        tracks.to_csv(result.tracks_path, index=False)
        for model in ("translation", "rigid", "affine"):
            options = dict(
                pipeline.get_registration_options(),
                window_size_px=128,
                max_shift_px=12,
                dna_mask_radius_px=12,
                transform_model=model,
            )
            with (
                self.subTest(model=model),
                mock.patch.object(
                    result,
                    "read_cell_stack",
                    side_effect=AssertionError("Do not reread a shared channel"),
                ),
                mock.patch.object(
                    pipeline, "get_registration_options", return_value=options
                ),
            ):
                relative, _, _ = pipeline.reregister_video(
                    result,
                    settings.acquisition(),
                    progress=lambda text: None,
                )
                motion = result.load_cell_motion()
                self.assertTrue(motion["registration_valid"].all())
                np.testing.assert_allclose(
                    motion["cell_dx_px"], np.arange(5) * 2, atol=0.5
                )
                np.testing.assert_allclose(
                    motion["cell_dy_px"], -np.arange(5), atol=0.5
                )
                np.testing.assert_allclose(
                    relative["x_rel_nm"], (96 + np.arange(5) * 3) * 100, atol=50
                )
                np.testing.assert_allclose(relative["z_rel_nm"], tracks["z"])
                self.assertTrue(motion["reference_shared_channel"].all())
                self.assertTrue(motion["dna_channel_score"].isna().all())
                self.assertTrue(motion["channel_disagreement_px"].isna().all())
                np.testing.assert_allclose(motion["cell_channel_weight"], 1.0)
                np.testing.assert_allclose(motion["dna_channel_weight"], 0.0)
                metadata = result.load_meta()["relative_motion"]
                self.assertEqual(
                    metadata["method"], f"fixed_reference_single_channel_masked_{model}"
                )
                self.assertTrue(metadata["reference_shared_channel"])
        self.assertTrue(result.relative_avg_msd_path.is_file())
        pd.testing.assert_frame_equal(absolute.load_tracks(), absolute_tracks)
        self.project.save()
        reopened = Project(self.project.root)
        self.assertEqual(reopened.videos[str(self.single)].cell_channel, 0)
        np.testing.assert_array_equal(
            reopened.result(self.single).read_cell_stack(),
            np.asarray(stack, dtype=np.float32),
        )

    def test_shared_reference_rejects_a_video_with_only_dna_spots_and_no_cell_texture(
        self,
    ):
        yy, xx = np.mgrid[:192, :192]
        stack, rows = [], []
        for frame in range(5):
            x, y = 96 + 5 * frame, 96 - frame
            stack.append(100 + 9000 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 4.5))
            rows.append(dict(frame=frame + 1, id=1, x=x * 100.0, y=y * 100.0, z=0.0))
        tifffile.imwrite(
            self.single,
            np.asarray(stack, dtype=np.float32),
            photometric="minisblack",
            metadata={"axes": "TYX"},
        )
        self.project.videos[str(self.single)].cell_channel = 0
        with self.assertRaisesRegex(ValueError, "insufficient contrast"):
            save_relative_analysis(
                self.result(),
                pd.DataFrame(rows),
                0.5,
                100.0,
                window_size_px=128,
                max_shift_px=12,
                dna_mask_radius_px=12,
                transform_model="translation",
            )
        for model in ("rigid", "affine"):
            with self.subTest(model=model):
                result = self.result()
                save_relative_analysis(
                    result,
                    pd.DataFrame(rows),
                    0.5,
                    100.0,
                    window_size_px=128,
                    max_shift_px=12,
                    dna_mask_radius_px=12,
                    transform_model=model,
                )
                motion = result.load_cell_motion().iloc[1:]
                self.assertFalse(motion["registration_valid"].any())
                self.assertTrue(motion["registration_score"].isna().all())

    def test_shared_reference_requires_masking_and_dual_roles_stay_distinct(self):
        self.project.videos[str(self.single)].cell_channel = 0
        with self.assertRaisesRegex(ValueError, "positive DNA masking radius"):
            save_relative_analysis(
                self.result(),
                pd.DataFrame([dict(frame=1, id=1, x=5000.0, y=6000.0, z=0.0)]),
                0.5,
                100.0,
                dna_mask_radius_px=0,
            )
        dual = self.project.videos[str(self.dual)]
        dual.cell_channel = dual.dna_channel
        with self.assertRaisesRegex(ValueError, "only single-channel"):
            dual.validate()
        with self.assertRaisesRegex(ValueError, "only single-channel"):
            self.result(self.dual)

    def test_duplicate_video_names_get_independent_outputs(self):
        second_folder = self.root / "other"
        second_folder.mkdir()
        second_path = second_folder / self.single.name
        second_path.write_bytes(self.single.read_bytes())
        settings = self.project.add_video(second_path)
        settings.pixel_size_nm = 100.0
        settings.frame_interval_s = 0.5
        settings.roles_confirmed = True
        self.assertNotEqual(self.result().root, self.result(second_path).root)
        self.tracks(self.result())
        self.tracks(self.result(second_path))
        for result, alpha in ((self.result(), 1.0), (self.result(second_path), 1.5)):
            metadata = result.load_meta()
            metadata.update(msd_alpha_mode="fixed", msd_fixed_alpha=alpha)
            result.save_meta(metadata)
        chart = self.chart([self.single, second_path])
        self.assertEqual(chart._records["bead_key"].nunique(), 4)
        self.assertEqual(chart._per_dna_fits["video"].nunique(), 2)
        averages, fits = report.summarize_msd(chart._records, 25.0)
        self.assertTrue((averages["n_videos"] == 2).all())
        self.assertTrue((fits["n_videos_total"] == 2).all())
        self.assertEqual(set(fits["alpha_mode"]), {"auto"})

    def test_plain_tiff_stack_and_ome_calibration_units(self):
        plain = self.single.parent / "plain.tif"
        tifffile.imwrite(plain, self.dna, photometric="minisblack")
        self.project.add_video(plain)
        np.testing.assert_array_equal(self.result(plain).read_stack(), self.dna)
        ome = self.single.parent / "units.ome.tif"
        tifffile.imwrite(
            ome,
            self.dna,
            ome=True,
            photometric="minisblack",
            metadata={
                "axes": "TYX",
                "PhysicalSizeX": 76.0,
                "PhysicalSizeXUnit": "nm",
                "TimeIncrement": 500.0,
                "TimeIncrementUnit": "ms",
            },
        )
        modality = detect_tiff_modality(ome)
        self.assertAlmostEqual(modality.pixel_size_nm, 76.0)
        self.assertAlmostEqual(modality.frame_interval_s, 0.5)
        unsupported = self.single.parent / "unsupported.ome.tif"
        tifffile.imwrite(
            unsupported,
            self.dna,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "TYX", "PhysicalSizeX": 76.0, "PhysicalSizeXUnit": "pm"},
        )
        with self.assertRaisesRegex(ValueError, "Unsupported pixel size unit"):
            detect_tiff_modality(unsupported)
        zstack = self.single.parent / "zstack.ome.tif"
        tifffile.imwrite(
            zstack,
            self.dna,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "ZYX"},
        )
        with self.assertRaises(ValueError):
            detect_tiff_modality(zstack)

    def test_local_roi_detection_finds_dim_spots_without_proposing_background_ridges(self):
        y, x = np.ogrid[:384, :512]
        rng = np.random.default_rng(42)
        background = (
            80
            + 0.5 * x
            + 0.04 * y
            + (2 + 5 * (x < 220)) * rng.standard_normal((16, 384, 512))
        )
        bright = 2500 * np.exp(-((y - 85) ** 2 + (x - 105) ** 2) / 72)
        dim = 24 * np.exp(-((y - 285) ** 2 + (x - 410) ** 2) / 72)
        stack = background + bright
        stack[8:] += dim
        path = self.single.parent / "contrasting_spots.tif"

        def write(frames):
            tifffile.imwrite(
                path,
                frames.astype(np.float32),
                metadata={"axes": "TYX"},
                photometric="minisblack",
            )

        write(stack)
        self.project.add_video(path)
        result = self.result(path)
        rois = pipeline.detect_rois(result)
        points = np.asarray(result.load_meta()["beads"])[:, :2]
        np.testing.assert_allclose(points, [[105, 85], [410, 285]], atol=2)
        self.assertEqual(len(rois), 2)
        for px, py in points:
            self.assertTrue(
                any(
                    roi.x0 + 30 <= px <= roi.x1 - 30
                    and roi.y0 + 30 <= py <= roi.y1 - 30
                    for roi in rois
                )
            )
        pipeline.detect_rois(result, cutoff=25)
        self.assertEqual(result.load_meta()["n_beads_detected"], 1)

        for frames in (background, np.full((2, 176, 176), 150)):
            write(frames)
            self.assertEqual(pipeline.detect_rois(result), [])
            self.assertEqual(result.load_meta()["beads"], [])

    def test_global_normalization_and_roi_frame_indexing(self):
        for path in (self.single, self.dual):
            result = self.result(path)
            acquisition = self.project.videos[str(path)].acquisition()
            pipeline.detect_rois(result, cutoff=4.25)
            saved_detection = result.load_meta()
            metadata = result.prepare_data_test(
                acquisition, rois_override=[Roi(0, 0, 0, 176, [])]
            )
            actual = sio.loadmat(result.data_test / "noise" / "im1.mat")["g"]
            expected = (self.dna[0, :176, :176] - self.dna.mean()) / self.dna.std()
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            indices = json.loads(result.roi_index_path.read_text())
            self.assertEqual(indices["1"]["frame"], 0)
            self.assertEqual(indices["16"]["frame"], 15)
            self.assertEqual(metadata["n_frames"], 16)
            self.assertEqual(metadata["roi_cutoff_rel"], 4.25)
            self.assertEqual(metadata["beads"], saved_detection["beads"])
            self.assertEqual(
                metadata["roi_detection_method"], saved_detection["roi_detection_method"]
            )
            self.assertEqual(
                metadata["cell_channel_index"], 0 if path == self.dual else None
            )

    def test_both_modalities_stage_only_the_selected_dna_channel(self):
        results = [self.result(self.single), self.result(self.dual)]
        for result in results:
            self.save_rois(result)
        destination = stage_targets(
            results, self.root / "targets", progress=lambda _message: None
        )
        paths = sorted(destination.glob("*.tif"))
        self.assertEqual(len(paths), 2)
        for path in paths:
            np.testing.assert_array_equal(
                tifffile.imread(path), self.dna[:, :176, :176]
            )
        manifest = json.loads((destination / "manifest.json").read_text())
        self.assertEqual(
            [entry["source"]["dna_channel_index"] for entry in manifest["staged_rois"]],
            [0, 1],
        )

    def test_dbscan_keeps_brightest_same_frame_detection(self):
        result = self.result()
        self.save_rois(result)
        rows = []
        for frame in range(1, 17):
            for start in (50, 120):
                rows.append(
                    dict(
                        index=frame,
                        x_nm=(start + frame * 0.01) * 100,
                        y_nm=6000.0,
                        z_nm=0.0,
                        intensity=10.0,
                    )
                )
        rows.append(dict(index=1, x_nm=5001.1, y_nm=6000, z_nm=0, intensity=20))
        tracks, _per_track, _average = _analysis.save_tracks_and_msd(
            result,
            pd.DataFrame(rows),
            self.project.videos[str(self.single)].acquisition(),
            {},
        )
        self.assertEqual(tracks["id"].nunique(), 2)
        self.assertEqual(len(tracks), 32)
        self.assertFalse(tracks.duplicated(["id", "frame"]).any())
        self.assertAlmostEqual(
            tracks[(tracks["id"] == 1) & (tracks["frame"] == 1)]["x"].iloc[0], 5001.1
        )
        with self.assertRaisesRegex(ValueError, "DBSCAN"):
            _analysis.save_tracks_and_msd(
                result,
                pd.DataFrame(rows),
                self.project.videos[str(self.single)].acquisition(),
                {"method": "sort"},
            )

    def test_empty_inference_is_an_explicit_zero_detection_result(self):
        result = self.result()
        self.save_rois(result)
        result.data_test.mkdir()
        result.roi_index_path.write_text(
            '{"1":{"frame":0,"roi_index":0,"x0":0,"y0":0,"size":176}}'
        )
        pd.DataFrame(columns=["frame", "x", "y", "z", "intensity"]).to_csv(
            result.raw_loc_path, index=False
        )
        detections = result.stitch_detections(100.0)
        self.assertTrue(detections.empty)
        tracks, _, _ = _analysis.save_tracks_and_msd(
            result, detections, self.project.videos[str(self.single)].acquisition(), {}
        )
        self.assertTrue(tracks.empty)
        self.assertEqual(list(tracks.columns), ["frame", "id", "x", "y", "z"])

    def test_inclusion_and_report_time_preserve_original_ids(self):
        result = self.result()
        tracks = self.tracks(result)
        result.save_ensemble_bead_ids({7})
        chart = self.chart()
        self.assertEqual(set(chart._records["bead_id"]), {7})
        self.assertEqual(set(chart._records["motion_type"]), {"absolute"})
        coordinates = report.coordinate_table(
            tracks[tracks["id"] == 7], None, frame_interval_s=0.5
        )
        self.assertEqual(set(coordinates["dna_id"]), {7})
        self.assertEqual(coordinates["time_s"].iloc[0], 0)
        self.assertEqual(coordinates["time_s"].iloc[-1], 7.5)
        self.assertTrue(coordinates["x_rel_nm"].isna().all())

    def test_absolute_msd_uses_the_full_video_after_review_and_on_legacy_reload(self):
        result = self.result()
        tracks = self.tracks(result).query("id == 2 and frame in [2, 4]").copy()
        tracks[["x", "y", "z"]] = [[2.0, 0.0, 0.0], [6.0, 0.0, 0.0]]
        acquisition = self.project.videos[str(self.single)].acquisition()
        with mock.patch.object(result, "read_stack", side_effect=AssertionError):
            reviewed, curves, _ = pipeline.save_cleaned_tracks(
                result, tracks, acquisition
            )
        self.assertEqual(reviewed.frame.tolist(), [2, 4])
        self.assertEqual(result.load_tracks().frame.tolist(), [2, 4])
        curve = curves[2]
        self.assertEqual(curve["lag_frames"].tolist(), list(range(1, 16)))
        self.assertEqual(curve["n_pairs"].tolist(), list(range(15, 0, -1)))
        self.assertAlmostEqual(curve["MSD"].iloc[0], 8 / 15)
        self.assertEqual(curve["MSD"].iloc[-1], 16.0)

        curve.drop(columns=["lag_frames", "n_pairs"]).iloc[:1].to_csv(
            result.msd_dir / "msd_track_2.csv", index=False
        )
        reloaded, _ = pipeline.load_msd(result, reviewed)
        pd.testing.assert_frame_equal(reloaded[2], curve)
        chart = self.chart()
        component = chart._records.query("axis == 'x'").sort_values("lag_frame")
        np.testing.assert_allclose(component["MSD"], curve["MSD"])
        self.assertEqual(component["n_pairs"].tolist(), list(range(15, 0, -1)))
        input_entry = chart._report_inputs[0]
        coordinates = report.coordinate_table(
            input_entry["msd_tracks"], None, acquisition.frame_interval_s
        )
        self.assertEqual(coordinates["time_s"].iloc[0], 0)
        self.assertEqual(coordinates.query("not msd_filled")["frame"].tolist(), [2, 4])

    def test_registration_covers_filled_frames_from_video_start(self):
        result = self.result(self.dual)
        tracks = self.tracks(result).query("id == 2 and frame in [2, 4]").copy()
        stack = np.repeat(self.dna[:1], 16, axis=0)
        with (
            mock.patch.object(result, "read_stack", return_value=stack),
            mock.patch.object(result, "read_cell_stack", return_value=stack),
        ):
            relative, curves, _ = save_relative_analysis(
                result,
                tracks,
                0.5,
                100.0,
                window_size_px=96,
                max_shift_px=12,
                transform_model="translation",
            )
        self.assertEqual(relative["frame"].tolist(), list(range(1, 17)))
        self.assertTrue(relative["registration_valid"].all())
        self.assertEqual(curves[2]["n_pairs"].tolist(), list(range(15, 0, -1)))
        motion = result.load_cell_motion()
        self.assertEqual(motion["frame"].iloc[0], 1)
        self.assertEqual(motion["cell_dx_nm"].iloc[0], 0.0)

    def test_pending_calibration_is_excluded_from_reports(self):
        result = self.result()
        self.tracks(result)
        metadata = result.load_meta()
        metadata["calibration_pending"] = True
        result.save_meta(metadata)
        chart = self.chart()
        self.assertTrue(chart._records.empty)
        self.assertIn("Calibration changed", chart._report_inputs[0]["status"])

    def test_msd_uses_equal_dna_weight_and_sample_uncertainty(self):
        result = self.result()
        self.tracks(result)
        chart = self.chart()
        averages, fits = report.summarize_msd(chart._records, 25.0)
        first = averages[(averages["axis"] == "x") & (averages["lag_frame"] == 1)].iloc[
            0
        ]
        self.assertAlmostEqual(first["MSD_mean_nm2"], 100.0, places=7)
        self.assertEqual(first["n_beads"], 2)
        self.assertAlmostEqual(first["MSD_sem_nm2"], first["MSD_std_nm2"] / np.sqrt(2))
        self.assertTrue((fits["fit_n_points"] == 4).all())

    def test_single_contributor_msd_curve_preserves_exact_statistics(self):
        records = pd.DataFrame(
            [
                dict(
                    tau_s=1.0,
                    lag_frame=2,
                    MSD=12.25,
                    bead_key="a",
                    video="v",
                    n_pairs=8,
                ),
                dict(
                    tau_s=0.5, lag_frame=1, MSD=3.5, bead_key="a", video="v", n_pairs=9
                ),
            ]
        )
        expected = pd.DataFrame(
            [
                dict(
                    lag_frame=1.0,
                    tau_s=0.5,
                    MSD_mean_nm2=3.5,
                    MSD_std_nm2=0.0,
                    n_beads=1,
                    n_videos=1,
                    n_displacement_pairs=9,
                ),
                dict(
                    lag_frame=2.0,
                    tau_s=1.0,
                    MSD_mean_nm2=12.25,
                    MSD_std_nm2=0.0,
                    n_beads=1,
                    n_videos=1,
                    n_displacement_pairs=8,
                ),
            ]
        )
        pd.testing.assert_frame_equal(
            report.EnsembleMSDWidget._average_curve(records), expected
        )
        records.loc[2] = dict(
            tau_s=np.nan, lag_frame=3, MSD=99.0, bead_key="a", video="v", n_pairs=1
        )
        pd.testing.assert_frame_equal(
            report.EnsembleMSDWidget._average_curve(records), expected
        )

    def test_report_dna_thumbnail_renders_only_local_pixels_at_original_coordinates(
        self,
    ):
        rgb = np.zeros((192, 192, 3), dtype=np.float32)
        rgb[..., 0] = np.arange(192, dtype=np.float32)[None, :] / 191
        points = pd.DataFrame([dict(id=7, x=12000, y=10000)])
        figures = []

        def capture(figure):
            figures.append(figure)
            return "embedded-image"

        with mock.patch("main_workbench.report._png", side_effect=capture):
            report._preview_image(rgb, points, 100, "Object 7", crop=True)
        figure = figures[0]
        self.addCleanup(figure.clear)
        axis = figure.axes[0]
        image = axis.images[0]
        self.assertEqual(image.get_array().shape, (99, 99, 3))
        self.assertEqual(tuple(image.get_extent()), (70.5, 169.5, 149.5, 50.5))
        np.testing.assert_array_equal(image.get_array(), rgb[51:150, 71:170])
        self.assertEqual(axis.get_xlim(), (72.0, 168.0))
        self.assertEqual(axis.get_ylim(), (148.0, 52.0))

    def test_training_targets_keep_subpixel_xyz_and_intensity(self):
        config = CheckpointConfig.from_checkpoint()
        options = model_options(config, torch.device("cpu"))
        labels = np.array([[[50.2, 60.3, 0.7, 800.0]]])
        target, offset = batch_xyz_to_boolean_grid_with_offsets(labels, options)
        self.assertEqual(tuple(target.shape), (60, 176, 176))
        self.assertEqual(tuple(offset.shape), (3, 176, 176))
        z = int(np.floor((0.7 - config.zmin) / options.pixel_size_axial))
        self.assertEqual(target[z, 60, 50], 800)
        np.testing.assert_allclose(
            offset[:, 60, 50].numpy(),
            [0.2, 0.3, (0.7 - config.zmin) / options.pixel_size_axial - z - 0.5],
            atol=1e-6,
        )

    def test_jump_detection_does_not_mutate_tracks_or_ids(self):
        result = self.result()
        tracks = self.tracks(result)
        before = tracks.copy(deep=True)
        outliers = detect_jump_outliers(tracks)
        self.assertIsInstance(outliers, list)
        pd.testing.assert_frame_equal(tracks, before)

    def test_gui_edits_and_repeated_isolated_export_during_playback(self):
        result = self.result()
        self.tracks(result)
        window = self.open_window()
        window._open_workspace(self.project)
        errors = []
        window._show_error = errors.append
        window.show()
        window.video_table.selectRow(0)
        self.wait_for_video(window)
        self.application.processEvents()
        self.assertIsNotNone(window.cur_vr)
        window.remove_points([(2, 3), (2, 4)])
        self.assertEqual(len(window.tracks), 30)
        self.assertEqual(len(window._removed_points), 2)
        window.undo_remove()
        self.assertEqual(len(window.tracks), 31)
        self.assertEqual(len(window._removed_points), 1)
        window.undo_remove()
        self.assertEqual(len(window.tracks), 32)
        window.video_widget.timer.start(15)
        for index in range(2):
            window.refresh_ensemble([str(self.single)])
            destination = self.root / f"report_{index}.html"
            window._export_snapshot("unused.html", destination)
            deadline = time.monotonic() + 120
            while window._job is not None and time.monotonic() < deadline:
                self.application.processEvents()
                time.sleep(0.005)
            self.assertIsNone(window._job)
            self.assertFalse(errors, errors)
            content = destination.read_text()
            tables = json.loads(
                re.search(
                    r'<script id="report-tables" type="application/json">(.*?)</script>',
                    content,
                    re.S,
                ).group(1)
            )
            fit_table = next(
                table for table in tables if table["title"] == "Ensemble fit summary"
            )
            fit_column = fit_table["columns"].index("Fit lag points")
            self.assertTrue(all(row[fit_column] == 4 for row in fit_table["rows"]))
            self.assertIn("Object 2 - coordinates and MSD", content)
            self.assertIn("Object 7 - coordinates and MSD", content)
            self.assertIn("Copy table (TSV)", content)
            self.assertNotIn("Save tracked CSV", content)
        self.assertTrue(window.video_widget.timer.isActive())

    def test_project_switch_clears_previous_results_and_settings(self):
        self.tracks(self.result())
        self.project.processing_options["min_samples"] = 9
        self.project.save()
        window = self.open_window()
        window._open_workspace(self.project)
        window.video_table.selectRow(0)
        self.wait_for_video(window)
        self.application.processEvents()
        self.assertFalse(window.tracks.empty)
        self.assertEqual(window._processing_options["min_samples"], 9)
        window.video_widget.timer.start(15)
        window._open_workspace(Project(self.root / "new-project"))
        self.assertTrue(window.tracks.empty)
        self.assertIsNone(window.video_widget.dna_stack)
        self.assertEqual(window.bead_list.count(), 0)
        self.assertEqual(window.ensemble_bead_list.count(), 0)
        self.assertTrue(window.ensemble._records.empty)
        self.assertFalse(window.video_widget.timer.isActive())
        self.assertEqual(window._processing_options["min_samples"], 5)

    def test_reopened_adaptive_run_requires_successful_completion(self):
        window = self.open_window()
        window._open_workspace(self.project)
        self.wait_for_video(window)
        run = self.project.root / "adaptation" / "test-run"
        model = run / "model"
        model.mkdir(parents=True)
        preview = run / "preview.png"
        image = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB32)
        image.fill(QtGui.QColor("red"))
        self.assertTrue(image.save(str(preview)))
        (run / "prepared.json").write_text(
            json.dumps({"preview": str(preview), "preset": "direct_gt"})
        )
        bundled = Path(CheckpointConfig.from_checkpoint().checkpoint_path)
        (model / "checkpoint.pt").write_bytes(bundled.read_bytes())
        manifest = json.loads(bundled.with_suffix(".json").read_text())
        manifest["training_complete"] = False
        sidecar = model / "checkpoint.json"
        sidecar.write_text(json.dumps(manifest))
        window._adaptive_prepared(run)
        self.assertIsNone(window._trained_checkpoint)
        self.assertFalse(hasattr(window, "use_trained_button"))
        self.assertFalse(window.train_button.isEnabled())
        self.assertIn("Incomplete", window.adaptive_status.text())
        manifest["training_complete"] = True
        sidecar.write_text(json.dumps(manifest))
        window._adaptive_prepared(run)
        self.assertIsNone(window._trained_checkpoint)
        manifest["optimizer_steps"] = 1
        sidecar.write_text(json.dumps(manifest))
        window._adaptive_prepared(run)
        self.assertEqual(window._trained_checkpoint, model / "checkpoint.pt")
        self.assertIn(str(model / "checkpoint.pt"), window._recent_models)
        self.assertFalse(window.train_button.isEnabled())

    def test_native_renderer_failure_preserves_previous_report(self):
        result = self.result()
        self.tracks(result)
        chart = self.chart()
        destination = self.root / "existing.html"
        destination.write_text("previous valid report")
        real_popen = subprocess.Popen
        crash = (
            "import os,resource,signal;"
            "resource.setrlimit(resource.RLIMIT_CORE,(0,0));"
            "os.kill(os.getpid(),signal.SIGSEGV)"
        )
        if os.name == "nt":
            crash = "import os; os._exit(139)"

        def crashing_child(_command, **kwargs):
            return real_popen([sys.executable, "-c", crash], **kwargs)

        with mock.patch.object(report.subprocess, "Popen", side_effect=crashing_child):
            with self.assertRaises(RuntimeError):
                report.export_html_report_subprocess(
                    str(destination), chart._report_inputs, chart._records, 25.0
                )
        self.assertEqual(destination.read_text(), "previous valid report")
        self.assertFalse(list(self.root.glob(".dna-report-*")))

    def test_data_folder_manages_settings_without_rewriting_tiffs(self):
        before = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (self.single, self.dual)
        }
        self.project = Project.from_data_folder(self.single.parent)
        self.assertEqual(self.project.root, self.single.parent / "_finelocnet_results")
        self.assertEqual(len(self.project.videos), 2)
        for settings in self.project.videos.values():
            settings.roles_confirmed = True
            settings.pixel_size_nm = 100.0
            settings.frame_interval_s = 0.5
        self.project.save()
        self.tracks(self.result())
        self.result().save_ensemble_bead_ids({7})
        reopened = Project.from_data_folder(self.single.parent)
        self.assertTrue(reopened.videos[str(self.single)].roles_confirmed)
        self.assertEqual(
            reopened.result(self.single).load_ensemble_bead_ids({2, 7}), {7}
        )
        manifest = json.loads((reopened.root / "workbench.json").read_text())
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(
            {item["path"] for item in manifest["videos"]},
            {self.single.name, self.dual.name},
        )
        for path, checksum in before.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), checksum)
        nested = reopened.root / "generated.tif"
        tifffile.imwrite(nested, self.dna, photometric="minisblack")
        self.assertEqual(len(Project.from_data_folder(self.single.parent).videos), 2)

    def test_moved_data_folder_keeps_results_and_local_model_paths(self):
        self.project = Project.from_data_folder(self.single.parent)
        for settings in self.project.videos.values():
            settings.roles_confirmed = True
            settings.pixel_size_nm = 100.0
            settings.frame_interval_s = 0.5
        self.project.save()
        original_tracks = self.tracks(self.result())
        local_model = self.project.root / "adaptation" / "run" / "model.pt"
        local_model.parent.mkdir(parents=True)
        local_model.write_bytes(b"model-location-test")
        self.project.model_path = str(local_model)
        self.project.save()
        moved = self.root / "moved"
        shutil.copytree(self.single.parent, moved)
        reopened = Project.from_data_folder(moved)
        pd.testing.assert_frame_equal(
            reopened.result(moved / self.single.name).load_tracks(), original_tracks
        )
        self.assertEqual(
            reopened.model_path, str(reopened.root / "adaptation" / "run" / "model.pt")
        )

    def test_data_folder_rejects_empty_inputs_and_preserves_unknown_output(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "No TIFF"):
            Project.from_data_folder(empty)
        self.assertFalse((empty / Project.OUTPUT_DIRECTORY).exists())
        output = self.single.parent / Project.OUTPUT_DIRECTORY
        output.mkdir()
        marker = output / "keep.txt"
        marker.write_text("existing content")
        with self.assertRaisesRegex(ValueError, "not overwritten"):
            Project.from_data_folder(self.single.parent)
        self.assertEqual(marker.read_text(), "existing content")

    def legacy_result(self, path=None):
        result = self.result(path)
        self.tracks(result)
        result.save_ensemble_bead_ids({7})
        source = (
            self.single.parent
            / "_locnet_results_v2"
            / f"{result.stem}__dna_ch{result.modality.dna_channel + 1}"
        )
        shutil.copytree(result.root, source)
        noise = source / "data_test" / "noise"
        noise.mkdir(parents=True)
        (noise / "im1.mat").write_bytes(
            b"legacy inference staging is not needed for review"
        )
        (source / "data_test" / "roi_index.json").write_text('{"1": {"frame": 0}}')
        (source / "cell_motion.csv").write_text(
            "frame,id,registration_valid\n1,7,True\n"
        )
        (source / "relative_tracks.csv").write_text(
            "frame,id,x_rel_nm,y_rel_nm,z_rel_nm,registration_valid\n1,7,10,20,30,True\n"
        )
        relative = source / "relative_msd"
        relative.mkdir()
        (relative / "relative_msd_average.csv").write_text("tau_s,MSDx\n0.5,20\n")
        return source

    def test_legacy_import_restores_results_into_existing_blank_workbench(self):
        Project.from_data_folder(self.single.parent)
        source = self.legacy_result(self.dual)
        before = {
            path: path.read_bytes() for path in source.rglob("*") if path.is_file()
        }
        reopened = Project.from_data_folder(self.single.parent)
        settings = reopened.videos[str(self.dual)]
        self.assertTrue(settings.roles_confirmed)
        self.assertEqual((settings.dna_channel, settings.cell_channel), (1, 0))
        self.assertEqual(
            (settings.pixel_size_nm, settings.frame_interval_s), (100.0, 0.5)
        )
        result = reopened.result(self.dual)
        self.assertTrue(result.has_tracks())
        pd.testing.assert_frame_equal(
            result.load_tracks(), self.result(self.dual).load_tracks()
        )
        self.assertEqual(result.load_ensemble_bead_ids({2, 7}), {7})
        self.assertEqual(
            result.load_meta()["rois"], self.result(self.dual).load_meta()["rois"]
        )
        for name in (
            "raw_loc.csv",
            "detections.csv",
            "tracks.csv",
            "cell_motion.csv",
            "relative_tracks.csv",
            "data_test/roi_index.json",
            "msd/msd_average.csv",
            "relative_msd/relative_msd_average.csv",
        ):
            if (source / name).is_file():
                self.assertEqual(
                    (result.root / name).read_bytes(), (source / name).read_bytes()
                )
        self.assertFalse((result.data_test / "noise").exists())
        self.assertEqual(reopened.imported_videos, [self.dual.name])
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
        result.save_ensemble_bead_ids({2})
        again = Project.from_data_folder(self.single.parent)
        self.assertEqual(again.imported_videos, [])
        self.assertEqual(again.result(self.dual).load_ensemble_bead_ids({2, 7}), {2})

    def test_legacy_import_is_portable_and_accepts_results_folder(self):
        source = self.legacy_result()
        metadata = json.loads((source / "meta.json").read_text())
        metadata["video"] = r"C:\old\data\single.tif"
        metadata.pop("frame_interval_s")
        metadata.update(frame_interval_seconds=8, frame_interval_frames=16)
        (source / "meta.json").write_text(json.dumps(metadata))
        moved = self.root / "moved-legacy-data"
        shutil.copytree(self.single.parent, moved)
        reopened = Project.from_data_folder(moved / "_locnet_results_v2")
        self.assertEqual(reopened.data_folder, moved)
        path = moved / self.single.name
        self.assertEqual(reopened.videos[str(path)].frame_interval_s, 0.5)
        self.assertEqual(reopened.result(path).load_meta()["video"], str(path))
        self.assertEqual(reopened.result(path).load_ensemble_bead_ids({2, 7}), {7})
        self.assertEqual(Project.from_data_folder(reopened.root).data_folder, moved)

    def test_legacy_import_rejects_bad_metadata_without_copying(self):
        source = self.legacy_result()
        metadata = json.loads((source / "meta.json").read_text())
        metadata["pixel_size_nm"] = -1
        (source / "meta.json").write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "positive pixel size"):
            Project.from_data_folder(self.single.parent)
        output = self.single.parent / "_finelocnet_results"
        self.assertFalse(list(output.glob("results/*/*/tracks.csv")))
        self.assertTrue((source / "tracks.csv").is_file())

    def test_legacy_import_copy_failure_is_atomic(self):
        source = self.legacy_result()
        with mock.patch(
            "main_workbench.project.shutil.copy2", side_effect=OSError("copy failed")
        ):
            with self.assertRaisesRegex(OSError, "copy failed"):
                Project.from_data_folder(self.single.parent)
        output = self.single.parent / "_finelocnet_results"
        self.assertFalse(list(output.rglob(".legacy-import-*")))
        self.assertFalse(list(output.glob("results/*/*/tracks.csv")))
        self.assertFalse(Project(output).videos[str(self.single)].roles_confirmed)
        self.assertTrue((source / "tracks.csv").is_file())
        self.assertTrue(
            Project.from_data_folder(self.single.parent)
            .result(self.single)
            .has_tracks()
        )

    def test_legacy_import_prefers_channel_results_over_stale_unqualified_folder(self):
        self.legacy_result()
        stale = self.single.parent / "_locnet_results_v2" / self.single.stem
        stale.mkdir()
        (stale / "meta.json").write_text("stale unrelated metadata")
        reopened = Project.from_data_folder(self.single.parent)
        self.assertTrue(reopened.result(self.single).has_tracks())
        self.assertEqual(
            reopened.result(self.single).load_ensemble_bead_ids({2, 7}), {7}
        )
        self.assertEqual((stale / "meta.json").read_text(), "stale unrelated metadata")

    def test_legacy_import_rejects_ambiguous_channel_results(self):
        source = self.legacy_result(self.dual)
        other = source.parent / f"{self.dual.stem}__dna_ch1"
        shutil.copytree(source, other)
        metadata = json.loads((other / "meta.json").read_text())
        metadata.update(dna_channel_index=0, cell_channel_index=1)
        (other / "meta.json").write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "multiple app_v2 channel results"):
            Project.from_data_folder(self.single.parent)
        self.assertFalse(
            list(
                (self.single.parent / "_finelocnet_results").glob(
                    "results/*/*/tracks.csv"
                )
            )
        )

    def test_gui_matches_app_v2_layout_and_auto_data_folder(self):
        window = self.open_window(self.single.parent)
        window.resize(1500, 900)
        window.show()
        self.application.processEvents()
        self.assertEqual(window.workspace_tabs.count(), 2)
        self.assertEqual(
            [window.workspace_tabs.tabText(i) for i in range(2)],
            ["Video review", "Ensemble report"],
        )
        self.assertEqual(window.review_splitter.count(), 2)
        self.assertIs(window.review_splitter.widget(0), window.video_widget)
        self.assertIs(window.review_splitter.widget(1), window.analysis_panel)
        self.assertEqual(window.mode_tabs.count(), 2)
        self.assertEqual(
            [window.mode_tabs.tabText(i) for i in range(2)], ["Inference", "Training"]
        )
        self.assertEqual(window.mode_tabs.currentIndex(), 0)
        self.assertTrue(window.training_workspace.isAncestorOf(window.train_button))
        self.assertFalse(window.inference_workspace.isAncestorOf(window.train_button))
        self.assertTrue(window.sidebar.isAncestorOf(window.localize_button))
        self.assertTrue(window.sidebar.isAncestorOf(window.video_table))
        self.assertFalse(window.tabs.isAncestorOf(window.video_widget))
        self.assertTrue(window.analysis_panel.isAncestorOf(window.bead_list))
        self.assertTrue(window.analysis_panel.isAncestorOf(window.ensemble_bead_list))
        self.assertTrue(window.tabs.isAncestorOf(window.msd_widget))
        self.assertIs(window.right_data_tabs.widget(0), window.bead_table)
        self.assertIs(window.right_data_tabs.widget(1), window.log_view)
        self.assertTrue(window.ensemble.isAncestorOf(window.ensemble.result_tabs))
        self.assertIs(
            window.report_table.selectionModel(), window.video_table.selectionModel()
        )
        self.assertTrue(window.video_widget.isVisible())
        self.assertTrue(
            window.msd_widget.isVisible() or window.trajectory_widget.isVisible()
        )
        self.assertGreaterEqual(window.sidebar.width(), 340)
        self.assertLessEqual(window.right_data_tabs.width(), 360)
        self.assertLessEqual(window.width(), 1600)
        scroll = window.inference_scroll
        self.assertLessEqual(
            scroll.widget().minimumSizeHint().width(), scroll.viewport().width()
        )
        self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
        self.assertEqual(window.project.data_folder, self.single.parent)
        self.assertIsNotNone(window.cur_vr)
        self.assertFalse(window.localize_button.isEnabled())
        window.workspace_tabs.setCurrentWidget(window.ensemble)
        self.application.processEvents()
        self.assertEqual(window.left_mode_stack.currentIndex(), 1)
        self.assertTrue(window.ensemble.result_tabs.isVisible())
        window.workspace_tabs.setCurrentWidget(window.video_review)
        self.assertEqual(window.left_mode_stack.currentIndex(), 0)

    def test_legacy_gui_loads_ids_calibration_and_shared_report_selection(self):
        self.legacy_result(self.dual)
        window = self.open_window(self.single.parent)
        self.assertFalse(window.tracks.empty)
        relative = pipeline.relative_tracks_for_msd(window.cur_vr, window.tracks)
        self.assertEqual(len(relative), 32)
        self.assertEqual(relative["registration_valid"].sum(), 1)
        self.assertEqual(relative["registration_missing"].sum(), 31)
        self.assertEqual(window.pixel_spin.value(), 100.0)
        self.assertEqual(window.interval_spin.value(), 0.5)
        self.assertEqual(window.video_widget._pixel_size_nm, 100.0)
        self.assertEqual(
            [
                window.bead_list.item(i).data(QtCore.Qt.UserRole)
                for i in range(window.bead_list.count())
            ],
            [2, 7],
        )
        self.assertEqual(window.cur_vr.load_ensemble_bead_ids({2, 7}), {7})
        window._set_dna_checks(False, False)
        self.assertEqual(window.selected_beads, set())
        self.assertEqual(window.cur_vr.load_ensemble_bead_ids({2, 7}), {7})
        window._set_dna_checks(False, True)
        window.select_all_tracked()
        self.assertEqual(window.selected_videos(), [str(self.dual)])
        window.workspace_tabs.setCurrentWidget(window.ensemble)
        self.assertEqual(window.ensemble._records["bead_key"].nunique(), 1)
        window.report_table.clearSelection()
        self.assertEqual(window.selected_videos(), [])
        self.assertTrue(window.ensemble._records.empty)

    def test_resized_review_canvases_keep_chart_labels_inside_the_canvas(self):
        self.tracks(self.result())
        window = self.open_window()
        window._open_workspace(self.project)
        self.wait_for_video(window)
        window.show()
        window.tabs.setCurrentWidget(window.msd_widget)
        for width, height in ((1500, 900), (1475, 768)):
            window.resize(width, height)
            self.application.processEvents()
            for widget in (window.video_widget, window.msd_widget):
                widget.canvas.draw()
                renderer = widget.canvas.get_renderer()
                for axis in widget.fig.axes:
                    bounds = axis.get_tightbbox(renderer)
                    self.assertGreaterEqual(bounds.x0, 0)
                    self.assertLessEqual(bounds.x1, widget.canvas.width())
                    self.assertGreaterEqual(bounds.y0, 0)
                    self.assertLessEqual(bounds.y1, widget.canvas.height())

    def test_plain_python_launcher_works_from_another_directory(self):
        application_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        result = subprocess.run(
            [
                sys.executable,
                str(application_root / "finelocnet_workbench.py"),
                "--diagnose",
            ],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        diagnostic = json.loads(result.stdout)
        self.assertEqual(diagnostic["application_root"], str(application_root))
        self.assertEqual(diagnostic["bundled_model"], "verified")

    def test_training_workspace_contains_its_preview_and_shared_log(self):
        window = self.open_window(self.single.parent)
        self.assertEqual(window.tabs.indexOf(window.training_preview_tab), -1)
        self.assertTrue(
            window.training_workspace.isAncestorOf(window.training_preview_tab)
        )
        self.assertEqual(
            window.training_log_view.toPlainText(), window.log_view.toPlainText()
        )
        self.assertIs(
            window.training_video_table.selectionModel(),
            window.video_table.selectionModel(),
        )
        window.log("shared training message")
        self.assertIn("shared training message", window.training_log_view.toPlainText())
        window.training_gpu_spin.setValue(1)
        self.assertEqual(window.gpu_spin.value(), 1)
        window.mode_tabs.setCurrentWidget(window.training_workspace)
        self.assertEqual(window.training_tabs.tabText(1), "Log")
        window.mode_tabs.setCurrentWidget(window.inference_workspace)
        self.assertEqual(window.workspace_tabs.tabText(0), "Video review")

    def test_training_log_follows_progress_without_interrupting_older_message_review(
        self,
    ):
        window = self.open_window(self.single.parent)
        window.show()
        window.mode_tabs.setCurrentWidget(window.training_workspace)
        window.training_tabs.setCurrentWidget(window.training_log_view)
        self.application.processEvents()
        for number in range(120):
            window.log(f"Training progress {number}")
        self.application.processEvents()
        scrollbar = window.training_log_view.verticalScrollBar()
        self.assertGreater(scrollbar.maximum(), 0)
        self.assertEqual(scrollbar.value(), scrollbar.maximum())
        scrollbar.setValue(0)
        window.log("Continue without moving the reader")
        self.application.processEvents()
        self.assertEqual(scrollbar.value(), 0)

    def test_preparation_opens_full_training_preview_and_model_returns_to_inference(
        self,
    ):
        from PyQt5 import QtGui

        window = self.open_window(self.single.parent)
        window.resize(1550, 980)
        window.show()
        self.application.processEvents()
        run = self.root / "prepared-run"
        run.mkdir()
        image = QtGui.QPixmap(1200, 800)
        image.fill(QtCore.Qt.white)
        image.save(str(run / "preview.png"))
        (run / "prepared.json").write_text(
            json.dumps({"preview": str(run / "preview.png"), "preset": "direct_gt"})
        )
        window._adaptive_prepared(run)
        self.application.processEvents()
        self.assertIs(window.mode_tabs.currentWidget(), window.training_workspace)
        self.assertIs(window.training_tabs.currentWidget(), window.training_preview_tab)
        self.assertGreater(window.adaptive_preview.pixmap().width(), 900)
        checkpoint = Path(CheckpointConfig.from_checkpoint().checkpoint_path)
        window._adaptive_trained(checkpoint)
        self.assertIs(window.mode_tabs.currentWidget(), window.training_workspace)
        self.assertEqual(window._model_config().checkpoint_path, str(checkpoint))
        self.assertIn(
            "Switch to the Inference tab", window.training_log_view.toPlainText()
        )

    def test_background_job_locks_both_workspaces_but_keeps_logs_available(self):
        import time

        window = self.open_window(self.single.parent)
        completed = []
        errors = mock.patch.object(window, "_show_error")
        reported_error = errors.start()
        self.addCleanup(errors.stop)
        window._start_job(
            "Checking shared job controls", lambda _log: "finished", completed.append
        )
        self.assertFalse(window.folder_controls.isEnabled())
        self.assertFalse(window.sidebar.isEnabled())
        self.assertFalse(window.training_sidebar.isEnabled())
        self.assertFalse(window.mode_tabs.tabBar().isEnabled())
        self.assertTrue(window.log_view.isEnabled())
        self.assertTrue(window.training_log_view.isEnabled())
        deadline = time.monotonic() + 3
        while window._job is not None and time.monotonic() < deadline:
            self.application.processEvents()
            time.sleep(0.01)
        self.assertEqual(completed, ["finished"])
        reported_error.assert_not_called()
        self.assertIsNone(window._job)
        self.assertTrue(window.folder_controls.isEnabled())
        self.assertTrue(window.training_sidebar.isEnabled())
        self.assertTrue(window.mode_tabs.tabBar().isEnabled())

    def registration_window(self):
        result = self.result(self.dual)
        tracks = self.tracks(result)
        relative = tracks.assign(
            x_abs_nm=tracks["x"],
            y_abs_nm=tracks["y"],
            z_abs_nm=tracks["z"],
            x_rel_nm=tracks["x"],
            y_rel_nm=tracks["y"],
            z_rel_nm=tracks["z"],
            registration_valid=True,
        )
        relative.to_csv(result.relative_tracks_path, index=False)
        motion = tracks[["frame", "id"]].assign(
            cell_dx_px=0.0,
            cell_dy_px=0.0,
            registration_valid=True,
            reference_frame=1,
            cell_channel_score=1.0,
            registration_score=1.0,
        )
        motion.to_csv(result.cell_motion_path, index=False)
        window = self.open_window()
        window._open_workspace(self.project)
        window.video_table.selectRow(1)
        self.wait_for_video(window)
        window.resize(1475, 900)
        window.show()
        self.application.processEvents()
        window.video_widget.registration_debug_button.setChecked(True)
        return window

    def test_clicked_dna_controls_registration_without_changing_visibility(self):
        window = self.registration_window()
        window.bead_list.setCurrentRow(1)
        self.application.processEvents()
        self.assertEqual(window.video_widget._active_registration_id(), 7)
        self.assertEqual(window.selected_beads, {2, 7})
        self.assertTrue(
            any(
                "Cell 7 " in item.get_text()
                for item in window.video_widget.ax_ovl.texts
            )
        )
        window._set_dna_checks(False, False)
        self.assertEqual(window.video_widget._active_registration_id(), 7)
        window.ensemble_bead_list.setCurrentRow(0)
        self.assertEqual(window.video_widget._active_registration_id(), 2)
        window.show_dna(7)
        self.assertEqual(window.video_widget._active_registration_id(), 7)
        self.assertEqual(window.selected_beads, {7})
        window.video_widget.cell_motion = window.video_widget.cell_motion[
            window.video_widget.cell_motion["id"] != 7
        ]
        self.assertIsNone(window.video_widget._active_registration_id())

    def test_recalculate_fills_gaps_without_inventing_cell_registration_for_new_frames(
        self,
    ):
        window = self.registration_window()
        result = window.cur_vr
        window.video_widget.registration_debug_button.setChecked(False)
        motion = result.load_cell_motion()
        motion = motion[
            ~((motion["id"] == 7) & motion["frame"].isin([1, 8, 16]))
        ].copy()
        motion["cell_dx_nm"] = 10.0
        motion["cell_dy_nm"] = 20.0
        motion.to_csv(result.cell_motion_path, index=False)
        saved_registration = result.cell_motion_path.read_bytes()
        window.tracks = window.tracks[
            ~((window.tracks["id"] == 7) & window.tracks["frame"].isin([1, 8, 16]))
        ].copy()
        window._removed_points = [{"id": 7, "frame": 8, "x": 1.0, "y": 2.0, "z": 3.0}]
        expected_relative = calculate_relative_tracks(window.tracks, motion)
        expected_curves = relative_msd_per_track(expected_relative, 0.5)
        original_ids = result.load_ensemble_bead_ids({2, 7})
        with mock.patch.object(window, "_confirm", return_value=True):
            window.interpolate_tracks()
        self.assertEqual(len(window.tracks), 32)
        for identifier, rows in window.tracks.groupby("id"):
            np.testing.assert_array_equal(rows["frame"], np.arange(1, 17))
        filled = window.tracks[window.tracks["id"] == 7].set_index("frame")
        self.assertAlmostEqual(
            filled.loc[8, "x"], (filled.loc[7, "x"] + filled.loc[9, "x"]) / 2
        )
        self.assertEqual(filled.loc[1, "x"], filled.loc[2, "x"])
        self.assertEqual(filled.loc[16, "x"], filled.loc[15, "x"])
        relative = result.load_relative_tracks()
        missing = relative["registration_missing"]
        self.assertEqual(set(relative.loc[missing, "frame"]), {1, 8, 16})
        self.assertFalse(relative.loc[missing, "registration_valid"].any())
        self.assertTrue(
            relative.loc[missing, ["x_rel_nm", "y_rel_nm"]].isna().all().all()
        )
        curves, _average = pipeline.load_relative_msd(result, relative)
        for identifier, expected in expected_curves.items():
            pd.testing.assert_frame_equal(
                curves[identifier], expected, check_exact=False, rtol=1e-12
            )
        self.assertEqual(saved_registration, result.cell_motion_path.read_bytes())
        self.assertEqual(original_ids, result.load_ensemble_bead_ids({2, 7}))
        self.assertEqual(window._removed_points, [])
        self.assertIn("3", window.log_view.toPlainText())
        self.assertIn("Re-register", window.log_view.toPlainText())
        coordinates = report.coordinate_table(window.tracks, relative, 0.5)
        flagged = coordinates[coordinates["registration_missing"]]
        self.assertEqual(len(flagged), 3)
        self.assertTrue(flagged[["x_rel_nm", "y_rel_nm"]].isna().all().all())
        self.assertFalse(flagged["registration_valid"].any())
        self.application.processEvents()

    def test_recalculate_repeatedly_when_one_object_has_no_saved_registration(self):
        window = self.registration_window()
        result = window.cur_vr
        motion = result.load_cell_motion()
        motion = motion[motion["id"] != 7]
        motion["cell_dx_nm"] = (motion["frame"] - 1) * 10.0
        motion["cell_dy_nm"] = (motion["frame"] - 1) * 5.0
        motion.to_csv(result.cell_motion_path, index=False)
        before = result.cell_motion_path.read_bytes()
        for _ in range(2):
            with mock.patch.object(window, "_confirm", return_value=True):
                window.interpolate_tracks()
            self.application.processEvents()
            relative = result.load_relative_tracks()
            missing = relative[relative["id"] == 7]
            self.assertEqual(len(missing), 16)
            self.assertTrue(missing["registration_missing"].all())
            self.assertFalse(missing["registration_valid"].any())
            self.assertTrue(missing[["x_rel_nm", "y_rel_nm"]].isna().all().all())
            curves, _average = pipeline.load_relative_msd(result, relative)
            self.assertEqual(set(curves), {2})
            self.assertEqual(
                result.load_meta()["relative_motion"]["n_unregistered_track_frames"], 16
            )
            self.assertEqual(result.cell_motion_path.read_bytes(), before)
        window.show_dna(7)
        window.video_widget.overlay_combo.setCurrentIndex(
            window.video_widget.overlay_combo.findData("relative")
        )
        window.video_widget.draw_frame()
        for collection in window.video_widget.ax_ovl.collections:
            self.assertTrue(np.isfinite(collection.get_offsets()).all())
        self.application.processEvents()

    def test_partial_saved_affine_registration_preserves_known_transforms_and_rejects_corrupt_motion(
        self,
    ):
        tracks = pd.DataFrame(
            {
                "frame": [1, 2, 3],
                "id": [7] * 3,
                "x": [100.0, 150.0, 200.0],
                "y": [300.0, 350.0, 400.0],
                "z": [10.0, 20.0, 30.0],
            }
        )
        motion = pd.DataFrame(
            {
                "frame": [1, 3],
                "id": [7, 7],
                "cell_dx_nm": [10.0, 10.0],
                "cell_dy_nm": [20.0, 20.0],
                "registration_valid": [True, False],
                "pixel_size_nm": [10.0, 10.0],
                "reference_patch_x0_px": [0.0, 0.0],
                "reference_patch_y0_px": [0.0, 0.0],
                "affine_m00": [2.0, 2.0],
                "affine_m01": [0.0, 0.0],
                "affine_m02": [1.0, 1.0],
                "affine_m10": [0.0, 0.0],
                "affine_m11": [1.0, 1.0],
                "affine_m12": [2.0, 2.0],
            }
        )
        before = motion.copy(deep=True)
        with self.assertRaisesRegex(ValueError, "does not cover"):
            calculate_relative_tracks(tracks, motion)
        relative = calculate_relative_tracks(tracks, motion, allow_partial=True)
        np.testing.assert_allclose(relative.loc[[0, 2], "x_rel_nm"], [45.0, 95.0])
        np.testing.assert_allclose(relative.loc[[0, 2], "y_rel_nm"], [280.0, 380.0])
        self.assertTrue(relative.loc[1, ["x_rel_nm", "y_rel_nm"]].isna().all())
        self.assertEqual(relative["registration_valid"].tolist(), [True, False, False])
        self.assertEqual(
            relative["registration_missing"].tolist(), [False, True, False]
        )
        self.assertEqual(relative_msd_per_track(relative, 3), {})
        pd.testing.assert_frame_equal(motion, before)
        motion.loc[0, "cell_dx_nm"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing displacements"):
            calculate_relative_tracks(tracks, motion, allow_partial=True)

    def test_recalculate_single_channel_and_remove_undo_reuse_saved_registration(self):
        result = self.result()
        tracks = self.tracks(result)
        gapped = tracks[tracks["frame"] != 8]
        output, _msd, _average = pipeline.save_cleaned_tracks(
            result,
            gapped,
            self.project.videos[str(self.single)].acquisition(),
            fill_tracks=True,
        )
        self.assertEqual(len(output), 32)
        self.assertFalse(result.cell_motion_path.exists())
        window = self.registration_window()
        result = window.cur_vr
        motion = result.load_cell_motion()
        motion["cell_dx_nm"] = 0.0
        motion["cell_dy_nm"] = 0.0
        motion.to_csv(result.cell_motion_path, index=False)
        before = result.cell_motion_path.read_bytes()
        original = window.tracks.copy(deep=True)
        window.remove_points([(7, 8)])
        self.assertEqual(len(window.tracks), 31)
        relative = result.load_relative_tracks()
        self.assertEqual(len(relative), 32)
        filled = relative.query("id == 7").set_index("frame")
        self.assertAlmostEqual(
            filled.loc[8, "x_rel_nm"],
            (filled.loc[7, "x_rel_nm"] + filled.loc[9, "x_rel_nm"]) / 2,
        )
        self.assertTrue(filled.loc[8, "registration_valid"])
        self.assertEqual(
            result.load_meta()["relative_motion"]["n_unregistered_track_frames"], 0
        )
        window.undo_remove()
        pd.testing.assert_frame_equal(window.tracks, original, check_exact=False)
        self.assertEqual(len(result.load_relative_tracks()), 32)
        self.assertEqual(result.cell_motion_path.read_bytes(), before)
        self.application.processEvents()

    def test_visible_object_names_and_report_headers_preserve_ids_without_rendering_images(
        self,
    ):
        window = self.xyz_review_window()
        self.assertEqual(
            [
                window.bead_list.item(row).text()
                for row in range(window.bead_list.count())
            ],
            ["Object 2", "Object 7"],
        )
        self.assertEqual(
            [
                window.ensemble_bead_list.item(row).text()
                for row in range(window.ensemble_bead_list.count())
            ],
            ["Object 2", "Object 7"],
        )
        self.assertIn("Object ROIs", window.video_widget.roi_controls.title())
        for line, identifier in window.xyz_widget._line_to_bead.items():
            self.assertEqual(line.get_label(), f"Object {identifier}")
        self.assertEqual(
            window.msd_widget.fit_table.horizontalHeaderItem(0).text(), "Object"
        )
        window.refresh_ensemble([str(self.single)])
        chart = window.ensemble
        self.assertEqual(chart.result_tabs.tabText(1), "Per-object fit summary")
        self.assertEqual(chart.result_tabs.tabText(3), "All per-object lag values")
        destination = self.root / "objects.html"
        preview = (
            ["placeholder", "placeholder"],
            {2: ["placeholder"], 7: ["placeholder"]},
            {
                "overview_dna_ids": [2, 7],
                "overview_frame": 1,
                "dna_first_frames": {2: 1, 7: 1},
            },
        )
        with (
            mock.patch.object(report, "_msd_image", return_value="placeholder"),
            mock.patch.object(report, "_trajectory_image", return_value="placeholder"),
            mock.patch.object(report, "_preview_images", return_value=preview),
        ):
            report.export_html_report(
                str(destination), chart._report_inputs, chart._records, 25
            )
        content = destination.read_text()
        self.assertIn("Object motion analysis report", content)
        self.assertIn("Object 2 - coordinates and MSD", content)
        self.assertIn("Object 7 - coordinates and MSD", content)
        self.assertIn("Object ID", content)
        self.assertIn("Included object IDs", content)
        self.assertNotIn("DNA 2", content)
        self.assertNotIn("DNA 7", content)
        self.assertEqual(
            set(report.coordinate_table(window.tracks, None, 0.5)["dna_id"]), {2, 7}
        )
        self.application.processEvents()

    def xyz_review_window(self):
        result = self.result()
        tracks = self.tracks(result)
        tracks.loc[tracks["id"] == 7, "y"] += 2000
        tracks.loc[tracks["id"] == 7, "z"] += 5000
        _analysis.save_cleaned_tracks(
            result, tracks, self.project.videos[str(result.video_path)].acquisition()
        )
        window = self.open_window()
        window._open_workspace(self.project)
        window.video_table.selectRow(0)
        self.wait_for_video(window)
        window.resize(1600, 1000)
        window.show()
        window.tabs.setCurrentWidget(window.xyz_widget)
        self.application.processEvents()
        self.assertEqual(set(window.tracks["id"]), {2, 7})
        return window

    def test_xyz_plot_clicks_jump_video_slider_and_linked_cursors_and_select_dna(self):
        from matplotlib.backend_bases import MouseEvent

        window = self.xyz_review_window()
        chart = window.xyz_widget
        for axis, component in zip(chart._axes, ("x", "y", "z")):
            with self.subTest(component=component):
                window._set_dna_checks(False, True)
                window.video_widget.set_current_frame(0, emit=True)
                chart.canvas.draw()
                point = window.tracks[
                    (window.tracks["id"] == 7) & (window.tracks["frame"] == 9)
                ].iloc[0]
                x, y = axis.transData.transform((9, point[component]))
                event = MouseEvent("button_press_event", chart.canvas, x, y, button=1)
                chart.canvas.callbacks.process("button_press_event", event)
                self.application.processEvents()
                self.assertEqual(window.video_widget.cur_frame, 8)
                self.assertEqual(window.video_widget.slider.value(), 8)
                self.assertEqual(chart._cur_frame, 8)
                self.assertEqual(window.trajectory_widget._cur_frame, 8)
                self.assertEqual(window.bead_table._cur_frame, 8)
                self.assertEqual(window.selected_beads, {7})
                self.assertEqual(window.video_widget.active_dna_id, 7)
                self.assertEqual(window.cur_vr.load_ensemble_bead_ids({2, 7}), {2, 7})
                for line, identifier in chart._line_to_bead.items():
                    self.assertEqual(
                        line.get_alpha(), 0.95 if identifier == 7 else 0.12
                    )

    def test_dna_lists_use_the_same_stable_colors_as_preview_and_xyz_lines(self):
        window = self.xyz_review_window()
        for dna_list in (window.bead_list, window.ensemble_bead_list):
            for row in range(dna_list.count()):
                item = dna_list.item(row)
                identifier = item.data(QtCore.Qt.UserRole)
                expected = QtGui.QColor.fromRgbF(*_widgets.bead_color(identifier)[:3])
                self.assertEqual(item.foreground().color(), expected)
        for line, identifier in window.xyz_widget._line_to_bead.items():
            np.testing.assert_array_equal(
                line.get_color(), _widgets.bead_color(identifier)
            )
        window._set_dna_checks(True, False)
        window.show_dna(7)
        for dna_list in (window.bead_list, window.ensemble_bead_list):
            for row in range(dna_list.count()):
                item = dna_list.item(row)
                expected = QtGui.QColor.fromRgbF(
                    *_widgets.bead_color(item.data(QtCore.Qt.UserRole))[:3]
                )
                self.assertEqual(item.foreground().color(), expected)

    def test_table_frame_pick_updates_all_linked_cursors(self):
        window = self.xyz_review_window()
        window.bead_table.framePicked.emit(11)
        self.assertEqual(window.video_widget.cur_frame, 11)
        self.assertEqual(window.video_widget.slider.value(), 11)
        self.assertEqual(window.xyz_widget._cur_frame, 11)
        self.assertEqual(window.trajectory_widget._cur_frame, 11)
        window.xyz_widget.framePicked.emit(999)
        self.assertEqual(window.video_widget.slider.value(), 15)
        self.assertEqual(window.xyz_widget._cur_frame, 15)
        window.xyz_widget.framePicked.emit(-1)
        self.assertEqual(window.video_widget.slider.value(), 0)
        self.assertEqual(window.xyz_widget._cur_frame, 0)

    def test_empty_xyz_plot_click_jumps_frame_without_changing_dna_selection(self):
        from matplotlib.backend_bases import MouseEvent

        window = self.xyz_review_window()
        window.show_dna(7)
        chart = window.xyz_widget
        chart.canvas.draw()
        axis = chart.ax_x
        x, y = axis.transData.transform((6, float(np.mean(axis.get_ylim()))))
        event = MouseEvent("button_press_event", chart.canvas, x, y, button=1)
        self.assertIs(event.inaxes, axis)
        self.assertFalse(
            any(
                line.contains(event)[0]
                for line in chart._line_to_bead
                if line.axes is axis
            )
        )
        chart.canvas.callbacks.process("button_press_event", event)
        self.assertEqual(window.video_widget.cur_frame, 5)
        self.assertEqual(window.video_widget.slider.value(), 5)
        self.assertEqual(chart._cur_frame, 5)
        self.assertEqual(window.selected_beads, {7})
        self.assertEqual(window.cur_vr.load_ensemble_bead_ids({2, 7}), {2, 7})

    def test_registration_previews_never_overlap_after_splitter_resizes(self):
        window = self.registration_window()
        for sizes in ([240, 600], [600, 240], [800, 220], [450, 450], [700, 220]):
            window.review_splitter.setSizes(sizes)
            self.application.processEvents()
            window.video_widget.canvas.draw()
            renderer = window.video_widget.canvas.get_renderer()
            left = window.video_widget.ax_raw.get_window_extent(renderer)
            right = window.video_widget.ax_ovl.get_window_extent(renderer)
            self.assertGreaterEqual(right.x0 - left.x1, 23.9)
            self.assertGreaterEqual(left.x0, 0)
            self.assertLessEqual(right.x1, window.video_widget.canvas.width())

    def test_last_and_recent_folders_are_restored_and_explicit_path_wins(self):
        window = self.open_window(self.single.parent)
        second = self.root / "another-data-folder"
        second.mkdir()
        shutil.copy2(self.single, second / self.single.name)
        window.open_data_folder(second)
        reopened = self.open_window()
        self.assertEqual(reopened.project.data_folder, second)
        self.assertEqual(reopened.mode_tabs.currentIndex(), 0)
        self.assertEqual(
            reopened._recent_folders, [str(second), str(self.single.parent)]
        )
        index = reopened.recent_folders_combo.findData(str(self.single.parent))
        reopened.open_recent_folder(index)
        self.assertEqual(reopened.project.data_folder, self.single.parent)
        self.assertEqual(
            reopened._recent_folders, [str(self.single.parent), str(second)]
        )
        explicit = self.open_window(second)
        self.assertEqual(explicit.project.data_folder, second)
        before = list(explicit._recent_folders)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            explicit.open_data_folder(self.root / "missing")
        self.assertEqual(explicit.project.data_folder, second)
        self.assertEqual(explicit._recent_folders, before)

    def test_missing_last_folder_and_corrupt_history_are_reported(self):
        missing = str(self.root / "missing")
        self.preferences.setValue("lastDataFolder", missing)
        self.preferences.setValue("recentDataFolders", [missing])
        errors = []
        with mock.patch.object(MainWindow, "_show_error", side_effect=errors.append):
            window = self.open_window()
        self.assertIsNone(window.project)
        self.assertEqual(len(errors), 1)
        self.assertIn("does not exist", errors[0])
        self.assertEqual(window._recent_folders, [missing])
        window.open_data_folder(self.single.parent)
        self.assertEqual(
            self.preferences.value("lastDataFolder"), str(self.single.parent)
        )
        self.preferences.setValue("recentDataFolders", 123)
        errors.clear()
        with mock.patch.object(MainWindow, "_show_error", side_effect=errors.append):
            invalid = self.open_window()
        self.assertIsNone(invalid.project)
        self.assertEqual(len(errors), 1)
        self.assertIn("invalid format", errors[0])

    def test_finelocnet_names_accept_legacy_checkpoint_configuration(self):
        from main_workbench.runtime.model import FineLocNet, LocNetSubPixel
        from main_workbench.runtime.postprocess import (
            FineLocNetPostprocess,
            PostprocessSubPixel,
        )

        configuration = CheckpointConfig.from_checkpoint()
        self.assertEqual(configuration.model_use, "FineLocNet")
        self.assertIs(FineLocNet, LocNetSubPixel)
        self.assertIs(FineLocNetPostprocess, PostprocessSubPixel)
        weights = Path(configuration.checkpoint_path)
        local = self.root / "legacy-model.pt"
        shutil.copy2(weights, local)
        manifest = json.loads(weights.with_suffix(".json").read_text())
        manifest["configuration"]["model_use"] = "LocNetSubPixel"
        local.with_suffix(".json").write_text(json.dumps(manifest))
        legacy = CheckpointConfig.from_checkpoint(local)
        self.assertEqual(legacy.model_use, "FineLocNet")
        self.assertEqual(legacy.to_dict()["model_use"], "FineLocNet")
        loaded = load_model(legacy, torch.device("cpu"))
        self.assertIsInstance(loaded, FineLocNet)
        self.assertEqual(len(loaded.state_dict()), 87)

    def original_checkpoint(self):
        configuration = CheckpointConfig.from_checkpoint()
        weights = torch.load(
            configuration.checkpoint_path, map_location="cpu", weights_only=True
        )
        folder = self.root / "original-training-run"
        folder.mkdir()
        checkpoint = folder / "ckpt_best_loss"
        setup = configuration.to_dict()
        setup.update(
            model_use="LocNetSubPixel",
            postpro=False,
            postpro_thresh=20,
            postpro_radius=1,
            checkpoint_path=None,
            batch_size=48,
            partition={"train": [2, 3], "valid": [1]},
        )
        (folder / "setup_params.json").write_text(json.dumps(setup))
        payload = {
            "epoch": np.int64(198),
            "model": {"module." + key: value for key, value in weights.items()},
            "optimizer": {"state": {}, "param_groups": []},
            "validation_loss": np.float64(0.01),
        }
        torch.save(payload, checkpoint)
        return checkpoint, weights, payload

    def test_original_checkpoint_reads_training_setup_without_changing_weights(self):
        path, expected, _payload = self.original_checkpoint()
        originals = {file: file.read_bytes() for file in path.parent.iterdir()}
        config = CheckpointConfig.from_checkpoint(path)
        self.assertEqual(config.model_use, "FineLocNet")
        self.assertTrue(config.postpro)
        self.assertEqual(config.postpro_thresh, 0)
        self.assertEqual(config.postpro_radius, 6)
        before_globals = list(torch.serialization.get_safe_globals())
        model = load_model(config, torch.device("cpu"))
        self.assertEqual(torch.serialization.get_safe_globals(), before_globals)
        self.assertEqual(len(model.state_dict()), 87)
        for key, value in expected.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        self.assertEqual(
            originals, {file: file.read_bytes() for file in path.parent.iterdir()}
        )
        with torch.serialization.safe_globals([np.dtype]):
            before_globals = list(torch.serialization.get_safe_globals())
            load_model(config, torch.device("cpu"))
            self.assertEqual(torch.serialization.get_safe_globals(), before_globals)

    def test_original_checkpoint_requires_complete_compatible_setup(self):
        path, _weights, _payload = self.original_checkpoint()
        setup_path = path.parent / "setup_params.json"
        setup = json.loads(setup_path.read_text())
        del setup["H"]
        setup_path.write_text(json.dumps(setup))
        with self.assertRaisesRegex(ValueError, "missing model settings"):
            CheckpointConfig.from_checkpoint(path)
        setup.update(H=176, D=59)
        setup_path.write_text(json.dumps(setup))
        with self.assertRaisesRegex(ValueError, "D=60"):
            CheckpointConfig.from_checkpoint(path)
        setup_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "setup_params.json"):
            CheckpointConfig.from_checkpoint(path)

    def test_checkpoint_specific_json_takes_precedence_and_checks_digest(self):
        path, _weights, _payload = self.original_checkpoint()
        config = CheckpointConfig.from_checkpoint().to_dict()
        del config["checkpoint_path"]
        config["postpro_radius"] = 4
        sidecar = path.with_suffix(".json")
        sidecar.write_text(
            json.dumps(
                {
                    "configuration": config,
                    "weight_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        )
        self.assertEqual(CheckpointConfig.from_checkpoint(path).postpro_radius, 4)
        manifest = json.loads(sidecar.read_text())
        manifest["weight_sha256"] = "0" * 64
        sidecar.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "checksum"):
            CheckpointConfig.from_checkpoint(path)

    def test_original_checkpoint_rejects_unknown_objects_and_invalid_model_states(self):
        path, _weights, payload = self.original_checkpoint()
        payload["unexpected"] = Path("not-tensor-metadata")
        torch.save(payload, path)
        before_globals = list(torch.serialization.get_safe_globals())
        with self.assertRaisesRegex(ValueError, "unsupported Python objects"):
            load_model(CheckpointConfig.from_checkpoint(path), torch.device("cpu"))
        self.assertEqual(torch.serialization.get_safe_globals(), before_globals)
        del payload["unexpected"]
        first = next(key for key, value in payload["model"].items() if value.ndim > 1)
        payload["model"][first] = torch.zeros(payload["model"][first].numel() + 1)
        torch.save(payload, path)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            load_model(CheckpointConfig.from_checkpoint(path), torch.device("cpu"))
        payload["model"][first[7:]] = payload["model"].pop(first)
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "Inconsistent distributed prefixes"):
            load_model(CheckpointConfig.from_checkpoint(path), torch.device("cpu"))

    def test_browse_original_checkpoint_registers_distinct_run_and_restores_recent_entry(
        self,
    ):
        path, _weights, _payload = self.original_checkpoint()
        window = self.open_window()
        with mock.patch.object(
            QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")
        ) as browse:
            window.choose_model()
        self.assertIn("ckpt_*", browse.call_args.args[3])
        self.assertIn("*.pth", browse.call_args.args[3])
        index = window.model_combo.findData(str(path))
        self.assertGreaterEqual(index, 0)
        self.assertIn(path.parent.name, window.model_combo.itemText(index))
        self.assertEqual(window._model_config().checkpoint_path, str(path))
        self.assertIn(str(path), window._recent_models)
        reopened = self.open_window()
        reopened.select_model_entry(reopened.model_combo.findData(str(path)))
        self.assertEqual(reopened._model_config().checkpoint_path, str(path))

    def test_modern_checkpoint_extensions_keep_json_and_tensor_only_loading(self):
        bundled = Path(CheckpointConfig.from_checkpoint().checkpoint_path)
        for suffix in (".pt", ".pth", ".ckpt"):
            with self.subTest(suffix=suffix):
                path = self.root / ("modern-model" + suffix)
                shutil.copy2(bundled, path)
                shutil.copy2(bundled.with_suffix(".json"), path.with_suffix(".json"))
                model = load_model(
                    CheckpointConfig.from_checkpoint(path), torch.device("cpu")
                )
                self.assertEqual(len(model.state_dict()), 87)


if __name__ == "__main__":
    unittest.main()
