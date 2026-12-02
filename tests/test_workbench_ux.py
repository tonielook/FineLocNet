import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile
from PyQt5 import QtCore, QtWidgets

from main_workbench.adaptation import (
    PREVIEW_EXAMPLES,
    complete_preparation,
    prepare_data,
    prepare_in_subprocess,
    train_prepared,
)
from main_workbench.app import MainWindow
from main_workbench.inference import BUNDLED_CHECKPOINT
from main_workbench.noise import (
    NoiseOptions,
    _add_matched_noise,
    _crop_snr_stats,
    _select_snr_reference,
    _select_target_gallery_examples,
    prepare_noised_dataset,
    profile_target_noise,
    select_gt_preview,
)
from main_workbench.runtime.runner import train
from main_workbench.storage import Acquisition, VideoResult
from main_workbench.roi import Roi, detect_beads_smap
from main_workbench.viewer import RegistrationSettingsDialog
from main_workbench import modality, pipeline
from main_workbench.project import Project
from main_workbench.view_data import VideoReader


class WorkbenchUXTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            []
        )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = QtCore.QSettings(
            str(self.root / "prefs.ini"), QtCore.QSettings.IniFormat
        )
        self.window = MainWindow(settings=self.settings)
        self.addCleanup(self.close_window, self.window)

    def wait_for_video(self, window=None):
        window = self.window if window is None else window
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

    def gt_dataset(self):
        source = self.root / "gt"
        yy, xx = np.ogrid[:176, :176]
        image = 4 * np.exp(
            -((xx - 87.5) ** 2 + (yy - 87.5) ** 2) / 200
        ) + np.random.RandomState(4).normal(0, 0.1, (176, 176))
        for split in ("data_train", "data_test"):
            for folder in ("clean", "noise"):
                (source / split / folder).mkdir(parents=True)
            for identifier in (1, 2):
                sio.savemat(
                    source / split / "clean" / f"im{identifier}.mat", {"I0": image}
                )
                sio.savemat(
                    source / split / "noise" / f"im{identifier}.mat", {"g": image}
                )
            (source / split / "label.txt").write_text(
                "1 87.5 87.5 0 10\n2 87.5 87.5 0 10\n"
            )
        return source

    def target(self):
        folder = self.root / "videos"
        folder.mkdir()
        tifffile.imwrite(
            folder / "target.tif",
            np.random.RandomState(1).uniform(1, 5, (4, 192, 192)).astype(np.float32),
            metadata={"axes": "TYX"},
        )
        self.window.open_data_folder(folder)
        self.wait_for_video()
        return self.window.cur_vr

    def switching_videos(self):
        folder = self.root / "switching"
        folder.mkdir()
        for index, name in enumerate(("a.tif", "b.tif", "c.tif"), start=1):
            tifffile.imwrite(
                folder / name,
                np.full((3, 192, 192), index * 100, dtype=np.uint16),
                metadata={"axes": "TYX"},
                photometric="minisblack",
                compression="deflate",
            )
        self.window.open_data_folder(folder)
        self.wait_for_video()
        return folder

    def test_video_switch_is_responsive_and_discards_obsolete_successes_and_errors(self):
        self.switching_videos()
        for obsolete_fails in (False, True):
            with self.subTest(obsolete_fails=obsolete_fails):
                self.window.video_table.selectRow(0)
                self.wait_for_video()
                entered, release = threading.Event(), threading.Event()
                self.addCleanup(release.set)
                read = self.window._video_reader.read

                def slow_read(result, progress, cancelled):
                    if result.video_path.name == "b.tif":
                        entered.set()
                        if not release.wait(3):
                            raise RuntimeError("Test reader was not released")
                        if obsolete_fails:
                            raise OSError("Obsolete video read failed")
                        return read(result, progress, lambda: False)
                    return read(result, progress, cancelled)

                beats = []
                heartbeat = QtCore.QTimer()
                heartbeat.setInterval(5)
                heartbeat.timeout.connect(lambda: beats.append(True))
                with (
                    mock.patch.object(
                        self.window._video_reader, "read", side_effect=slow_read
                    ),
                    mock.patch.object(self.window, "_show_error") as errors,
                    mock.patch.object(
                        self.window, "_apply_video", wraps=self.window._apply_video
                    ) as applied,
                ):
                    try:
                        started = time.monotonic()
                        self.window.video_table.selectRow(1)
                        self.assertLess(time.monotonic() - started, 0.2)
                        deadline = time.monotonic() + 2
                        while not entered.is_set() and time.monotonic() < deadline:
                            self.application.processEvents()
                            time.sleep(0.005)
                        self.assertTrue(entered.is_set())
                        heartbeat.start()
                        self.window.video_table.selectRow(2)
                        self.assertFalse(self.window.video_widget.isEnabled())
                        self.assertFalse(self.window.setup_group.isEnabled())
                        with self.assertRaisesRegex(ValueError, "finish loading"):
                            self.window._require_current()
                        deadline = time.monotonic() + 0.12
                        while time.monotonic() < deadline:
                            self.application.processEvents()
                            time.sleep(0.005)
                        self.assertGreaterEqual(len(beats), 5)
                    finally:
                        heartbeat.stop()
                        release.set()
                    self.wait_for_video()
                    errors.assert_not_called()
                    applied.assert_called_once()
                    self.assertEqual(self.window.cur_vr.video_path.name, "c.tif")
                    np.testing.assert_array_equal(self.window.video_widget.stack, 300)
                    self.assertTrue(self.window.video_widget.isEnabled())
                    self.assertTrue(self.window.setup_group.isEnabled())

    def test_failed_video_load_clears_previous_results_and_reports_the_error(self):
        self.switching_videos()
        with (
            mock.patch.object(
                self.window._video_reader, "read", side_effect=OSError("Cannot read TIFF")
            ),
            mock.patch.object(self.window, "_show_error") as errors,
        ):
            self.window.video_table.selectRow(1)
            self.wait_for_video()
        self.assertIn("Cannot read TIFF", errors.call_args.args[0])
        self.assertIsNone(self.window.cur_vr)
        self.assertIsNone(self.window.video_widget.stack)
        self.assertTrue(self.window.tracks.empty)
        self.assertFalse(self.window.export_video_button.isEnabled())

    def test_closing_during_video_load_waits_for_the_reader(self):
        self.switching_videos()
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        read = self.window._video_reader.read

        def slow_read(result, progress, cancelled):
            entered.set()
            if not release.wait(3):
                raise RuntimeError("Test reader was not released")
            return read(result, progress, cancelled)

        with mock.patch.object(self.window._video_reader, "read", side_effect=slow_read):
            try:
                self.window.video_table.selectRow(1)
                deadline = time.monotonic() + 2
                while not entered.is_set() and time.monotonic() < deadline:
                    self.application.processEvents()
                    time.sleep(0.005)
                self.assertTrue(entered.is_set())
                self.assertFalse(self.window.close())
                self.assertTrue(self.window._closing)
                self.assertIsNotNone(self.window._video_worker)
            finally:
                release.set()
            self.wait_for_video()
            self.application.processEvents()
        self.assertTrue(self.window.video_widget._shutting_down)

    def test_video_cache_refreshes_source_roles_and_results_and_bounds_memory(self):
        folder = self.switching_videos()
        project = self.window.project
        result = project.result(folder / "a.tif")
        reader = VideoReader()

        def load(result):
            return reader.read(result, lambda text: None, lambda: False)

        with mock.patch.object(modality, "_open_array", wraps=modality._open_array) as opened:
            first = load(result)
            metadata = result.load_meta()
            metadata["msd_fixed_alpha"] = 0.75
            result.save_meta(metadata)
            refreshed = load(result)
            self.assertIs(refreshed.stack, first.stack)
            self.assertEqual(refreshed.metadata["msd_fixed_alpha"], 0.75)
            self.assertEqual(opened.call_count, 1)
            tifffile.imwrite(
                result.video_path, np.full((3, 192, 192), 42, dtype=np.uint16),
                metadata={"axes": "TYX"}, photometric="minisblack", compression="deflate",
            )
            np.testing.assert_array_equal(load(result).stack, 42)
            self.assertEqual(opened.call_count, 2)
            project.videos[str(result.video_path)].cell_channel = 0
            shared = project.result(result.video_path)
            data = load(shared)
            self.assertIs(data.stack, data.cell_stack)
            self.assertEqual(opened.call_count, 3)
            load(project.result(folder / "b.tif"))
            load(project.result(folder / "c.tif"))
            load(shared)
            self.assertEqual(opened.call_count, 6)
            reader = VideoReader(max_cache_bytes=1)
            load(shared)
            load(shared)
            self.assertEqual(opened.call_count, 8)

    def test_dual_channel_preview_decodes_once_and_reuses_prepared_limits(self):
        folder = self.root / "dual-preview"
        folder.mkdir()
        path = folder / "dual.tif"
        stack = np.stack(
            [np.full((3, 192, 192), value, dtype=np.uint16) for value in (20, 200)],
            axis=1,
        )
        tifffile.imwrite(
            path, stack, metadata={"axes": "TCYX"},
            photometric="minisblack", compression="deflate",
        )
        project = Project(self.root / "results")
        project.add_video(path)
        with (
            mock.patch.object(modality, "_open_array", wraps=modality._open_array) as opened,
            mock.patch.object(
                self.window.video_widget, "_display_frame",
                wraps=self.window.video_widget._display_frame,
            ) as displayed,
            mock.patch.object(
                self.window.video_widget, "_sample_limits",
                side_effect=AssertionError("Contrast sampling ran on the GUI thread"),
            ),
        ):
            self.window._open_workspace(project)
            self.wait_for_video()
            self.window.video_table.setCurrentCell(0, 1)
            self.wait_for_video()
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(displayed.call_count, 1)
        np.testing.assert_array_equal(self.window.video_widget.dna_stack, 200)
        np.testing.assert_array_equal(self.window.video_widget.cell_stack, 20)

    def test_roi_gamma_adjusts_both_previews_without_changing_results_and_resets(self):
        folder = self.root / "contrast"
        folder.mkdir()
        frame = np.broadcast_to(np.arange(192, dtype=np.uint16), (192, 192))
        stack = np.broadcast_to(np.stack((2 * frame, frame)), (3, 2, 192, 192))
        tifffile.imwrite(
            folder / "contrast.tif",
            stack,
            metadata={"axes": "TCYX"},
            photometric="minisblack",
        )
        shutil.copyfile(folder / "contrast.tif", folder / "second.tif")
        self.window.open_data_folder(folder)
        self.wait_for_video()
        self.window.resize(1440, 900)
        self.window.show()
        viewer = self.window.video_widget
        merged = viewer.channel_combo.findData("merged")
        viewer.channel_combo.setCurrentIndex(merged)
        original = np.array(viewer.ax_raw.images[0].get_array())
        metadata = self.window.cur_vr.load_meta()
        self.application.processEvents()
        self.assertTrue(self.window.gamma_reset_button.isVisible())
        self.window.gamma_slider.setValue(20)
        self.assertEqual(self.window.gamma_value.text(), "2.0")
        adjusted = np.array(viewer.ax_raw.images[0].get_array())
        self.assertGreater(adjusted[50, 55, 0], original[50, 55, 0])
        self.assertGreater(adjusted[50, 55, 1], original[50, 55, 1])
        np.testing.assert_array_equal(adjusted, viewer.ax_ovl.images[0].get_array())

        self.window.load_row(0)
        self.wait_for_video()
        viewer.channel_combo.setCurrentIndex(merged)
        np.testing.assert_array_equal(adjusted, viewer.ax_raw.images[0].get_array())
        self.assertEqual(self.window.cur_vr.load_meta(), metadata)
        np.testing.assert_array_equal(viewer.dna_stack, stack[:, 1])
        self.window.gamma_reset_button.click()
        self.assertEqual(self.window.gamma_value.text(), "1.0")
        np.testing.assert_array_equal(original, viewer.ax_raw.images[0].get_array())
        np.testing.assert_array_equal(original, viewer.ax_ovl.images[0].get_array())
        self.window.gamma_slider.setValue(20)
        self.window.video_table.selectRow(1)
        self.wait_for_video()
        self.assertEqual(self.window.gamma_value.text(), "1.0")

    def model_copy(self, name="other-model"):
        path = self.root / f"{name}.pt"
        shutil.copy2(BUNDLED_CHECKPOINT, path)
        shutil.copy2(BUNDLED_CHECKPOINT.with_suffix(".json"), path.with_suffix(".json"))
        return path

    def completed_training_worker(self, arguments, **kwargs):
        output = Path(arguments[arguments.index("--output") + 1])
        output.mkdir(parents=True)
        shutil.copy2(BUNDLED_CHECKPOINT, output / "ckpt_best_loss")
        metadata = json.loads(BUNDLED_CHECKPOINT.with_suffix(".json").read_text())
        metadata.update(
            training_complete=True, evaluation_complete=True, optimizer_steps=1
        )
        (output / "ckpt_best_loss.json").write_text(json.dumps(metadata))

    def detected_snr_slider(self, snr=6.5, options=None):
        self.window.preset_combo.setCurrentIndex(
            self.window.preset_combo.findData("bead_noise")
        )
        if options is not None:
            self.window._noise_options = options
        self.window._detected_noise_snr = snr
        self.window._sync_noise_slider()
        self.window._update_enabled()

    def test_snr_slider_is_adaptive_only_and_requires_a_detected_reference(self):
        self.assertTrue(self.window.adaptive_noise_group.isHidden())
        self.window.preset_combo.setCurrentIndex(
            self.window.preset_combo.findData("bead_noise")
        )
        self.assertFalse(self.window.adaptive_noise_group.isHidden())
        self.assertFalse(self.window.noise_snr_slider.isEnabled())
        self.assertFalse(self.window.match_detected_button.isEnabled())
        with self.assertRaisesRegex(ValueError, "detect the target SNR first"):
            self.window._noise_slider_changed(0)
        self.detected_snr_slider()
        self.assertTrue(self.window.noise_snr_slider.isEnabled())
        self.assertEqual(self.window.noise_snr_slider.value(), 0)
        self.assertIn("Detected SNR: 6.500", self.window.noise_snr_label.text())
        self.assertIn("Target SNR: 6.500", self.window.noise_snr_label.text())
        self.assertIn("SNR 3.250", self.window.noise_more_label.text())
        self.window.preset_combo.setCurrentIndex(0)
        self.assertTrue(self.window.adaptive_noise_group.isHidden())
        self.assertIsNone(self.window._detected_noise_snr)
        self.application.processEvents()

    def test_snr_slider_targets_detected_lower_higher_and_zero_added_noise(self):
        self.detected_snr_slider()
        yy, xx = np.ogrid[:176, :176]
        image = 4 * np.exp(
            -((xx - 87.5) ** 2 + (yy - 87.5) ** 2) / 200
        ) + np.random.RandomState(4).normal(0, 0.1, (176, 176))
        with mock.patch.object(self.window, "_start_job") as start_job:
            added_noise = []
            for position, scale, target in (
                (-1000, 0.0, None),
                (-800, 0.2, 32.5),
                (-350, 0.65, 10.0),
                (0, 1.0, 6.5),
                (300, 1.3, 5.0),
                (1000, 2.0, 3.25),
            ):
                with self.subTest(position=position):
                    self.window.noise_snr_slider.setValue(position)
                    options = self.window._noise_options
                    self.assertAlmostEqual(options.noise_scale, scale)
                    self.assertEqual(options.target_snr, 0)
                    noisy, stats = _add_matched_noise(
                        image,
                        0.1,
                        np.random.RandomState(0),
                        noise_scale=options.noise_scale,
                        target_snr=6.5,
                        target_bg_median=3.0,
                        options=options,
                    )
                    added_noise.append(stats["actual_sigma"])
                    self.assertFalse(self.window.train_button.isEnabled())
                    self.assertIsNone(self.window._prepared_run)
                    self.assertEqual(self.window._detected_noise_snr, 6.5)
                    if target is not None:
                        self.assertAlmostEqual(stats["target_snr"], target)
                        self.assertIn(
                            f"Target SNR: {target:.3f}",
                            self.window.noise_snr_label.text(),
                        )
                        if stats["snr_before"] > target:
                            self.assertLess(
                                abs(stats["snr_after_scale"] - target), 0.002
                            )
                            self.assertGreater(stats["actual_sigma"], 0)
                        else:
                            self.assertEqual(stats["actual_sigma"], 0)
                            self.assertAlmostEqual(
                                stats["snr_after_scale"], stats["snr_before"]
                            )
                    else:
                        self.assertIn(
                            "No added Gaussian noise",
                            self.window.noise_snr_label.text(),
                        )
                        self.assertEqual(stats["actual_sigma"], 0)
                        np.testing.assert_allclose(
                            noisy - image, stats["bg_offset"], atol=1e-14
                        )
            self.assertTrue(np.all(np.diff(added_noise) >= 0))
            start_job.assert_not_called()
        self.window.match_detected_button.click()
        self.assertEqual(self.window.noise_snr_slider.value(), 0)
        self.assertEqual(self.window._noise_options.noise_scale, 1)
        self.application.processEvents()

    def test_snr_slider_visual_and_keyboard_direction_increase_noise_to_the_right(self):
        self.detected_snr_slider()
        slider = self.window.noise_snr_slider
        option = QtWidgets.QStyleOptionSlider()
        slider.initStyleOption(option)
        for value, expected_position in (
            (slider.minimum(), 0),
            (slider.maximum(), 1000),
        ):
            self.assertEqual(
                QtWidgets.QStyle.sliderPositionFromValue(
                    slider.minimum(), slider.maximum(), value, 1000, option.upsideDown
                ),
                expected_position,
            )
        slider.triggerAction(QtWidgets.QAbstractSlider.SliderToMinimum)
        self.assertEqual(self.window._noise_options.noise_scale, 0)
        slider.triggerAction(QtWidgets.QAbstractSlider.SliderSingleStepAdd)
        self.assertGreater(self.window._noise_options.noise_scale, 0)
        slider.triggerAction(QtWidgets.QAbstractSlider.SliderToMaximum)
        self.assertEqual(self.window._noise_options.noise_scale, 2)
        self.application.processEvents()

    def test_custom_noise_override_is_preserved_and_slider_range_does_not_jump(self):
        options = NoiseOptions(target_snr=1.3, noise_scale=2, seed=7)
        self.detected_snr_slider(options=options)
        self.assertEqual(self.window._noise_options, options)
        self.assertEqual(self.window.noise_snr_slider.value(), 1000)
        self.assertEqual(self.window._noise_slider_max_scale, 10)
        self.assertIn("Target SNR: 0.650", self.window.noise_snr_label.text())
        self.window.noise_snr_slider.setValue(500)
        self.assertEqual(self.window.noise_snr_slider.value(), 500)
        self.assertAlmostEqual(self.window._noise_options.noise_scale, 5.5)
        self.assertEqual(self.window._noise_options.target_snr, 0)
        self.assertEqual(self.window._noise_options.seed, 7)
        self.window.match_detected_button.click()
        self.assertEqual(self.window.noise_snr_slider.value(), 0)
        self.assertEqual(self.window._noise_options.noise_scale, 1)
        self.assertIn("Target SNR: 6.500", self.window.noise_snr_label.text())
        self.application.processEvents()

    def test_slider_reference_is_cleared_on_target_change_even_with_a_dirty_preview(
        self,
    ):
        self.target()
        self.detected_snr_slider()
        self.window.noise_snr_slider.setValue(300)
        self.assertIsNone(self.window._prepared_run)
        self.assertEqual(self.window._detected_noise_snr, 6.5)
        self.window.video_table.clearSelection()
        self.assertIsNone(self.window._detected_noise_snr)
        self.assertFalse(self.window.noise_snr_slider.isEnabled())
        self.assertFalse(self.window.noise_preview_button.isEnabled())
        self.application.processEvents()

    def test_slider_cannot_change_noise_during_background_work(self):
        self.detected_snr_slider()
        options = self.window._noise_options
        with mock.patch.object(self.window, "_job", object()):
            self.window._update_enabled()
            self.assertFalse(self.window.adaptive_noise_group.isEnabled())
            with self.assertRaisesRegex(RuntimeError, "Wait for the current operation"):
                self.window._noise_slider_changed(300)
        self.assertEqual(self.window._noise_options, options)
        self.window._update_enabled()
        self.assertTrue(self.window.adaptive_noise_group.isEnabled())
        self.application.processEvents()

    def test_slider_update_previews_only_six_and_full_preparation_reuses_reviewed_noise(
        self,
    ):
        source, result = self.adaptive_inputs()
        before = {
            path: path.read_bytes() for path in source.rglob("*") if path.is_file()
        }
        first = self.root / "slider-first"
        initial = prepare_data(
            self.window.project,
            [str(result.video_path)],
            source,
            first,
            preset="bead_noise",
            progress=lambda text: None,
        )
        self.window._adaptive_prepared(first)
        detected = self.window._detected_noise_snr
        self.assertGreater(detected, 0)
        self.assertTrue(self.window.train_button.isEnabled())
        self.assertEqual(self.window.noise_snr_slider.value(), 0)
        profile_before = Path(initial["noise_profile"]).read_bytes()
        self.window.noise_snr_slider.setValue(300)
        self.assertFalse(self.window.train_button.isEnabled())
        self.assertTrue(self.window.noise_preview_button.isEnabled())
        self.assertEqual(self.window.training_snr_table.rowCount(), 1)
        jobs = []
        with mock.patch.object(
            self.window,
            "_start_job",
            side_effect=lambda name, operation, success: jobs.append(
                (operation, success)
            ),
        ):
            self.window.noise_preview_button.click()
        self.assertEqual(len(jobs), 1)
        run = jobs[0][0](lambda text: None)
        reviewed = json.loads((run / "prepared.json").read_text())
        self.assertFalse(reviewed["dataset_ready"])
        self.assertFalse((run / "dataset").exists())
        self.assertEqual(len(reviewed["preview_images"]), PREVIEW_EXAMPLES)
        self.assertAlmostEqual(reviewed["target_snr"], detected / 1.3)
        self.assertEqual(reviewed["noise_options"]["noise_scale"], 1.3)
        self.assertEqual(reviewed["noise_options"]["target_snr"], 0)
        self.assertEqual(Path(initial["noise_profile"]).read_bytes(), profile_before)
        jobs[0][1](run)
        self.assertTrue(self.window.train_button.isEnabled())
        self.assertEqual(self.window.noise_snr_slider.value(), 300)
        sampled = {
            path.name: sio.loadmat(path)["g"]
            for path in (run / "preview_samples/data_train/noise").glob("*.mat")
        }
        with mock.patch(
            "main_workbench.adaptation.run_worker",
            side_effect=self.completed_training_worker,
        ):
            train_prepared(run, "0", epochs=1, progress=lambda text: None)
        ready = json.loads((run / "prepared.json").read_text())
        self.assertEqual(ready["noise_options"], reviewed["noise_options"])
        for name, image in sampled.items():
            np.testing.assert_array_equal(
                image, sio.loadmat(run / "dataset/data_train/noise" / name)["g"]
            )
        self.assertEqual(
            before,
            {path: path.read_bytes() for path in source.rglob("*") if path.is_file()},
        )
        self.application.processEvents()

    def test_folder_controls_share_one_row(self):
        self.window.show()
        self.application.processEvents()
        centers = [
            widget.mapTo(self.window.folder_controls, widget.rect().center()).y()
            for widget in (
                self.window.folder_button,
                self.window.recent_folders_combo,
                self.window.folder_label,
            )
        ]
        self.assertLessEqual(max(centers) - min(centers), 1)
        self.assertTrue(self.window.folder_label.isReadOnly())

    def test_new_defaults_and_saved_acquisition_roi_registration_settings_take_precedence(
        self,
    ):
        self.assertEqual(self.window.pixel_spin.value(), 78)
        self.assertEqual(self.window.roi_cutoff_value.text(), "10.00")
        self.assertEqual(Acquisition().pixel_size_nm, 78)
        self.assertEqual(
            inspect.signature(pipeline.detect_rois).parameters["cutoff"].default, 10
        )
        self.assertEqual(
            inspect.signature(detect_beads_smap).parameters["cutoff_rel"].default, 10
        )
        self.assertEqual(
            inspect.signature(VideoResult.prepare_data_test)
            .parameters["roi_cutoff_rel"]
            .default,
            10,
        )
        result = self.target()
        self.assertEqual(self.window.roi_cutoff_value.text(), "10.00")
        settings = self.window.project.videos[str(result.video_path)]
        self.assertEqual(settings.pixel_size_nm, 78)
        self.assertFalse(settings.roles_confirmed)
        self.assertEqual(
            pipeline.get_default_registration_options()["transform_model"], "affine"
        )
        self.assertEqual(
            pipeline.get_registration_options()["transform_model"], "affine"
        )
        settings.pixel_size_nm = 92
        metadata = result.load_meta()
        metadata["roi_cutoff_rel"] = 1.7
        result.save_meta(metadata)
        self.window.project.registration_options = {"transform_model": "translation"}
        self.window.project.save()
        self.window.open_data_folder(result.video_path.parent)
        self.wait_for_video()
        self.assertEqual(self.window.pixel_spin.value(), 92)
        self.assertEqual(self.window.roi_cutoff_value.text(), "1.70")
        self.assertEqual(
            pipeline.get_registration_options()["transform_model"], "translation"
        )
        self.assertEqual(
            pipeline.get_default_registration_options()["transform_model"], "affine"
        )
        dialog = RegistrationSettingsDialog(self.window)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.transform_combo.currentData(), "translation")
        dialog.restore_defaults_button.click()
        self.assertEqual(dialog.selected_options()["transform_model"], "affine")
        self.assertTrue(dialog.scale_spin.isEnabled())
        self.assertTrue(dialog.shear_spin.isEnabled())
        self.assertEqual(
            pipeline.get_registration_options()["transform_model"], "translation"
        )

    def test_single_channel_setup_allows_shared_masked_registration_or_absolute_only(
        self,
    ):
        result = self.target()
        self.assertEqual(self.window.cell_combo.count(), 2)
        self.assertIsNone(self.window.cell_combo.currentData())
        self.assertTrue(self.window.cell_combo.isEnabled())
        self.assertIn("shared, DNA masked", self.window.cell_combo.itemText(1))
        self.window.cell_combo.setCurrentIndex(self.window.cell_combo.findData(0))
        self.window.interval_spin.setValue(0.5)
        self.window.save_setup()
        self.wait_for_video()
        settings = self.window.project.videos[str(result.video_path)]
        settings.validate()
        self.assertEqual(settings.cell_channel, 0)
        self.assertTrue(settings.roles_confirmed)
        result = self.window.cur_vr
        self.assertTrue(result.modality.has_cell_reference)
        self.assertFalse(result.modality.is_dual_channel)
        np.testing.assert_array_equal(result.read_cell_stack(), result.read_stack())
        self.assertFalse(self.window.video_widget.registration_run_button.isEnabled())
        self.assertTrue(
            self.window.video_widget.registration_settings_button.isEnabled()
        )
        self.assertTrue(self.window.video_widget._shared_reference)
        self.assertEqual(self.window.video_widget.channel_combo.findData("merged"), -1)
        self.assertIn(
            "Shared-image", self.window.video_widget.channel_combo.itemText(2)
        )
        self.window.open_data_folder(result.video_path.parent)
        self.wait_for_video()
        self.assertEqual(self.window.cell_combo.currentData(), 0)
        self.window.tracks = pd.DataFrame(
            [dict(frame=1, id=1, x=100.0, y=100.0, z=0.0)]
        )
        self.window._update_enabled()
        self.assertTrue(self.window.video_widget.registration_run_button.isEnabled())
        with (
            mock.patch.object(self.window, "_start_job") as start,
            mock.patch.object(pipeline, "reregister_video") as register,
        ):
            self.window.register_current()
            start.call_args.args[1](lambda text: None)
        register.assert_called_once()
        self.window.cell_combo.setCurrentIndex(0)
        self.window.save_setup()
        self.wait_for_video()
        self.assertIsNone(self.window.cur_vr.modality.cell_channel)
        with mock.patch.object(self.window, "_start_job") as start:
            with self.assertRaisesRegex(ValueError, "Choose a Cell reference"):
                self.window.register_current()
        start.assert_not_called()

    def test_cell_role_excludes_the_object_channel_and_updates_after_role_changes(self):
        folder = self.root / "dual"
        folder.mkdir()
        tifffile.imwrite(
            folder / "dual.tif",
            np.ones((3, 2, 192, 192), dtype=np.uint16),
            photometric="minisblack",
            metadata={"axes": "TCYX"},
        )
        self.window.open_data_folder(folder)
        self.wait_for_video()
        self.assertEqual(self.window.dna_combo.currentData(), 1)
        self.assertEqual(self.window.cell_combo.currentData(), 0)
        self.assertTrue(self.window.cell_combo.isEnabled())
        self.assertEqual(self.window.cell_combo.findData(1), -1)
        self.window.dna_combo.setCurrentIndex(self.window.dna_combo.findData(0))
        self.assertIsNone(self.window.cell_combo.currentData())
        self.assertEqual(self.window.cell_combo.findData(0), -1)
        self.window.cell_combo.setCurrentIndex(self.window.cell_combo.findData(1))
        self.window.interval_spin.setValue(0.5)
        self.window.save_setup()
        self.wait_for_video()
        result = self.window.cur_vr
        self.assertTrue(result.modality.is_dual_channel)
        self.assertEqual(result.modality.dna_channel, 0)
        self.assertEqual(result.modality.cell_channel, 1)
        self.assertTrue(
            self.window.video_widget.registration_settings_button.isEnabled()
        )
        self.target()
        self.assertEqual(self.window.cell_combo.count(), 2)
        self.assertTrue(self.window.cell_combo.isEnabled())
        self.assertIsNone(self.window.cell_combo.currentData())
        self.window.open_data_folder(folder)
        self.wait_for_video()
        self.assertEqual(self.window.dna_combo.currentData(), 0)
        self.assertEqual(self.window.cell_combo.currentData(), 1)
        self.assertTrue(self.window.cell_combo.isEnabled())
        self.window.cell_combo.setCurrentIndex(0)
        self.window.save_setup()
        self.wait_for_video()
        self.assertFalse(self.window.video_widget.registration_run_button.isEnabled())
        self.assertFalse(
            self.window.video_widget.registration_settings_button.isEnabled()
        )

    def test_shared_reference_settings_keep_dual_weights_and_require_a_dna_mask(self):
        result = self.target()
        self.window.cell_combo.setCurrentIndex(self.window.cell_combo.findData(0))
        self.window.interval_spin.setValue(0.5)
        self.window.save_setup()
        self.wait_for_video()
        options = pipeline.get_registration_options()
        dialog = RegistrationSettingsDialog(self.window, shared_reference=True)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.method_combo.currentData(), "shared")
        self.assertFalse(dialog.method_combo.isEnabled())
        self.assertTrue(dialog.mask_spin.isEnabled())
        self.assertGreaterEqual(dialog.mask_spin.minimum(), 1)
        selected = dialog.selected_options()
        self.assertEqual(selected["cell_weight"], options["cell_weight"])
        self.assertEqual(selected["dna_weight"], options["dna_weight"])
        self.assertGreater(selected["dna_mask_radius_px"], 0)
        self.assertFalse(dialog.disagreement_spin.isEnabled())
        self.window.open_data_folder(result.video_path.parent)
        self.wait_for_video()
        self.assertEqual(self.window.cell_combo.currentData(), 0)

    def test_inference_sidebar_follows_numbered_workflow_and_keeps_roi_controls_out_of_preview(
        self,
    ):
        window = self.window
        panel = window.inference_scroll.widget()
        layout = panel.layout()
        ordered = (
            window.model_group,
            window.inputs_group,
            window.setup_group,
            window.video_widget.roi_controls,
            window.processing_settings_button,
            window.dbscan_settings_button,
        )
        self.assertEqual([layout.indexOf(widget) for widget in ordered], list(range(6)))
        self.assertTrue(panel.isAncestorOf(window.localize_button))
        self.assertFalse(
            window.video_widget.isAncestorOf(window.video_widget.roi_controls)
        )
        self.assertEqual(window.setup_group.title(), "1. Video settings")
        self.assertTrue(window.video_widget.roi_controls.title().startswith("2. "))
        self.assertTrue(window.processing_settings_button.text().startswith("3. "))
        self.assertTrue(window.dbscan_settings_button.text().startswith("4. "))
        roi_controls = (
            window.roi_cutoff_slider,
            window.roi_cutoff_reset_button,
            window.gamma_slider,
            window.gamma_reset_button,
            window.detect_button,
            window.video_widget.roi_move_button,
            window.video_widget.roi_add_button,
            window.video_widget.roi_remove_button,
        )
        for control in roi_controls:
            self.assertTrue(window.sidebar.isAncestorOf(control))
        window.show()
        for width, height in ((1440, 900), (1600, 1000)):
            window.resize(width, height)
            self.application.processEvents()
            self.assertEqual(window.inference_scroll.horizontalScrollBar().maximum(), 0)
            self.assertGreaterEqual(window.roi_cutoff_slider.width(), 100)
            self.assertGreaterEqual(window.gamma_slider.width(), 100)
            for control in roi_controls:
                self.assertLessEqual(
                    control.geometry().right(), control.parentWidget().width()
                )
            gamma = window.gamma_slider.geometry()
            cutoff = window.roi_cutoff_slider.geometry()
            detect = window.detect_button.geometry()
            self.assertLess(gamma.top(), cutoff.top())
            self.assertLess(cutoff.top(), detect.top())
            for slider, reset in (
                (gamma, window.gamma_reset_button.geometry()),
                (cutoff, window.roi_cutoff_reset_button.geometry()),
            ):
                self.assertLess(slider.right(), reset.left())
                self.assertAlmostEqual(slider.center().y(), reset.center().y(), delta=2)
            for tool in (
                window.video_widget.roi_move_button,
                window.video_widget.roi_add_button,
                window.video_widget.roi_remove_button,
            ):
                self.assertAlmostEqual(
                    detect.center().y(), tool.geometry().center().y(), delta=2
                )
            self.assertLess(
                window.dbscan_settings_button.mapTo(panel, QtCore.QPoint()).y(),
                window.localize_button.mapTo(panel, QtCore.QPoint()).y(),
            )

    def test_recent_models_and_completed_training_are_registered(self):
        path = self.model_copy()
        self.window.set_model(path)
        self.window.set_model(path)
        self.assertEqual(self.window.model_combo.count(), 2)
        self.assertEqual(self.window._recent_models, [str(path)])
        self.window.use_bundled_model()
        self.assertEqual(self.window.model_combo.currentIndex(), 0)
        self.window._adaptive_trained(path)
        self.assertNotEqual(self.window.model_combo.findData(str(path)), -1)
        self.assertEqual(self.window.model_combo.currentData(), str(path))
        self.assertEqual(self.window._model_config().checkpoint_path, str(path))
        self.assertIn("already selected", self.window.training_log_view.toPlainText())
        self.assertFalse(hasattr(self.window, "use_trained_button"))
        self.assertFalse(hasattr(self.window, "open_prepared_button"))
        reopened = MainWindow(settings=self.settings)
        self.addCleanup(self.close_window, reopened)
        self.wait_for_video(reopened)
        reopened.select_model_entry(reopened.model_combo.findData(str(path)))
        self.assertEqual(reopened._model_config().checkpoint_path, str(path))

    def test_missing_model_selection_is_explicit_and_preserves_current_model(self):
        path = self.model_copy()
        self.window.set_model(path)
        self.window.use_bundled_model()
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.window.select_model_entry(self.window.model_combo.findData(str(path)))
        self.assertEqual(self.window.model_combo.currentIndex(), 0)

    def test_direct_gt_preparation_needs_no_target_or_selected_model(self):
        source = self.gt_dataset()
        before = (source / "data_train/label.txt").read_bytes()
        run = self.root / "run"
        manifest = prepare_data(None, [], source, run, preset="direct_gt")
        self.assertEqual(manifest["dataset"], str(source))
        self.assertEqual(manifest["initialization"], "from_scratch")
        self.assertTrue(Path(manifest["preview"]).is_file())
        self.assertEqual(before, (source / "data_train/label.txt").read_bytes())
        self.window.source_data_edit.setText(str(source))
        self.assertTrue(self.window.prepare_button.isEnabled())
        self.assertFalse(self.window.training_targets_group.isVisible())
        self.assertFalse(hasattr(self.window, "initialize_check"))
        self.assertNotIn("initialize", inspect.signature(train).parameters)
        self.assertNotIn("initialize", inspect.signature(train_prepared).parameters)
        worker_run = self.root / "worker-run"
        prepare_in_subprocess(None, [], source, worker_run, progress=lambda text: None)
        self.assertEqual(
            json.loads((worker_run / "prepared.json").read_text())["initialization"],
            "from_scratch",
        )

    def adaptive_inputs(self):
        source = self.gt_dataset()
        image = sio.loadmat(source / "data_train/clean/im1.mat")["I0"]
        for identifier in range(3, 11):
            for kind, key in (("clean", "I0"), ("noise", "g")):
                sio.savemat(
                    source / "data_train" / kind / f"im{identifier}.mat", {key: image}
                )
        (source / "data_train/label.txt").write_text(
            "".join(f"{identifier} 87.5 87.5 0 10\n" for identifier in range(1, 11))
        )
        result = self.target()
        settings = self.window.project.videos[str(result.video_path)]
        settings.roles_confirmed = True
        settings.pixel_size_nm = 100.0
        settings.frame_interval_s = 0.5
        self.window.project.save()
        metadata = result.load_meta()
        metadata.update(
            rois=[Roi(0, 8, 8, 176, []).to_dict()],
            n_frames=4,
            frame_shape=[192, 192],
            pixel_size_nm=100.0,
            frame_interval_s=0.5,
        )
        result.save_meta(metadata)
        return source, result

    def write_gt_provenance(self, source, sources=None):
        sources = sources or ["F01"] * 5 + [f"F{index:02d}" for index in range(2, 7)]
        rows = [
            {
                "split": "train",
                "file_id": index,
                "base_name": name,
                "source_frame": 100 + index,
            }
            for index, name in enumerate(sources, start=1)
        ]
        rows.append(
            {
                "split": "test",
                "file_id": 1,
                "base_name": "HELD_OUT",
                "source_frame": 999,
            }
        )
        path = source / "sample_manifest.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def test_gt_preview_uses_six_distinct_training_sources_not_consecutive_frames(self):
        source, _ = self.adaptive_inputs()
        self.write_gt_provenance(source)
        selected = select_gt_preview(source, PREVIEW_EXAMPLES)
        self.assertEqual([item["id"] for item in selected], [3, 6, 7, 8, 9, 10])
        self.assertEqual(
            [item["source_video"] for item in selected],
            [f"F{index:02d}" for index in range(1, 7)],
        )
        self.assertEqual(
            [item["source_frame"] for item in selected], [103, 106, 107, 108, 109, 110]
        )
        self.assertNotIn("HELD_OUT", [item["source_video"] for item in selected])
        self.assertEqual(select_gt_preview(source, PREVIEW_EXAMPLES), selected)

    def test_gt_preview_spreads_sources_and_reports_insufficient_or_absent_provenance(
        self,
    ):
        source, _ = self.adaptive_inputs()
        manifest = self.write_gt_provenance(
            source, [f"F{index:02d}" for index in range(1, 11)]
        )
        selected = select_gt_preview(source, PREVIEW_EXAMPLES)
        self.assertEqual([item["id"] for item in selected], [1, 3, 5, 6, 8, 10])
        self.write_gt_provenance(source, ["F01"] * 5 + ["F02"] * 5)
        messages = []
        selected = select_gt_preview(source, PREVIEW_EXAMPLES, messages.append)
        self.assertEqual(len(selected), 6)
        self.assertEqual(len({item["id"] for item in selected}), 6)
        self.assertEqual({item["source_video"] for item in selected}, {"F01", "F02"})
        self.assertTrue(any("reuse known sources" in message for message in messages))
        manifest.unlink()
        messages.clear()
        selected = select_gt_preview(source, PREVIEW_EXAMPLES, messages.append)
        self.assertEqual([item["id"] for item in selected], [1, 3, 5, 6, 8, 10])
        self.assertTrue(all(item["source_video"] is None for item in selected))
        self.assertTrue(
            any("not claiming distinct videos" in message for message in messages)
        )

    def test_gt_preview_accepts_emitter_metadata_but_rejects_conflicting_or_missing_provenance(
        self,
    ):
        source, _ = self.adaptive_inputs()
        manifest = self.write_gt_provenance(source)
        rows = pd.read_csv(manifest)
        manifest.unlink()
        rows = rows[rows["split"] == "train"].rename(columns={"split": "dataset_split"})
        metadata = source / "data_train/label_metadata.csv"
        pd.concat([rows, rows]).to_csv(metadata, index=False)
        self.assertEqual(
            len({item["source_video"] for item in select_gt_preview(source, 6)}), 6
        )
        conflicting = rows.iloc[[0]].copy()
        conflicting["base_name"] = "OTHER"
        pd.concat([rows, conflicting]).to_csv(metadata, index=False)
        with self.assertRaisesRegex(ValueError, "Conflicting GT source/frame"):
            select_gt_preview(source, 6)
        rows.iloc[:-1].to_csv(metadata, index=False)
        with self.assertRaisesRegex(ValueError, "does not cover every training image"):
            select_gt_preview(source, 6)
        rows.drop(columns="source_frame").to_csv(metadata, index=False)
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            select_gt_preview(source, 6)

    def test_target_gallery_uses_real_noise_rank_examples_and_true_extremes(self):
        examples = [
            {"image": np.full((176, 176), snr), "stats": {"target_snr": snr}}
            for snr in (40, 100, 10, 70, 30, 80, 20, 90, 60, 50)
        ]
        selected = _select_target_gallery_examples(examples)
        self.assertEqual(
            [item["stats"]["target_snr"] for item in selected], [100, 70, 40, 10]
        )
        self.assertTrue(
            all(any(item is original for original in examples) for item in selected)
        )
        for count in range(1, 5):
            with self.subTest(count=count):
                selected = _select_target_gallery_examples(examples[:count])
                self.assertEqual(len(selected), count)
                self.assertEqual(len({id(item) for item in selected}), count)
        tied = [
            {"image": item["image"], "stats": {"target_snr": 10}} for item in examples
        ]
        self.assertEqual(
            [id(item) for item in _select_target_gallery_examples(tied)],
            [id(tied[index]) for index in (0, 3, 6, 9)],
        )
        with self.assertRaisesRegex(ValueError, "positive finite SNR"):
            _select_target_gallery_examples([{"stats": {"target_snr": 0}}])
        large = [{"stats": {"target_snr": value}} for value in range(1, 102)]
        self.assertEqual(
            [
                item["stats"]["target_snr"]
                for item in _select_target_gallery_examples(large)
            ],
            [101, 68, 35, 1],
        )

    def test_noise_preview_has_four_targets_and_one_four_panel_gt_pipeline(self):
        from matplotlib.figure import Figure
        from main_workbench.noise import _plot_matching_preview

        clean = np.random.RandomState(9).normal(1, 0.1, (176, 176))
        noisy = clean + np.random.RandomState(10).normal(0, 0.3, clean.shape) + 0.2
        examples = [
            {
                "image": clean + index,
                "stats": {
                    "target_snr": 10.0 * index,
                    "target_video": f"target-{index}.tif",
                    "target_frame": index,
                    "is_reference": index == 1,
                },
            }
            for index in range(1, 11)
        ]
        rows = [
            {
                "id": index,
                "snr_before": 20 + index,
                "snr_after_scale": 10,
                "target_snr": 10,
                "bg_offset": 0.2,
                "actual_sigma": 0.3,
            }
            for index in range(1, 7)
        ]
        captured = []
        with (
            mock.patch.object(
                Figure,
                "savefig",
                autospec=True,
                side_effect=lambda figure, *args, **kwargs: captured.append(figure),
            ),
            mock.patch(
                "matplotlib.axes.Axes.hist",
                side_effect=AssertionError("No histogram in the comparison preview"),
            ),
        ):
            _plot_matching_preview(
                clean,
                noisy,
                clean,
                NoiseOptions(),
                rows,
                self.root / "layout.png",
                example_id=1,
                preview_only=True,
                target_examples=examples,
                example_label="F01 / frame 101 / image 1",
            )
        figure = captured[0]
        self.assertEqual(len(figure.axes), 8)
        targets = [
            axis for axis in figure.axes if axis.get_label().startswith("target-")
        ]
        for axis, index in zip(targets, (10, 7, 4, 1)):
            self.assertIn(f"SNR {index * 10:.2f}", axis.get_title())
            np.testing.assert_array_equal(
                axis.images[0].get_array(), examples[index - 1]["image"]
            )
        self.assertIn("~33% noise rank", targets[1].get_title())
        self.assertIn("~66% noise rank", targets[2].get_title())
        self.assertEqual(len({axis.images[0].get_clim() for axis in targets}), 1)
        by_label = {axis.get_label(): axis for axis in figure.axes}
        self.assertEqual(
            by_label["raw-gt"].images[0].get_clim(),
            by_label["noised-gt"].images[0].get_clim(),
        )
        np.testing.assert_array_equal(
            by_label["snr-comparison"].collections[0].get_offsets()[:, 0],
            np.arange(10, 101, 10),
        )
        self.assertEqual(
            len(by_label["snr-comparison"].collections[1].get_offsets()), 6
        )
        np.testing.assert_allclose(
            by_label["added-noise"].images[0].get_array(), noisy - clean - 0.2
        )
        self.assertIn("sigma 0.3", by_label["added-noise"].get_title())
        self.assertIn("F01 / frame 101", figure._suptitle.get_text())
        self.assertEqual(len(by_label["noised-gt"].patches), 1)

    def test_reference_uses_lowest_object_snr_not_highest_relative_noise(self):
        examples = [
            {
                "stats": {
                    "target_snr": 9.0,
                    "target_noise_sigma_rel": 0.99,
                    "target_video": "high_snr",
                }
            },
            {
                "stats": {
                    "target_snr": 2.0,
                    "target_noise_sigma_rel": 0.1,
                    "target_video": "lowest_snr",
                }
            },
            {
                "stats": {
                    "target_snr": 4.0,
                    "target_noise_sigma_rel": 0.2,
                    "target_video": "second_lowest_snr",
                }
            },
        ]
        self.assertEqual(_select_snr_reference(examples)["stats"]["target_snr"], 2.0)
        self.assertEqual(examples[1]["stats"]["snr_rank"], 1)
        self.assertEqual(examples[2]["stats"]["snr_rank"], 2)
        messages = []
        self.assertIs(_select_snr_reference(examples[:1], messages.append), examples[0])
        self.assertTrue(any("Only one" in message for message in messages))
        with self.assertRaisesRegex(ValueError, "positive finite"):
            _select_snr_reference([{"stats": {"target_snr": 0.0}}])
        self.application.processEvents()

    def test_gt_folder_history_restores_deduplicates_and_rejects_stale_choices(self):
        source = self.gt_dataset()
        other = self.root / "other-gt"
        shutil.copytree(source, other)
        self.window.select_source_data(source)
        self.window.select_source_data(other)
        self.window.select_source_data(source)
        self.assertEqual(
            self.settings.value("recentGTFolders"), [str(source), str(other)]
        )
        self.assertEqual(self.settings.value("lastGTFolder"), str(source))
        restored = MainWindow(settings=self.settings)
        self.addCleanup(self.close_window, restored)
        self.wait_for_video(restored)
        self.assertEqual(restored.source_data_edit.text(), str(source))
        self.assertEqual(restored.recent_gt_folders_combo.currentData(), str(source))
        self.window._prepared_run = self.root / "working-run"
        shutil.rmtree(other)
        index = self.window.recent_gt_folders_combo.findData(str(other))
        self.window.recent_gt_folders_combo.setCurrentIndex(index)
        with self.assertRaises(FileNotFoundError):
            self.window.open_recent_gt_folder(index)
        self.assertEqual(self.window._prepared_run, self.root / "working-run")
        self.assertEqual(self.window.source_data_edit.text(), str(source))
        self.assertEqual(self.window.recent_gt_folders_combo.currentData(), str(source))
        self.assertEqual(self.settings.value("lastGTFolder"), str(source))
        self.application.processEvents()

    def test_gt_controls_fit_one_row_and_output_is_automatic(self):
        self.window.select_source_data(self.gt_dataset())
        self.window.resize(1440, 900)
        self.window.mode_tabs.setCurrentWidget(self.window.training_workspace)
        self.window.show()
        self.application.processEvents()
        controls = (
            self.window.source_folder_button,
            self.window.recent_gt_folders_combo,
            self.window.source_data_edit,
        )
        centers = [
            widget.mapTo(self.window, widget.rect().center()).y() for widget in controls
        ]
        self.assertLessEqual(max(centers) - min(centers), 1)
        self.assertTrue(self.window.source_data_edit.isReadOnly())
        self.assertTrue(self.window.training_output_edit.isReadOnly())
        self.assertLessEqual(
            self.window.source_data_edit.geometry().right(),
            self.window.source_data_edit.parentWidget().width(),
        )

    def test_direct_gt_automatic_sibling_and_original_snr_labels_keep_legacy_opening(
        self,
    ):
        source = self.gt_dataset()
        control = self.root / "direct-control"
        run = prepare_in_subprocess(
            None,
            [],
            source,
            control,
            preset="direct_gt",
            progress=lambda text: None,
            auto_output=True,
        )
        self.assertFalse(control.exists())
        self.assertEqual(run.parent, source.parent)
        self.assertTrue(run.name.startswith("gt_FineLocNet_direct_GT_"))
        manifest = json.loads((run / "prepared.json").read_text())
        expected = _crop_snr_stats(
            sio.loadmat(source / "data_train/clean/im1.mat")["I0"]
        )["snr"]
        np.testing.assert_allclose(
            manifest["preview_original_snr"], [expected, expected]
        )
        self.assertTrue((run / "request.json").is_file())
        self.assertTrue((run / "prepare.log").is_file())
        self.assertEqual(
            json.loads((run / "request.json").read_text())["run_directory"], str(run)
        )
        self.window._adaptive_prepared(run)
        self.assertIn(
            f"original SNR {expected:.3f}",
            self.window.training_example_combo.itemText(0),
        )
        self.assertEqual(self.window.training_output_edit.text(), str(run))
        self.assertEqual(self.settings.value("lastGTFolder"), str(source))
        manifest["preview_original_snr"] = [float("nan"), expected]
        (run / "prepared.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "original GT SNR"):
            self.window._adaptive_prepared(run)
        self.assertEqual(self.window._prepared_run, run)
        del manifest["preview_original_snr"]
        (run / "prepared.json").write_text(json.dumps(manifest))
        shutil.rmtree(source)
        self.window._adaptive_prepared(run)
        self.assertIn("not recorded", self.window.training_example_combo.itemText(0))
        self.assertEqual(self.window._prepared_run, run)
        self.application.processEvents()

    def test_adaptive_automatic_snr_name_paths_and_original_snrs(self):
        source, result = self.adaptive_inputs()
        options = NoiseOptions(target_snr=6, noise_scale=2)
        run = prepare_in_subprocess(
            self.window.project,
            [str(result.video_path)],
            source,
            self.root / "adaptive-control",
            preset="bead_noise",
            progress=lambda text: None,
            noise_options=asdict(options),
            auto_output=True,
        )
        self.assertFalse((self.root / "adaptive-control").exists())
        self.assertEqual(run.parent, source.parent)
        self.assertTrue(run.name.startswith("gt_FineLocNet_SNR3.000_"))
        manifest = json.loads((run / "prepared.json").read_text())
        self.assertEqual(manifest["target_snr"], 3.0)
        self.assertFalse(manifest["dataset_ready"])
        self.assertFalse((run / "dataset").exists())
        profile = json.loads(Path(manifest["noise_profile"]).read_text())
        self.assertEqual(profile["reference_selection"]["rule"], "lowest_snr")
        self.assertEqual(profile["reference_selection"]["selected_rank"], 1)
        paths = [
            profile["target_folder"],
            profile["reference_image"],
            profile["reference"]["target_video_path"],
            manifest["noise_profile"],
            *manifest["preview_images"],
        ]
        for path in paths:
            self.assertTrue(Path(path).exists(), path)
            self.assertTrue(Path(path).is_relative_to(run), path)
        measured = pd.read_csv(run / "noise_profile/target_noise_samples.csv")
        self.assertTrue(
            all(Path(path).is_file() for path in measured["target_video_path"])
        )
        expected = [
            _crop_snr_stats(
                sio.loadmat(source / f"data_train/clean/im{index}.mat")["I0"], options
            )["snr"]
            for index in [example["id"] for example in manifest["preview_examples"]]
        ]
        np.testing.assert_allclose(
            manifest["preview_original_snr"], expected, atol=1e-8
        )
        self.window._adaptive_prepared(run)
        for index, snr in enumerate(expected):
            self.assertIn(
                f"original SNR {snr:.3f}",
                self.window.training_example_combo.itemText(index),
            )
        self.application.processEvents()

    def test_automatic_no_noise_name_does_not_claim_a_common_final_snr(self):
        source, result = self.adaptive_inputs()
        manifest = prepare_data(
            self.window.project,
            [str(result.video_path)],
            source,
            self.root / "no-noise-control",
            preset="bead_noise",
            progress=lambda text: None,
            noise_options={"noise_scale": 0},
            auto_output=True,
        )
        run = Path(manifest["run_directory"])
        self.assertEqual(run.parent, source.parent)
        self.assertTrue(run.name.startswith("gt_FineLocNet_no_added_noise_"))
        self.assertNotIn("SNR", run.name)
        self.assertIsNone(manifest["target_snr"])
        self.assertEqual(manifest["preview_noise_added_count"], 0)
        self.application.processEvents()

    def test_zero_added_noise_preview_does_not_amplify_float32_rounding_or_baseline_shift(
        self,
    ):
        from matplotlib.axes import Axes
        from main_workbench.noise import _plot_matching_preview

        clean = np.random.RandomState(0).normal(1, 0.1, (176, 176))
        noisy = (clean + 0.15).astype(np.float32)
        row = {
            "id": 1,
            "actual_sigma": 0.0,
            "bg_offset": 0.15,
            "target_snr": 22.0,
            "snr_before": 13.0,
            "snr_after_scale": 13.0,
        }
        captured = []
        original = Axes.imshow

        def imshow(axis, image, *args, **kwargs):
            if axis.get_label() == "added-noise":
                captured.append((axis, np.asarray(image).copy()))
            return original(axis, image, *args, **kwargs)

        with mock.patch.object(Axes, "imshow", autospec=True, side_effect=imshow):
            _plot_matching_preview(
                clean,
                noisy,
                clean,
                NoiseOptions(),
                [row],
                self.root / "zero-noise.png",
                example_id=1,
                preview_only=True,
            )
        self.assertEqual(len(captured), 1)
        self.assertFalse(captured[0][1].any())
        self.assertIn("lower SNR", captured[0][0].texts[0].get_text())
        self.application.processEvents()

    def test_adaptive_preview_generates_only_six_examples_without_copying_source(self):
        source, result = self.adaptive_inputs()
        before = {
            str(path): path.read_bytes() for path in source.rglob("*") if path.is_file()
        }
        run = self.root / "sample-preview"
        messages = []
        with (
            mock.patch(
                "main_workbench.noise.shutil.copytree",
                side_effect=AssertionError("A preview must not copy the full dataset"),
            ),
            mock.patch(
                "main_workbench.noise._add_matched_noise", wraps=_add_matched_noise
            ) as add_noise,
        ):
            manifest = prepare_data(
                self.window.project,
                [str(result.video_path)],
                source,
                run,
                preset="bead_noise",
                progress=messages.append,
            )
        self.assertEqual(add_noise.call_count, PREVIEW_EXAMPLES)
        self.assertFalse(manifest["dataset_ready"])
        self.assertIsNone(manifest["dataset"])
        self.assertEqual(len(manifest["preview_images"]), PREVIEW_EXAMPLES)
        self.assertEqual(
            len(list((run / "preview_samples/data_train/noise").glob("*.mat"))),
            PREVIEW_EXAMPLES,
        )
        self.assertFalse((run / "preview_samples/data_train/clean").exists())
        self.assertFalse((run / "dataset").exists())
        self.assertEqual(manifest["source_counts"], {"data_train": 10, "data_test": 2})
        self.assertTrue(any("NOT been prepared" in message for message in messages))
        self.assertEqual(
            before,
            {
                str(path): path.read_bytes()
                for path in source.rglob("*")
                if path.is_file()
            },
        )
        self.window._adaptive_prepared(run)
        self.assertEqual(self.window.training_example_combo.count(), PREVIEW_EXAMPLES)
        self.window.training_example_combo.setCurrentIndex(PREVIEW_EXAMPLES - 1)
        self.assertFalse(self.window.adaptive_preview.pixmap().isNull())
        self.assertEqual(self.window.training_snr_table.rowCount(), 1)
        jobs = []
        with (
            mock.patch.object(self.window, "_confirm", return_value=False),
            mock.patch.object(self.window, "_start_job") as start,
        ):
            self.window.train_adaptation()
        start.assert_not_called()
        self.assertFalse((run / "dataset").exists())
        with (
            mock.patch.object(self.window, "_confirm", return_value=True),
            mock.patch.object(
                self.window,
                "_start_job",
                side_effect=lambda name, operation, success: jobs.append(operation),
            ),
        ):
            self.window.train_adaptation()
        self.assertEqual(len(jobs), 1)
        self.assertFalse((run / "dataset").exists())
        self.window.source_data_edit.setText(str(self.root / "different-source"))
        self.assertIsNone(self.window._prepared_run)
        self.assertEqual(self.window.training_example_combo.count(), 0)
        self.assertEqual(self.window.training_snr_table.rowCount(), 0)
        self.assertFalse(self.window.train_button.isEnabled())
        self.application.processEvents()

    def test_failed_full_preparation_does_not_start_training_or_mark_full_dataset_ready(
        self,
    ):
        run = self.root / "failed-full"
        run.mkdir()
        manifest = run / "prepared.json"
        manifest.write_text(
            json.dumps({"preset": "bead_noise", "dataset_ready": False})
        )
        before = manifest.read_bytes()
        messages = []
        with (
            mock.patch(
                "main_workbench.adaptation._run_preparation",
                side_effect=RuntimeError("Full preparation failed"),
            ),
            mock.patch("main_workbench.adaptation.run_worker") as train_worker,
        ):
            with self.assertRaisesRegex(RuntimeError, "Full preparation failed"):
                train_prepared(run, "0", progress=messages.append)
        train_worker.assert_not_called()
        self.assertEqual(manifest.read_bytes(), before)
        self.assertIn("TensorBoard monitor command", messages[0])
        self.assertIn("-m tensorboard.main", messages[0])
        self.application.processEvents()

    def test_interrupted_new_model_directory_disables_retraining_and_preserves_model_selection(
        self,
    ):
        source = self.gt_dataset()
        run = self.root / "interrupted-new"
        prepare_data(
            None, [], source, run, preset="direct_gt", progress=lambda text: None
        )
        manifest_path = run / "prepared.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["model_directory"] = "20261109-230000_FineLocNet_abcdef"
        manifest_path.write_text(json.dumps(manifest))
        previous = self.model_copy()
        self.window.set_model(previous)
        self.window._adaptive_prepared(run)
        self.assertFalse(self.window.train_button.isEnabled())
        self.assertIn("Incomplete", self.window.adaptive_status.text())
        self.assertEqual(self.window._model_config().checkpoint_path, str(previous))
        with mock.patch("main_workbench.adaptation.run_worker") as worker:
            with self.assertRaises(FileExistsError):
                train_prepared(run, "0")
        worker.assert_not_called()
        self.application.processEvents()

    def test_timestamped_best_models_are_discovered_but_incomplete_models_are_not(self):
        parent = self.root / "adaptation"
        model = parent / "run" / "20261109-230000_FineLocNet_abcdef"
        self.completed_training_worker(["--output", str(model)])
        checkpoint = model / "ckpt_best_loss"
        self.window._discover_models(parent)
        self.assertIn(str(checkpoint), self.window._recent_models)
        self.window.set_model(checkpoint)
        self.assertTrue(
            self.window.model_combo.currentText().startswith("20261109-230000")
        )
        broken = parent / "incomplete" / "20261109-230001_FineLocNet_abcdee"
        self.completed_training_worker(["--output", str(broken)])
        metadata_path = broken / "ckpt_best_loss.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["training_complete"] = False
        metadata_path.write_text(json.dumps(metadata))
        self.window._discover_models(parent)
        self.assertNotIn(str(broken / "ckpt_best_loss"), self.window._recent_models)
        self.application.processEvents()

    def test_legacy_full_run_without_ready_flag_does_not_repeat_preparation(self):
        from main_workbench.inference import CheckpointConfig

        source = self.gt_dataset()
        run = self.root / "legacy-full"
        run.mkdir()
        (run / "prepared.json").write_text(
            json.dumps(
                {
                    "preset": "bead_noise",
                    "dataset": str(source),
                    "configuration": CheckpointConfig.from_checkpoint().to_dict(),
                }
            )
        )
        with (
            mock.patch("main_workbench.adaptation._run_preparation") as prepare,
            mock.patch(
                "main_workbench.adaptation.run_worker",
                side_effect=self.completed_training_worker,
            ) as train_worker,
        ):
            train_prepared(run, "0")
        prepare.assert_not_called()
        train_worker.assert_called_once()
        self.application.processEvents()

    def test_explicit_full_preparation_reuses_reviewed_noise_and_matches_preview_bytes(
        self,
    ):
        source, result = self.adaptive_inputs()
        self.write_gt_provenance(source)
        control = self.root / "full-after-preview"
        run = prepare_in_subprocess(
            self.window.project,
            [str(result.video_path)],
            source,
            control,
            preset="bead_noise",
            progress=lambda text: None,
            auto_output=True,
        )
        self.assertFalse(control.exists())
        preview = json.loads((run / "prepared.json").read_text())
        self.assertFalse(preview["dataset_ready"])
        self.assertEqual(
            [item["id"] for item in preview["preview_examples"]], [3, 6, 7, 8, 9, 10]
        )
        self.window._adaptive_prepared(run)
        for index, example in enumerate(preview["preview_examples"]):
            text = self.window.training_example_combo.itemText(index)
            self.assertIn(example["source_video"], text)
            self.assertIn(f"frame {example['source_frame']}", text)
            self.assertIn(f"image {example['id']}", text)
        profile = json.loads(Path(preview["noise_profile"]).read_text())
        self.assertEqual(profile["noise_seed_mode"], "per_image_v1")
        sampled = {
            path.name: sio.loadmat(path)["g"]
            for path in (run / "preview_samples/data_train/noise").glob("*.mat")
        }
        with (
            mock.patch(
                "main_workbench.adaptation.run_worker",
                side_effect=self.completed_training_worker,
            ) as train_worker,
        ):
            train_prepared(run, "0", epochs=1, progress=lambda text: None)
        train_worker.assert_called_once()
        arguments = train_worker.call_args.args[0]
        self.assertEqual(arguments[0], "train")
        self.assertNotIn("--initialize", arguments)
        self.assertIn("--early-stop-patience", arguments)
        self.assertRegex(
            Path(arguments[arguments.index("--output") + 1]).name,
            r"^\d{8}-\d{6}_FineLocNet_",
        )
        ready = json.loads((run / "prepared.json").read_text())
        self.assertTrue(ready["dataset_ready"])
        self.assertEqual(
            len(list((run / "dataset/data_train/noise").glob("*.mat"))), 10
        )
        self.assertEqual(len(list((run / "dataset/data_test/noise").glob("*.mat"))), 2)
        for name, values in sampled.items():
            np.testing.assert_array_equal(
                values, sio.loadmat(run / "dataset/data_train/noise" / name)["g"]
            )
        with mock.patch("main_workbench.noise.prepare_noised_dataset") as prepare:
            complete_preparation(run)
        prepare.assert_not_called()
        self.assertEqual(preview["noise_profile"], ready["noise_profile"])
        self.assertEqual(preview["preview_examples"], ready["preview_examples"])
        self.application.processEvents()

    def test_direct_gt_preview_shares_diverse_sampling_and_rejects_invalid_saved_provenance(
        self,
    ):
        source, _ = self.adaptive_inputs()
        self.write_gt_provenance(source)
        run = self.root / "direct-diverse"
        manifest = prepare_data(
            None, [], source, run, preset="direct_gt", progress=lambda text: None
        )
        self.assertEqual(
            [item["id"] for item in manifest["preview_examples"]], [3, 6, 7, 8, 9, 10]
        )
        self.window._adaptive_prepared(run)
        self.assertIn(
            "F01 / frame 103 / image 3", self.window.training_example_combo.itemText(0)
        )
        manifest["preview_examples"][0]["source_frame"] = 0
        (run / "prepared.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "source/frame provenance"):
            self.window._adaptive_prepared(run)
        del manifest["preview_examples"]
        (run / "prepared.json").write_text(json.dumps(manifest))
        self.window._adaptive_prepared(run)
        self.assertIn(
            "source/frame not recorded", self.window.training_example_combo.itemText(0)
        )

    def test_cached_target_gallery_avoids_rereading_target_stacks_and_keeps_all_measurements(
        self,
    ):
        source = self.gt_dataset()
        image = sio.loadmat(source / "data_train/clean/im1.mat")["I0"]
        examples = [
            {
                "image": image + index,
                "stats": {
                    "target_snr": float(index + 5),
                    "target_video": f"target-{index}.tif",
                    "target_video_path": f"target-{index}.tif",
                    "target_frame": 1,
                    "n_frames_sampled": 1,
                    "target_noise_sigma_raw": 0.1,
                    "target_noise_sigma_rel": 0.1,
                    "target_bg_median": 0.0,
                },
            }
            for index in range(10)
        ]
        profile = profile_target_noise(
            self.root / "unused-targets", self.root / "profile", examples=examples
        )
        payload = json.loads(Path(profile.profile_json).read_text())
        np.testing.assert_array_equal(
            np.load(payload["target_examples_image"]),
            np.stack([item["image"] for item in examples]),
        )
        self.assertEqual(len(payload["target_examples"]), 10)
        with (
            mock.patch(
                "main_workbench.noise.tifffile.imread",
                side_effect=AssertionError("Use cached target examples"),
            ),
            mock.patch("main_workbench.noise._plot_matching_preview") as plot,
        ):
            prepared = prepare_noised_dataset(
                source,
                self.root / "cached-preview",
                profile.profile_json,
                preview_count=6,
            )
        self.assertEqual(prepared.n_train_noised, 2)
        self.assertEqual(plot.call_count, 2)
        self.assertEqual(len(plot.call_args.kwargs["target_examples"]), 10)
        payload["target_examples"] = payload["target_examples"][:-1]
        Path(profile.profile_json).write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "do not match their ROI metadata"):
            prepare_noised_dataset(
                source,
                self.root / "invalid-gallery",
                profile.profile_json,
                preview_count=6,
            )
        self.assertFalse((self.root / "invalid-gallery").exists())

    def test_legacy_profiles_keep_the_original_sequential_noise_stream_and_first_six(
        self,
    ):
        source, result = self.adaptive_inputs()
        self.write_gt_provenance(source)
        run = self.root / "new-profile"
        with mock.patch("main_workbench.noise._plot_matching_preview"):
            manifest = prepare_data(
                self.window.project,
                [str(result.video_path)],
                source,
                run,
                preset="bead_noise",
                progress=lambda text: None,
            )
        profile = json.loads(Path(manifest["noise_profile"]).read_text())
        for key in ("noise_seed_mode", "target_examples_image", "target_examples"):
            del profile[key]
        legacy_path = self.root / "legacy-profile.json"
        legacy_path.write_text(json.dumps(profile))
        with mock.patch("main_workbench.noise._plot_matching_preview"):
            preview = prepare_noised_dataset(
                source, self.root / "legacy-preview", legacy_path, preview_count=6
            )
            full = prepare_noised_dataset(
                source, self.root / "legacy-full", legacy_path
            )
        self.assertEqual(
            [item["id"] for item in preview.preview_examples], list(range(1, 7))
        )
        options = NoiseOptions()
        rng = np.random.RandomState(options.seed)
        for split, count in (("data_train", 10), ("data_test", 2)):
            for identifier in range(1, count + 1):
                image = sio.loadmat(source / split / "clean" / f"im{identifier}.mat")[
                    "I0"
                ]
                expected, _ = _add_matched_noise(
                    image,
                    profile["target_sigma_rel"],
                    rng,
                    options=options,
                    noise_scale=options.noise_scale,
                    smooth_sigma=options.smooth_sigma,
                    target_bg_median=profile["reference"]["target_bg_median"],
                    target_snr=profile["reference"]["target_snr"],
                )
                actual = sio.loadmat(
                    Path(full.output_data_root)
                    / split
                    / "noise"
                    / f"im{identifier}.mat"
                )["g"]
                np.testing.assert_array_equal(actual, expected.astype(np.float32))
                if split == "data_train" and identifier <= 6:
                    np.testing.assert_array_equal(
                        actual,
                        sio.loadmat(
                            Path(preview.output_data_root)
                            / split
                            / "noise"
                            / f"im{identifier}.mat"
                        )["g"],
                    )
        profile["noise_seed_mode"] = "unsupported-future-mode"
        legacy_path.write_text(json.dumps(profile))
        with self.assertRaisesRegex(ValueError, "Unsupported adaptive noise seed mode"):
            prepare_noised_dataset(
                source, self.root / "unsupported-mode", legacy_path, preview_count=6
            )
        self.assertFalse((self.root / "unsupported-mode").exists())

    def test_noise_scale_and_correlation_have_measurable_effects(self):
        image = np.zeros((176, 176))
        first, _ = _add_matched_noise(
            image, 0.1, np.random.RandomState(0), absolute_sigma=1.0, smooth_sigma=0
        )
        smooth, _ = _add_matched_noise(
            image, 0.1, np.random.RandomState(0), absolute_sigma=1.0, smooth_sigma=1.0
        )
        self.assertAlmostEqual(float(np.std(first)), 1.0, places=12)
        self.assertAlmostEqual(float(np.std(smooth)), 1.0, places=12)

        def correlation(array):
            return np.corrcoef(array[:, :-1].ravel(), array[:, 1:].ravel())[0, 1]

        self.assertLess(abs(correlation(first)), 0.1)
        self.assertGreater(correlation(smooth), 0.6)
        yy, xx = np.ogrid[:176, :176]
        image = 10 * np.exp(-((xx - 87.5) ** 2 + (yy - 87.5) ** 2) / 200) + first * 0.05
        normal, _ = _add_matched_noise(
            image, 0.1, np.random.RandomState(0), target_snr=10, noise_scale=1
        )
        stronger, _ = _add_matched_noise(
            image, 0.1, np.random.RandomState(0), target_snr=10, noise_scale=2
        )
        self.assertAlmostEqual(_crop_snr_stats(normal)["snr"], 10, delta=0.01)
        self.assertAlmostEqual(_crop_snr_stats(stronger)["snr"], 5, delta=0.01)
        with self.assertRaises(ValueError):
            NoiseOptions(
                background_inner_radius_px=60, background_outer_radius_px=50
            ).validate()
        with self.assertRaises(ValueError):
            _add_matched_noise(
                image, 0.1, np.random.RandomState(0), noise_model="unsupported"
            )

    def test_clicking_an_active_roi_tool_again_exits_editing(self):
        result = self.target()
        viewer = self.window.video_widget
        event = SimpleNamespace(inaxes=viewer.ax_ovl, button=1, xdata=96.0, ydata=96.0)
        viewer._on_mouse_press(event)
        self.assertEqual(len(result.load_rois()), 0)
        viewer.roi_add_button.click()
        viewer._on_mouse_press(event)
        self.assertEqual(len(result.load_rois()), 1)
        viewer.roi_add_button.click()
        viewer._on_mouse_press(event)
        self.assertIsNone(viewer._drag_roi)
        self.assertEqual(len(result.load_rois()), 1)
        viewer.roi_add_button.click()
        viewer.roi_remove_button.click()
        self.assertFalse(viewer.roi_add_button.isChecked())
        viewer._on_mouse_press(event)
        self.assertEqual(len(result.load_rois()), 0)
        self.assertFalse(hasattr(self.window, "register_check"))
        self.assertFalse(hasattr(self.window, "retrack_button"))

    def test_inference_dispatch_always_includes_analysis_and_registration(self):
        result = self.target()
        settings = self.window.project.videos[str(result.video_path)]
        settings.roles_confirmed = True
        settings.pixel_size_nm = 100
        settings.frame_interval_s = 3
        jobs = []
        with mock.patch.object(
            self.window,
            "_start_job",
            side_effect=lambda name, operation, success: jobs.append(operation),
        ):
            self.window.process_selected()
        with mock.patch("main_workbench.pipeline.process_video") as process:
            jobs[0](lambda text: None)
        self.assertTrue(process.call_args.kwargs["register_cell"])

    def test_changing_source_invalidates_prepared_training(self):
        self.window._prepared_run = self.root / "prepared"
        self.window.source_data_edit.setText("different GT folder")
        self.assertIsNone(self.window._prepared_run)

    def test_invalid_open_preserves_prepared_run_and_direct_gt_survives_folder_changes(
        self,
    ):
        run = self.root / "run"
        prepare_data(None, [], self.gt_dataset(), run, preset="direct_gt")
        self.window._adaptive_prepared(run)
        self.target()
        self.assertEqual(self.window._prepared_run, run)
        broken = self.root / "broken"
        broken.mkdir()
        (broken / "prepared.json").write_text(
            json.dumps({"preset": "direct_gt", "preview": "missing.png"})
        )
        with self.assertRaises(ValueError):
            self.window._adaptive_prepared(broken)
        self.assertEqual(self.window._prepared_run, run)
        self.application.processEvents()

    def test_preparation_cannot_create_a_run_inside_source_gt(self):
        source = self.gt_dataset()
        forbidden = source / "new-run"
        with self.assertRaises(ValueError):
            prepare_data(None, [], source, forbidden)
        self.assertFalse(forbidden.exists())

    def test_relative_curves_and_components_use_relative_coordinates_and_valid_frame_lags(
        self,
    ):
        result = self.target()
        metadata = result.load_meta()
        metadata["frame_interval_s"] = 3
        result.save_meta(metadata)
        pd.DataFrame(
            {
                "frame": [1, 2, 3, 4],
                "id": [5] * 4,
                "x": [100, 200, 300, 400],
                "y": [0] * 4,
                "z": [0] * 4,
                "x_rel_nm": [0, 10, 20, 30],
                "y_rel_nm": [0] * 4,
                "z_rel_nm": [0] * 4,
                "registration_valid": [True, False, True, True],
            }
        ).to_csv(result.relative_tracks_path, index=False)
        relative = result.load_relative_tracks()
        curves, average = pipeline.load_relative_msd(result, relative)
        np.testing.assert_array_equal(curves[5]["time"], [3, 6, 9])
        np.testing.assert_allclose(curves[5]["MSD"], [100, 400, 900])
        self.assertFalse(average.empty)
        widget = self.window.relative_msd_widget
        widget.show_msd(
            curves, average, selected={5}, tracks=relative
        )
        component = widget._axis_msd_for_bead(5, "x")
        np.testing.assert_array_equal(component["time"], [3, 6, 9])
        np.testing.assert_allclose(component["MSD"], [100, 400, 900])
        relative.loc[relative["frame"] == 4, "registration_valid"] = False
        curves, average = pipeline.load_relative_msd(result, relative)
        widget.show_msd(curves, average, selected={5}, tracks=relative)
        self.assertEqual(widget.fit_start_spin.value(), 2)
        self.assertEqual(widget.fit_end_spin.value(), 2)
        self.assertEqual(widget._time_to_lag_frame(6), 2)

    def test_postprocessing_and_tracking_settings_save_independently(self):
        self.target()
        tracking = dict(self.window._processing_options)
        with mock.patch.object(
            QtWidgets.QDialog, "exec_", return_value=QtWidgets.QDialog.Accepted
        ):
            self.window.processing_settings("postprocessing")
        postprocessing = dict(self.window.project.postprocessing_options)
        self.assertEqual(self.window._processing_options, tracking)
        with mock.patch.object(
            QtWidgets.QDialog, "exec_", return_value=QtWidgets.QDialog.Accepted
        ):
            self.window.processing_settings("tracking")
        self.assertEqual(self.window.project.postprocessing_options, postprocessing)

    def test_central_signal_region_ignores_off_center_bright_features(self):
        yy, xx = np.ogrid[:176, :176]
        image = 30 * np.exp(-((xx - 87.5) ** 2 + (yy - 87.5) ** 2) / 200)
        image += np.random.RandomState(5).normal(0, 0.05, image.shape)
        image[:26, :26] += 100
        full = _crop_snr_stats(image)
        central = _crop_snr_stats(
            image, NoiseOptions(signal_radius_px=8, background_outer_radius_px=70)
        )
        self.assertLess(
            central["bead_signal_over_bg"], full["bead_signal_over_bg"] * 0.4
        )

    def test_saved_roi_cutoff_is_restored_and_forwarded_with_replacement_confirmation(
        self,
    ):
        result = self.target()
        setup = self.window.project.videos[str(result.video_path)]
        setup.roles_confirmed = True
        setup.pixel_size_nm = 100
        setup.frame_interval_s = 3
        metadata = result.load_meta()
        metadata["roi_cutoff_rel"] = 3.5
        result.save_meta(metadata)
        self.window.load_row(0)
        self.wait_for_video()
        self.assertEqual(self.window.roi_cutoff_value.text(), "3.50")
        jobs = []
        with mock.patch.object(
            self.window,
            "_start_job",
            side_effect=lambda name, operation, success: jobs.append(operation),
        ):
            self.window.detect_selected()
        with mock.patch("main_workbench.pipeline.detect_rois") as detect:
            jobs[0](lambda text: None)
        self.assertEqual(detect.call_args.kwargs["cutoff"], 3.5)
        self.window.video_widget.roi_add_button.click()
        self.window.video_widget._on_mouse_press(
            SimpleNamespace(
                inaxes=self.window.video_widget.ax_ovl, button=1, xdata=96.0, ydata=96.0
            )
        )
        with mock.patch.object(self.window, "_confirm", return_value=False) as confirm:
            with mock.patch.object(self.window, "_start_job") as start:
                self.window.detect_selected()
        confirm.assert_called_once()
        start.assert_not_called()
        self.assertEqual(len(result.load_rois()), 1)
        with (
            mock.patch.object(self.window, "_confirm", return_value=False) as confirm,
            mock.patch.object(self.window, "_start_job") as start,
        ):
            self.window.roi_cutoff_slider.setValue(199)
        confirm.assert_called_once()
        self.assertIn("take longer", confirm.call_args.args[1])
        start.assert_not_called()
        self.assertEqual(self.window.roi_cutoff_value.text(), "3.50")
        self.assertEqual(len(result.load_rois()), 1)
        with (
            mock.patch.object(self.window, "_confirm", return_value=True) as confirm,
            mock.patch.object(self.window, "_start_job") as start,
        ):
            self.window.roi_cutoff_slider.setValue(199)
            confirm.assert_called_once()
            start.assert_called_once()
            confirm.reset_mock()
            start.reset_mock()
            self.window.roi_cutoff_slider.setValue(200)
            confirm.assert_not_called()
            start.assert_called_once()

    def test_cutoff_slider_and_reset_update_only_the_current_videos_rois(self):
        y, x = np.ogrid[:256, :384]
        stack = 100 + np.random.default_rng(42).normal(0, 3, (5, 256, 384))
        stack += 1000 * np.exp(-((y - 70) ** 2 + (x - 70) ** 2) / 72)
        stack += 5 * np.exp(-((y - 194) ** 2 + (x - 314) ** 2) / 72)
        folder = self.root / "roi-videos"
        folder.mkdir()
        first = folder / "first.tif"
        second = folder / "second.tif"
        tifffile.imwrite(
            first,
            stack.astype(np.float32),
            metadata={"axes": "TYX"},
            photometric="minisblack",
        )
        shutil.copyfile(first, second)
        self.window.open_data_folder(folder)
        self.wait_for_video()
        for path in (first, second):
            settings = self.window.project.videos[str(path)]
            settings.roles_confirmed = True
            settings.frame_interval_s = 1.0
        self.window.video_table.selectAll()
        self.window._update_enabled()
        viewer = self.window.video_widget
        viewer.set_current_frame(2)
        self.window.gamma_slider.setValue(20)
        viewer.roi_add_button.click()
        viewer._on_mouse_press(
            SimpleNamespace(inaxes=viewer.ax_ovl, button=1, xdata=96.0, ydata=96.0)
        )
        self.assertTrue(self.window.cur_vr.load_meta()["manual_rois_used"])
        slider = self.window.roi_cutoff_slider

        def wait_for_detection():
            deadline = time.monotonic() + 10
            while self.window._job is not None:
                self.application.processEvents()
                self.assertLess(time.monotonic(), deadline, "ROI detection did not finish")
                time.sleep(0.005)

        with (
            mock.patch.object(
                VideoResult, "read_stack", side_effect=OSError("TIFF decoded again")
            ),
            mock.patch.object(self.window, "_show_error") as errors,
            mock.patch.object(self.window, "_confirm", return_value=False) as confirm,
        ):
            slider.setSliderDown(True)
            slider.setSliderPosition(2500)
            self.assertIsNone(self.window._job)
            slider.setSliderDown(False)
            self.assertIsNotNone(self.window._job)
            wait_for_detection()
            self.assertEqual(len(viewer.ax_ovl.patches), 1)
            self.assertEqual(self.window.cur_vr.load_meta()["roi_cutoff_rel"], 25)
            self.window.roi_cutoff_reset_button.click()
            wait_for_detection()
            errors.assert_not_called()
            confirm.assert_not_called()
        self.assertEqual(len(viewer.ax_ovl.patches), 2)
        self.assertEqual(self.window.cur_vr.load_meta()["roi_cutoff_rel"], 10)
        self.assertEqual(viewer.cur_frame, 2)
        self.assertEqual(self.window.gamma_value.text(), "2.0")
        self.assertEqual(self.window.project.result(second).load_rois(), [])

    def test_training_cli_rejects_checkpoint_initialization_switch(self):
        output = subprocess.run(
            [
                sys.executable,
                "-m",
                "main_workbench.runtime.runner",
                "train",
                "--configuration",
                "unused.json",
                "--data",
                "unused",
                "--output",
                "unused",
                "--initialize-from-checkpoint",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(output.returncode, 2)
        self.assertIn(
            "unrecognized arguments: --initialize-from-checkpoint", output.stderr
        )


if __name__ == "__main__":
    unittest.main()
