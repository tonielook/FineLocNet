"""Eight-stage execution, dependency and native-UI integration on bounded synthetic data."""

import contextlib
import copy
import io
import threading
import time
import subprocess
import sys
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile
from PyQt5 import QtCore, QtTest, QtWidgets

from gpp_dataset_preparations import algorithms, calibration, diagnostics, pipeline, stages
from gpp_dataset_preparations.project import DatasetProject
from gpp_dataset_preparations.stage_app import StageWindow
from gpp_dataset_preparations.images import TiffPageCache
from gpp_dataset_preparations.view_data import ViewReader
from tests import test_dataset_preparations as legacy


class PreparationStageTests(unittest.TestCase):
    def setUp(self):
        self.fixture = legacy.DatasetPreparationsTests()
        self.fixture.setUp()
        self.root = self.fixture.root
        self.application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.fixture.application = self.application
        self.source = self.root / "raw"
        self.source.mkdir()
        yy, xx = np.mgrid[:704, :704]
        self.plane = (100 + 50 * np.exp(-((xx - 352) ** 2 + (yy - 352) ** 2) / 30)
                      + 40 * np.exp(-((xx - 482) ** 2 + (yy - 482) ** 2) / 30)
                      + .01 * xx).astype(np.float32)
        for index in (1, 2):
            tifffile.imwrite(self.source / f"acq_{index:02d}.tif",
                             np.broadcast_to(self.plane, (41, 704, 704)),
                             photometric="minisblack", compression="deflate")
        self.project = DatasetProject.create_workspace(self.source, self.root / "staged")
        self.original_consensus = algorithms.build_stage4_consensus
        self.original_fit = algorithms.run_stage5_zfix
        self.patches = [
            patch.object(algorithms, "detect_all_z_candidates", side_effect=self.detect),
            patch.object(algorithms, "analyze_lobe_candidate", side_effect=self.analyze),
            patch.object(algorithms, "build_stage4_consensus", side_effect=self.consensus),
            patch.object(algorithms, "run_stage5_zfix", side_effect=self.fit),
        ]
        self.mocks = [context.start() for context in self.patches]
        self.addCleanup(self._stop_patches)

    def _stop_patches(self):
        for context in reversed(self.patches):
            context.stop()

    def tearDown(self):
        self.fixture.tearDown()

    def detect(self, stack, stats, name, **settings):
        return ([dict(candidate_id=i, x=x, y=x, stage1_passed=True) for i, x in enumerate((352., 482.))],
                self.plane.copy(), [])

    def analyze(self, stack, candidate, **settings):
        return dict(candidate, initial_focus_index=float(len(stack) // 2), symmetry_candidate_count=5,
                    track_points=41, median_lobe_balance=1.), [], {}

    def consensus(self, fields, folder, step, **settings):
        rows = [dict(row, source=f"{field}#{row['candidate_id']}",
                     consensus_inlier=1, consensus_medoid=int(field == "F01" and row["candidate_id"] == 0))
                for field, data in fields.items() for row in data["candidates"]]
        half = settings.get("half_window_frames", 40)
        method = settings.get("aggregation", "mean")
        for row in rows:
            row.update(selection_status="inlier", selection_reason="Passes every-depth agreement",
                       reference_contributor=int(method != "medoid" or row["consensus_medoid"]),
                       middle_correlation=1., minimum_depth_correlation=1.)
        pd.DataFrame(rows).to_csv(folder / "04_calibration_candidates.csv", index=False)
        pd.DataFrame([dict(base_name=row["base_name"], candidate_id=row["candidate_id"],
                           relative_frame=depth, z_nm=depth * step, minimum_peer_correlation=1.,
                           consensus_inlier=1)
                      for row in rows for depth in range(-half, half + 1)]).to_csv(
                          folder / "04_depth_agreement.csv", index=False)
        result = {"passed": True, "validation": {"passed": 1, "status": "SYNTHETIC_TEST",
                                               "n_inliers": len(rows), "aggregation": method,
                                               "half_window_frames": half,
                                               "per_depth_correlation_minimum": settings.get("per_depth_correlation_minimum", .75)},
                "spline": {"psf_volume": np.ones((2 * half + 1, 9, 9)) / 81,
                           "z_axis_nm": np.arange(-half, half + 1) * step,
                           "support_counts": np.full(2 * half + 1, 1 if method == "medoid" else len(rows)),
                           "aggregation": method, "half_window_frames": half,
                           "fixed_cohort": True, "n_reference_rois": 1 if method == "medoid" else len(rows),
                           "per_depth_correlation_minimum": settings.get("per_depth_correlation_minimum", .75),
                           "reference_sources": np.asarray(
                               [row["source"] for row in rows if row["reference_contributor"]])}}
        pd.DataFrame([result["validation"]]).to_csv(folder / "04_consensus_validation.csv", index=False)
        np.savez_compressed(folder / "04_consensus_psf.npz", **result["spline"])
        return result

    def fit(self, fields, consensus, folder, step, **settings):
        expected = np.arange(-20, 21) * step
        rows = [dict(row, base_name=field, stage5_status="ZFIX_COMPUTED",
                     zfit_local_frame_count=41, zfit_local_median_abs_error_nm=1.,
                     zfit_local_p90_abs_error_nm=2., zfit_local_slope=1.,
                     zfit_local_spearman=1., zfix_proposed_shift_nm=25.,
                     expected_z_nm=expected, zfit_curve_nm=expected + 25,
                     zfit_correlation_curve=np.ones(41),
                     zfit_used_mask=np.ones(41, bool), zfit_local_mask=np.ones(41, bool))
                for field, data in fields.items() for row in data["candidates"]]
        pd.DataFrame([{key: value for key, value in row.items() if key not in pipeline.ARRAY_KEYS}
                      for row in rows]).to_csv(folder / "05_all_dna_zfit.csv", index=False)
        return rows

    def through(self, last):
        result = None
        for stage in stages.RUNNABLE_STAGES:
            if stage <= last:
                result = stages.run_stage(self.project, stage)
        return result

    def window(self):
        window = StageWindow(self.project, settings=self.fixture.settings)
        self.fixture.windows.append(window)
        self.settle(window)
        return window

    def settle(self, window):
        deadline = time.monotonic() + 60
        stable = 0
        while time.monotonic() < deadline:
            self.application.processEvents()
            busy = window.worker is not None or window._view_worker is not None or window._pending_view is not None
            stable = 0 if busy else stable + 1
            if stable >= 2:
                return
            time.sleep(.005)
        self.fail("UI loading did not finish: " + window.log.toPlainText())

    def test_independent_execution_resume_configuration_and_immutable_rerun(self):
        self.through(2)
        self.mocks[0].assert_called()
        self.mocks[1].assert_called()
        self.mocks[2].assert_not_called()
        self.assertTrue(self.project.stage3.empty)
        self.assertEqual(stages.status(self.project, 2), "Complete")
        prior = stages.directory(self.project, 2)
        self.project = DatasetProject.open(self.project.root)
        settings = stages.options(self.project, 2)
        settings["max_angle_from_vertical"] = 30.
        stages.set_options(self.project, 2, settings)
        self.assertEqual(stages.status(self.project, 1), "Complete")
        self.assertEqual(stages.status(self.project, 2), "Needs rerun")
        with self.assertRaisesRegex(ValueError, "missing or stale"):
            stages.run_stage(self.project, 3)
        stages.run_stage(self.project, 2)
        self.assertEqual(self.mocks[0].call_count, 2)
        self.assertNotEqual(prior, stages.directory(self.project, 2))
        self.assertTrue((prior / "02_lobe_track_metrics.csv").is_file())
        self.assertEqual(self.mocks[1].call_args.kwargs["max_angle_from_vertical"], 30.)
        stages.run_stage(self.project, 3)
        self.assertEqual(len(self.project.stage3), 4)

    def test_one_click_eight_stage_workflow_real_mat_export_and_loader_compatibility(self):
        originals = [(p.stat().st_size, p.stat().st_mtime_ns) for p in self.project.source_paths]
        result = stages.run_remaining(self.project)
        self.assertEqual([stages.status(self.project, n) for n in range(1, 9)], ["Complete"] * 8)
        self.assertEqual(len(self.project.manifest["stage_history"]), 7)
        self.assertEqual(self.project.manifest["automatic_test_percent"], 10)
        output = Path(result["export"]["root"])
        self.assertTrue(output.is_relative_to(self.project.root))
        self.assertEqual(result["export"]["train_samples"], 82)
        self.assertEqual(result["export"]["test_samples"], 82)
        self.assertEqual(stages.directory(self.project, 8), output.parent)
        self.assertIsNone(stages.record(self.project, 7))
        for stage in stages.RUNNABLE_STAGES:
            folder = stages.directory(self.project, stage)
            self.assertEqual(folder.parent, self.project.root / "stages")
            self.assertTrue(folder.name.startswith(f"{stage:02d}_"))
        self.assertFalse((stages.directory(self.project, 4) / "04_consensus_psf").exists())
        np.testing.assert_array_equal(sio.loadmat(output / "data_train/clean/im1.mat")["I0"],
                                      sio.loadmat(output / "data_train/noise/im1.mat")["g"])
        from main_workbench.adaptation import validate_source_dataset
        from main_workbench.inference import CheckpointConfig
        validated, counts = validate_source_dataset(output, CheckpointConfig.from_checkpoint())
        self.assertEqual(validated, output)
        self.assertEqual(counts, {"data_train": 82, "data_test": 82})
        self.assertEqual(originals, [(p.stat().st_size, p.stat().st_mtime_ns) for p in self.project.source_paths])
        before = result["export"]["root"]
        counts = [mock.call_count for mock in self.mocks]
        second = stages.run_remaining(self.project, 7)
        self.assertNotEqual(before, second["export"]["root"])
        self.assertEqual(counts, [mock.call_count for mock in self.mocks])
        reloaded = DatasetProject.open(self.project.root)
        self.assertEqual(stages.status(reloaded, 8), "Complete")
        for n in (1, 2, 4, 5, 6):
            self.assertTrue(stages.previews(reloaded, n))
            self.assertTrue(all((reloaded.root / entry["path"]).is_file() for entry in stages.previews(reloaded, n)))

    def test_initial_manual_overrides_survive_filter_rerun_but_not_new_detections(self):
        self.through(3)
        self.project.save_review(("F01", 0), "stage3", "accept", 19.5, "retained", "tester")
        settings = stages.options(self.project, 3)
        settings["minimum_track_points"] = 42
        stages.set_options(self.project, 3, settings)
        stages.run_stage(self.project, 3)
        row = self.project.stage3.iloc[0]
        self.assertEqual(row["initial_focus_index"], 19.5)
        self.assertEqual(row["stage3_note"], "retained")
        self.assertEqual(self.project.stage3["stage3_decision"].eq("accept").sum(), 1)
        stages.run_stage(self.project, 2)
        stages.run_stage(self.project, 3)
        self.assertEqual(self.project.stage3["stage3_decision"].eq("accept").sum(), 0)
        self.assertTrue(list((self.project.root / "review").glob("stage3_*.csv")))

    def test_legacy_dataset_stage_metadata_upgrades_without_changing_outputs_or_history(self):
        stages.set_options(self.project, 8, dict(stages.options(self.project, 8), test_percent=33))
        result = self.through(8)
        folder = stages.directory(self.project, 8)
        self.project.manifest.pop("stage_layout")
        self.project.manifest["stages"]["7"] = self.project.manifest["stages"].pop("8")
        self.project.manifest["stage_options"]["7"] = self.project.manifest["stage_options"].pop("8")
        self.project.manifest["stage_history"][-1]["stage"] = 7
        history = copy.deepcopy(self.project.manifest["stage_history"])
        self.project._write_manifest()
        before = (self.project.root / "project.json").read_bytes()
        reopened = DatasetProject.open(self.project.root)
        self.assertEqual(stages.options(reopened, 8)["test_percent"], 33)
        self.assertEqual(stages.directory(reopened, 8), folder)
        self.assertEqual(stages.status(reopened, 8), "Complete")
        self.assertIsNone(stages.record(reopened, 7))
        self.assertNotIn("7", reopened.manifest["stages"])
        self.assertNotIn("7", reopened.manifest["stage_options"])
        self.assertEqual(reopened.manifest["stage_layout"], 2)
        self.assertEqual(reopened.manifest["stage_history"], history)
        self.assertTrue((Path(result["export"]["root"]) / "data_train/label.txt").is_file())
        self.assertEqual((reopened.root / "project.json").read_bytes(), before)
        with self.assertRaises(ValueError):
            stages.run_stage(reopened, 7)

    def test_legacy_stage_upgrade_rejects_conflicts_and_maps_active_attempts(self):
        for name in ("stages", "stage_options"):
            with self.subTest(name=name):
                project = copy.copy(self.project)
                project.manifest = copy.deepcopy(self.project.manifest)
                project.manifest.pop("stage_layout", None)
                project.manifest[name] = {"7": {}, "8": {}}
                before = copy.deepcopy(project.manifest)
                with self.assertRaisesRegex(ValueError, "conflicting"):
                    stages.ensure_stage_order(project)
                self.assertEqual(project.manifest, before)
        self.project.manifest.update(
            stage_attempt={"stage": 7}, stage_error={"stage": 7}, running_stage=7)
        stages.ensure_stage_order(self.project)
        self.assertEqual(self.project.manifest["stage_attempt"]["stage"], 8)
        self.assertEqual(self.project.manifest["stage_error"]["stage"], 8)
        self.assertEqual(self.project.manifest["running_stage"], 8)

    def test_final_override_preservation_and_exact_parameter_threshold(self):
        self.through(6)
        self.project.save_review(("F01", 0), "final", "accept", 18., "saved final", "tester")
        settings = stages.options(self.project, 6)
        settings["median_error"] = .5
        stages.set_options(self.project, 6, settings)
        self.assertFalse(self.project.final_is_current)
        stages.run_stage(self.project, 6)
        self.assertEqual(int(self.project.final["gt_eligible"].sum()), 1)
        self.assertEqual(self.project.final.iloc[0]["human_focus_index"], 18.)
        self.assertEqual(self.mocks[3].call_count, 1)
        stages.run_stage(self.project, 5)
        stages.run_stage(self.project, 6)
        self.assertEqual(int(self.project.final["gt_eligible"].sum()), 0)
        self.assertNotIn("human_override", self.project.final)
        with self.assertRaisesRegex(ValueError, "at least two"):
            stages.run_stage(self.project, 8)

    def test_shared_field_roi_input_output_selection_and_eight_native_tabs(self):
        self.through(6)
        window = self.window()
        window.show()
        self.assertEqual(window.stage_tabs.count(), 8)
        errors = io.StringIO()
        with patch.object(QtWidgets.QMessageBox, "warning") as warning, contextlib.redirect_stderr(errors):
            for index in range(8):
                window.stage_tabs.setCurrentIndex(index)
                window.tiff_list.setCurrentRow(1)
                self.settle(window)
                if index == 7:
                    continue
                self.assertEqual(window._roi_key()[0], "F02")
                if index in (0, 1):
                    self.assertTrue(window.preview_choices[index + 1].currentData(),
                                    (index + 1, stages.previews(self.project, index + 1), window.log.toPlainText()))
                    self.assertFalse(window.images[index + 1].pixmap().isNull())
                    for title in window.inputs[index + 1].figure.axes:
                        self.assertNotIn("F01", title.get_title())
                if index in (2, 5):
                    self.assertEqual(window.current_key[0], "F02")
                    self.assertIn("F02", window.inputs[index + 1].figure.axes[0].get_title())
                    self.assertEqual(len(window.inputs[index + 1].picks), 2)
                    bounds = QtCore.QRect(window.save_button.mapTo(window, QtCore.QPoint(0, 0)),
                                          window.save_button.size())
                    self.assertTrue(window.rect().contains(bounds), bounds)
            warning.assert_not_called()
        self.assertNotIn("Traceback", errors.getvalue())
        for size in ((1440, 900), (1800, 1080)):
            window.resize(*size)
            self.application.processEvents()
            self.assertLessEqual(window.minimumSizeHint().width(), size[0])
            self.assertLessEqual(window.minimumSizeHint().height(), size[1])
        window.stage_tabs.setCurrentIndex(6)
        window.all_fovs.setChecked(True)
        self.settle(window)
        self.assertEqual(len(window.field_canvas.figure.axes), 1)
        self.assertEqual(len(window.field_canvas.picks), 4)
        window.all_fovs.setChecked(False)
        self.settle(window)
        self.assertEqual(len(window.field_canvas.picks), 2)
        window.all_fovs.setChecked(True)
        window.tiff_list.setCurrentRow(0)
        self.settle(window)
        self.assertFalse(window.all_fovs.isChecked())
        self.assertEqual(len(window.field_canvas.figure.axes), 1)
        window.stage_tabs.setCurrentIndex(1)
        self.settle(window)
        window.roi_choice.setCurrentRow(1)
        self.settle(window)
        for stage in (3, 4, 5, 6, 7):
            window.stage_tabs.setCurrentIndex(stage - 1)
            self.settle(window)
            self.assertEqual(window._roi_key(), ("F01", 1), stage)

    def test_run_next_real_worker_advances_only_one_step_and_marks_downstream_stale(self):
        window = self.window()
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.run_next_button.click()
            self.assertIsNotNone(window.worker)
            self.assertFalse(window.body.isEnabled())
            self.assertTrue(window.worker.wait(60000))
            self.settle(window)
            warning.assert_not_called()
        self.assertIsNone(window.worker)
        self.assertEqual(window.current_stage(), 2)
        self.assertEqual(stages.status(window.project, 1), "Complete")
        self.mocks[1].assert_not_called()
        self.assertEqual(window.stage_tabs.tabToolTip(0), "Complete")
        window.stage_tabs.setCurrentIndex(0)
        self.settle(window)
        before = self.project.manifest.copy()
        window.parameters[1]["merge_distance"].setValue(8.)
        self.assertEqual(self.project.manifest, before)
        self.assertIn("Parameters changed", window.details[1].toPlainText())

    def test_native_spatial_transition_geometry_reopening_and_source_reset(self):
        self.through(6)
        window = self.window()
        window.resize(1440, 900)
        window.show()
        errors = io.StringIO()

        def settle():
            self.settle(window)

        def inside(widget):
            self.assertTrue(widget.isVisible())
            bounds = QtCore.QRect(widget.mapTo(window, QtCore.QPoint(0, 0)), widget.size())
            self.assertTrue(window.rect().contains(bounds), bounds)

        with patch.object(QtWidgets.QMessageBox, "warning") as warning, contextlib.redirect_stderr(errors):
            settle()
            for size in ((1440, 900), (1800, 1080)):
                window.resize(*size)
                for log_visible in (False, True):
                    window.log_toggle.setChecked(log_visible)
                    for stage in (6, 8, 3, 7, 4, 5, 7):
                        window.stage_tabs.setCurrentIndex(stage - 1)
                        settle()
                        self.assertEqual(window.size(), QtCore.QSize(*size), (stage, log_visible))
                        if stage in (3, 6):
                            inside(window.save_button)
                            self.assertGreaterEqual(window.table.height(), 140)
                            self.assertFalse(window.note.isVisible())
                            self.assertFalse(window.decision.isVisible())
                            self.assertFalse(window.spatial_actions.isVisible())
                            self.assertFalse(window.spatial_edit_button.isVisible())
                        elif stage == 4:
                            inside(window.gallery4)
                            self.assertEqual(window.gallery4.count(), 4)
                            self.assertIn("4 inliers", window.details[4].toPlainText())
                        elif stage == 5:
                            inside(window.correction_scope)
                            inside(window.correction_report)
                            self.assertFalse(window.correction_report.original.isNull())
                            self.assertEqual(window._last_payload["correction_scope"], "overview")
                            self.assertEqual(len(window._last_payload["corrections"]), 4)
                        elif stage == 8:
                            inside(window.split_table)
                            inside(window.copy_dataset_button)
                        elif stage == 7:
                            window.all_fovs.setChecked(True)
                            settle()
                            inside(window.field_canvas)
                            self.assertFalse(window.field_canvas.visibleRegion().isEmpty())
                            window.field_canvas.draw()
                            self.assertEqual(len(window.field_canvas.figure.axes), 1)
                            self.assertEqual(len(window.field_canvas.picks), 4)
            stages.run_stage(self.project, 8)
            window.resize(1440, 900)
            settle()
            window.load_project(DatasetProject.open(self.project.root))
            settle()
            self.assertEqual(window.size(), QtCore.QSize(1440, 900))
            self.assertEqual(window.current_stage(), 8)
            inside(window.split_table)
            inside(window.copy_dataset_button)
            self.assertFalse(window.field_canvas.isVisible())
            self.assertFalse(window.review_edit_bar.isVisible())
            other = self.root / "other_source"
            other.mkdir()
            tifffile.imwrite(other / "other.tif", np.ones((2, 12, 12), dtype=np.uint16),
                             photometric="minisblack")
            window.select_source_folder(other, choose_workspace=False)
            settle()
            self.assertIsNone(window.project)
            self.assertEqual(window.current_stage(), 1)
            self.assertEqual(window.roi_choice.count(), 0)
            self.assertEqual(window.dataset_path.text(), "")
            self.assertEqual(window.gallery4.count(), 0)
            self.assertFalse(window.run_next_button.isEnabled())
            warning.assert_not_called()
        self.assertNotIn("Traceback", errors.getvalue())

    def test_recent_workspace_restores_after_show_for_both_startup_paths(self):
        self.fixture.settings.setValue("last_tiff_folder", str(self.source))
        self.fixture.settings.setValue("last_workspace", str(self.project.root))
        for automatic in (False, True):
            with self.subTest(automatic=automatic):
                window = StageWindow(settings=self.fixture.settings, restore=automatic)
                self.fixture.windows.append(window)
                self.assertIsNone(window.project)
                self.assertIsNone(window.source_folder)
                window.show()
                if not automatic:
                    QtCore.QTimer.singleShot(0, window._restore_selection)
                self.settle(window)
                self.assertTrue(window.isVisible())
                self.assertEqual(window.source_folder, self.source.resolve())
                self.assertEqual(window.project.root, self.project.root)
                self.assertNotIn("could not be restored", window.log.toPlainText())
                window.close()

    def test_empty_native_window_has_no_layout_warnings_or_hidden_actions(self):
        window = StageWindow(settings=self.fixture.settings, restore=False)
        self.fixture.windows.append(window)
        window.resize(1440, 900)
        errors = io.StringIO()
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(errors):
            warnings.simplefilter("always")
            window.show()
            for stage in range(8):
                window.stage_tabs.setCurrentIndex(stage)
                self.application.processEvents()
                self.application.processEvents()
                self.assertEqual(window.size(), QtCore.QSize(1440, 900))
                self.assertTrue(window.full_pipeline_button.isVisible())
        self.assertNotIn("Traceback", errors.getvalue())
        self.assertFalse([str(item.message) for item in caught if "constrained_layout" in str(item.message)])

    def test_many_field_spatial_overlay_preserves_every_dna_and_normalized_positions(self):
        self.through(6)
        window = self.window()
        window.resize(1440, 900)
        window.log_toggle.setChecked(True)
        window.stage_tabs.setCurrentIndex(6)
        window.show()
        self.settle(window)
        rows = self.project.rows("spatial")
        many_fields = pd.concat(
            [rows[rows["base_name"] == "F01"].assign(base_name=f"F{index:02d}")
             for index in range(1, 51)], ignore_index=True)
        errors = io.StringIO()
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(errors):
            warnings.simplefilter("always")
            crop = np.ones((21, 21))
            window.field_canvas.overlay([(row, crop) for row in many_fields.to_dict("records")], ("F01", 0))
            window.field_canvas.draw()
            self.application.processEvents()
        self.assertEqual(len(window.field_canvas.figure.axes), 1)
        self.assertEqual(len(window.field_canvas.picks), 100)
        self.assertEqual(set(window.field_canvas.picks.values()),
                         set(many_fields[["base_name", "candidate_id"]].itertuples(index=False, name=None)))
        self.assertEqual(window.size(), QtCore.QSize(1440, 900))
        np.testing.assert_allclose(window.field_canvas.figure.axes[0].get_xlim(), (-1.08, 1.08))
        self.assertFalse([str(item.message) for item in caught if "constrained_layout" in str(item.message)])
        self.assertNotIn("Traceback", errors.getvalue())

    def test_automatic_pipeline_worker_ends_in_dataset_and_preserves_spatial_review(self):
        window = self.window()
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.full_pipeline_button.click()
            self.assertTrue(window.worker.wait(60000))
            self.settle(window)
            warning.assert_not_called()
        self.assertIsNone(window.worker)
        self.assertEqual(window.current_stage(), 8)
        self.assertTrue(window.copy_dataset_button.isEnabled())
        window.copy_dataset_path()
        self.assertTrue((Path(QtWidgets.QApplication.clipboard().text()) / "data_train/label.txt").is_file())
        window.stage_tabs.setCurrentIndex(6)
        window.all_fovs.setChecked(True)
        self.settle(window)
        self.assertTrue(window.all_fovs.isChecked())
        self.assertEqual(len(window.field_canvas.picks), 4)
        self.assertEqual(window.table.rowCount(), 4)

    def test_initial_focus_edit_invalidates_psf_and_later_stages_not_prior_results(self):
        self.through(6)
        self.project.save_review(("F01", 0), "stage3", "accept", 19.)
        self.assertEqual(stages.status(self.project, 3), "Complete")
        for stage in (4, 5, 6):
            self.assertEqual(stages.status(self.project, stage), "Needs rerun")
        with self.assertRaisesRegex(ValueError, "missing or stale"):
            stages.run_stage(self.project, 5)
        for stage in (4, 5, 6):
            stages.run_stage(self.project, stage)
        self.assertTrue(self.project.final_is_current)

    def test_invalid_settings_are_rejected_without_replacing_saved_settings(self):
        previous = stages.options(self.project, 4)
        with self.assertRaisesRegex(ValueError, "compatible ROIs must be within 3"):
            stages.set_options(self.project, 4, dict(previous, minimum_inliers=2))
        self.assertEqual(stages.options(self.project, 4), previous)

    def test_legacy_workspace_previews_and_reuse_after_independent_final_filter(self):
        self.project = pipeline.run_full_pipeline(self.project, self.project.calibration)["project"]
        for name in ("preparation_previews", "calibration_previews"):
            self.project.manifest[name] = [
                {key: entry[key] for key in ("stage", "path", "label")}
                for entry in self.project.manifest[name]]
        self.project._write_manifest()
        self.project = DatasetProject.open(self.project.root)
        for stage in (1, 2, 5):
            entries = stages.previews(self.project, stage)
            self.assertTrue(entries)
            self.assertEqual(sum(entry.get("role") == "overview" for entry in entries), int(stage == 5))
            self.assertEqual({entry["field"] for entry in entries if entry.get("role") != "overview"},
                             {"F01", "F02"})
        self.assertEqual(len(stages.previews(self.project, 2)), 8)
        stages.run_stage(self.project, 6)
        self.assertEqual(stages.status(self.project, 4), "Complete")
        stages.run_stage(self.project, 5)
        self.assertEqual(stages.status(self.project, 5), "Complete")
        self.assertEqual(stages.status(self.project, 6), "Needs rerun")

    def test_real_failed_consensus_and_matching_never_promote_candidates(self):
        self.through(3)
        for key in self.project.stage3[["base_name", "candidate_id"]].itertuples(index=False, name=None):
            self.project.save_review(key, "stage3", "reject", 20.)
        # Keep accepted rows with unavailable scientific focus to exercise the real failure path.
        self.project.stage3["stage3_decision"] = "accept"
        self.project.stage3["initial_focus_index"] = np.nan
        self.project._save("synthetic_missing_focus")
        self.mocks[2].side_effect = self.original_consensus
        self.mocks[3].side_effect = self.original_fit
        for stage in (4, 5, 6):
            stages.run_stage(self.project, stage)
        self.assertFalse(stages.load_consensus(self.project)["passed"])
        exclusions = stages.table(self.project, 4)
        self.assertEqual(len(exclusions), 4)
        self.assertTrue(exclusions["selection_status"].eq("ineligible").all())
        self.assertTrue(exclusions["selection_reason"].str.contains("middle frame").all())
        self.assertEqual(int(self.project.final["gt_eligible"].sum()), 0)
        with self.assertRaisesRegex(ValueError, "at least two"):
            stages.run_stage(self.project, 8)
        self.assertNotIn("latest_gt_dataset", self.project.manifest)

    def test_stage5_matching_settings_and_retained_shift_bound_are_applied(self):
        self.through(4)
        settings = dict(stages.options(self.project, 5), minimum_corr=.9, maximum_shift_nm=10.)
        stages.set_options(self.project, 5, settings)
        stages.run_stage(self.project, 5)
        stages.run_stage(self.project, 6)
        self.assertEqual(self.mocks[3].call_args.kwargs["minimum_corr"], .9)
        np.testing.assert_allclose(self.project.final["final_focus_index"], 19.8)
        np.testing.assert_allclose(self.project.final["zfit_applied_shift_nm"], 10.)

    def test_failed_worker_preserves_upstream_results_and_exposes_failed_step(self):
        window = self.window()
        self.mocks[2].side_effect = ValueError("Synthetic calibration failure")
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.full_pipeline_button.click()
            self.assertTrue(window.worker.wait(60000))
            self.settle(window)
            warning.assert_called_once()
        self.assertEqual(window.current_stage(), 4)
        self.assertEqual(window.stage_tabs.tabToolTip(3), "Failed · needs rerun")
        self.assertEqual(stages.status(window.project, 3), "Complete")
        self.assertFalse(window.project.stage3.empty)
        self.assertTrue(window.body.isEnabled())
        self.assertTrue(window.open_output_button.isEnabled())
        self.assertNotIn("latest_gt_dataset", window.project.manifest)

    def test_changed_sources_after_export_do_not_leave_a_success_marker_or_selected_dataset(self):
        self.through(6)
        export = stages.export_dataset
        def mutate_after_export(*args, **kwargs):
            result = export(*args, **kwargs)
            self.project.source_paths[0].touch()
            return result
        with patch.object(stages, "export_dataset", side_effect=mutate_after_export):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                stages.run_stage(self.project, 8)
        output = self.project.root / self.project.manifest["stage_attempt"]["path"] / "gt_dataset"
        self.assertTrue((output / "EXPORT_INCOMPLETE.txt").is_file())
        self.assertTrue((output / "EXPORT_INVALID.json").is_file())
        self.assertFalse((output / "export.json").exists())
        self.assertNotIn("latest_gt_dataset", self.project.manifest)

    def test_ui_is_visible_and_responsive_before_tiff_data_finishes_loading(self):
        self.through(6)
        main_thread = threading.get_ident()
        reading_threads, ticks = [], []
        original_read = TiffPageCache.frame
        original_view = ViewReader.read
        entered, release = threading.Event(), threading.Event()

        def delayed(reader, *args, **kwargs):
            if not entered.is_set():
                entered.set()
                release.wait(5)
            return original_view(reader, *args, **kwargs)

        def tracked(cache, *args):
            reading_threads.append(threading.get_ident())
            return original_read(cache, *args)

        timer = QtCore.QTimer()
        timer.setInterval(10)
        timer.timeout.connect(lambda: ticks.append(1))
        with patch.object(ViewReader, "read", delayed), patch.object(TiffPageCache, "frame", tracked):
            started = time.monotonic()
            window = StageWindow(self.project, settings=self.fixture.settings)
            self.fixture.windows.append(window)
            window.show()
            self.assertLess(time.monotonic() - started, 1.)
            self.assertTrue(window.isVisible())
            timer.start()
            try:
                deadline = time.monotonic() + 2
                while (not entered.is_set() or len(ticks) < 5) and time.monotonic() < deadline:
                    self.application.processEvents()
                    time.sleep(.005)
                self.assertTrue(entered.is_set())
                self.assertGreaterEqual(len(ticks), 5)
                self.assertEqual(window.loading_bar.maximum(), 0)
                window.stage_tabs.setCurrentIndex(2)
            finally:
                release.set()
                timer.stop()
            self.settle(window)
        self.assertEqual(window.current_stage(), 3)
        self.assertEqual(window.table.rowCount(), 2)
        self.assertTrue(reading_threads)
        self.assertNotIn(main_thread, reading_threads)
        self.assertNotIn("Could not load", window.log.toPlainText())

    def test_dna_list_and_parameter_rows_use_the_requested_layout(self):
        self.through(6)
        window = self.window()
        window.show()
        window.stage_tabs.setCurrentIndex(1)
        self.settle(window)
        self.assertIsInstance(window.roi_choice, QtWidgets.QListWidget)
        self.assertEqual(window.roi_choice.count(), 2)
        heights = window.selection_splitter.sizes()
        self.assertAlmostEqual(heights[0] / sum(heights), .75, delta=.06)
        for index in range(2):
            self.assertTrue(window.roi_choice.viewport().rect().contains(
                window.roi_choice.visualItemRect(window.roi_choice.item(index))))
        window.roi_choice.setCurrentRow(1)
        self.settle(window)
        self.assertEqual(window.current_key, ("F01", 1))
        window.tiff_list.setCurrentRow(1)
        self.settle(window)
        self.assertEqual(window.current_key, ("F02", 0))
        for stage in (1, 4):
            window.stage_tabs.setCurrentIndex(stage - 1)
            self.settle(window)
            positions = [box.mapTo(window.pages[stage], QtCore.QPoint()).y()
                         for box in window.parameters[stage].values()]
            self.assertEqual(len(set(positions)), 1 if stage == 1 else 2, (stage, positions))
        self.assertIn("Saved reference: Mean", window.psf_explanation.text())
        window.preview_choices[4].setCurrentIndex(1)
        self.assertIn("count should be constant", window.psf_explanation.text())
        self.assertIn("count", window.psf_canvas.figure.axes[0].get_ylabel())

    def test_correction_report_displays_saved_decisions_and_manual_overrides(self):
        self.through(6)
        self.project.save_review(("F01", 0), "final", "reject", 19.5, "", "tester")
        window = self.window()
        window.stage_tabs.setCurrentIndex(4)
        window.correction_scope.setCurrentIndex(1)
        self.settle(window)
        data = window._last_payload
        rows = data["corrections"]
        self.assertEqual([row["report_decision"] for row in rows], ["reject", "accept"])
        self.assertEqual([row["report_decision_source"] for row in rows], ["human", "automatic"])
        self.assertIn("1 accepted · 1 rejected · 0 pending", window.details[5].toPlainText())
        before = (self.project.root / "project.json").read_bytes()
        figure = diagnostics.correction_overview(
            data["image"], rows, "F01", self.project.calibration.z_step_nm)
        try:
            summary = figure.axes[1].texts[0].get_text()
            self.assertIn("1 accepted · 1 rejected · 0 pending", summary)
            self.assertIn("B00: REJECTED · manual", summary)
            self.assertIn("B01: ACCEPTED · automatic", summary)
            titles = [axis.get_title() for axis in figure.axes]
            self.assertTrue(any("B00 · REJECTED · manual" in title for title in titles))
            self.assertTrue(any("B01 · ACCEPTED · automatic" in title for title in titles))
            self.assertNotEqual(figure.axes[0].patches[0].get_edgecolor(),
                                figure.axes[0].patches[1].get_edgecolor())
        finally:
            figure.clear()
        self.assertEqual((self.project.root / "project.json").read_bytes(), before)
        self.project.save_review(("F01", 1), "final", "needs_review", 20., "", "tester")
        window.load_project(self.project)
        window.stage_tabs.setCurrentIndex(4)
        window.correction_scope.setCurrentIndex(1)
        self.settle(window)
        self.assertEqual([row["report_decision"] for row in window._last_payload["corrections"]],
                         ["reject", "needs_review"])
        self.assertIn("0 accepted · 1 rejected · 1 pending", window.details[5].toPlainText())

    def test_correction_report_keeps_missing_stale_and_preview_decisions_pending(self):
        self.through(5)
        window = self.window()
        window.stage_tabs.setCurrentIndex(4)
        self.settle(window)
        self.assertTrue(all(row["report_decision"] == "needs_review"
                            and row["report_decision_source"] == "run stage 6"
                            for row in window._last_payload["corrections"]))
        stages.run_stage(self.project, 6)
        settings = dict(stages.options(self.project, 6), median_error=0.)
        stages.set_options(self.project, 6, settings)
        window.load_project(self.project)
        window.stage_tabs.setCurrentIndex(4)
        self.settle(window)
        self.assertTrue(all(row["report_decision"] == "needs_review"
                            and row["report_decision_source"] == "rerun stage 6"
                            for row in window._last_payload["corrections"]))
        stages.run_stage(self.project, 6)
        window.load_project(self.project)
        window.stage_tabs.setCurrentIndex(4)
        self.settle(window)
        self.assertTrue(all(row["report_decision"] == "reject"
                            and row["report_decision_source"] == "automatic"
                            for row in window._last_payload["corrections"]))
        window.preview_button.click()
        self.settle(window)
        self.assertIsNotNone(window._preview_project)
        self.assertTrue(all(row["report_decision"] == "needs_review"
                            for row in window._last_payload["corrections"]))

    def test_fov_correction_report_uses_saved_curves_and_retained_not_raw_shift(self):
        self.through(4)
        stages.set_options(self.project, 5, dict(stages.options(self.project, 5), maximum_shift_nm=10.))
        stages.run_stage(self.project, 5)
        window = self.window()
        window.show()
        window.stage_tabs.setCurrentIndex(4)
        window.correction_scope.setCurrentIndex(1)
        self.settle(window)
        data = window._last_payload
        self.assertEqual(len(data["corrections"]), 2)
        self.assertTrue(data["correction_png"].startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertFalse(window.correction_report.original.isNull())
        self.assertGreater(window.correction_report.verticalScrollBar().maximum(), 0)
        self.assertTrue(all(row["base_name"] == "F01" for row in data["corrections"]))
        for row in data["corrections"]:
            self.assertEqual([frame[2] for frame in row["frames"]], [-10, 0, 10])
            self.assertEqual(row["zfix_proposed_shift_nm"], 25.)
            self.assertEqual(row["proposed_retained_shift_nm"], 10.)
            self.assertEqual(row["frames"][1][1], round(row["proposed_focus_index"]))
        before = (self.project.root / "project.json").read_bytes()
        figure = diagnostics.correction_overview(data["image"], data["corrections"], "F01",
                                                 self.project.calibration.z_step_nm)
        try:
            after = [line for axis in figure.axes for line in axis.lines
                     if line.get_label() == "After retained shift"]
            residuals = [line for axis in figure.axes for line in axis.lines
                         if line.get_label() == "Local residual"]
            self.assertEqual(len(after), 2)
            self.assertEqual(len(residuals), 2)
            for line in after:
                np.testing.assert_allclose(line.get_ydata() - line.get_xdata(), 15.)
            for line in residuals:
                np.testing.assert_allclose(line.get_ydata(), 15.)
        finally:
            figure.clear()
        self.assertEqual((self.project.root / "project.json").read_bytes(), before)
        unavailable = dict(data["corrections"][0], stage5_status="CONSENSUS_UNAVAILABLE",
                           proposed_focus_index=np.nan, zfit_failure_reasons="No validated PSF")
        figure = diagnostics.correction_overview(data["image"], [unavailable], "F01",
                                                 self.project.calibration.z_step_nm)
        try:
            self.assertTrue(any("Matching unavailable" in text.get_text()
                                for axis in figure.axes for text in axis.texts))
            self.assertFalse(any(line.get_label() == "After retained shift"
                                 for axis in figure.axes for line in axis.lines))
        finally:
            figure.clear()
        with patch.object(stages.np, "load", wraps=np.load) as load:
            selected = stages.load_fits(self.project, field="F02")
        self.assertEqual([row["base_name"] for row in selected], ["F02", "F02"])
        self.assertEqual([Path(call.args[0]).name for call in load.call_args_list],
                         ["curves_00002.npz", "curves_00003.npz"])

    def test_stage5_defaults_to_all_fov_curves_without_tiff_reads_or_refitting(self):
        self.through(4)
        stages.set_options(self.project, 5, dict(stages.options(self.project, 5), maximum_shift_nm=10.))
        stages.run_stage(self.project, 5)
        window = self.window()
        before = (self.project.root / "project.json").read_bytes()
        with patch.object(TiffPageCache, "frame", side_effect=AssertionError("Overview must not read TIFFs")):
            window.stage_tabs.setCurrentIndex(4)
            self.settle(window)
        data = window._last_payload
        self.assertEqual(data["correction_scope"], "overview")
        self.assertEqual({row["base_name"] for row in data["corrections"]}, {"F01", "F02"})
        self.assertEqual(len(data["corrections"]), 4)
        self.assertTrue(all(not row["frames"] for row in data["corrections"]))
        self.assertIsNone(data["image"])
        self.assertTrue(data["correction_png"].startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("All-FOV before/after overview", window.details[5].toPlainText())
        self.assertEqual((self.project.root / "project.json").read_bytes(), before)
        self.assertEqual(self.mocks[3].call_count, 1)
        folder = stages.directory(self.project, 5)
        self.assertTrue((folder / "05_zfit_before_after.png").is_file())
        self.assertTrue((folder / "05_zfit_before_after.pdf").read_bytes().startswith(b"%PDF"))
        curves = pd.read_csv(folder / "05_zfit_before_after_curves.csv")
        self.assertEqual(len(curves), 4 * 41)
        np.testing.assert_allclose(curves["retained_shift_nm"], 10.)
        np.testing.assert_allclose(curves["corrected_fitted_z_nm"] - curves["nominal_z_nm"], 15.)
        self.assertEqual(stages.previews(self.project, 5)[0]["role"], "overview")
        with self.assertRaisesRegex(ValueError, "Unknown correction report scope"):
            ViewReader().read(self.project, 5, None, None, False, None, lambda _: None, None,
                              correction_scope="invalid")

    def test_stage5_overview_and_fov_navigation_including_current_tiff_click_and_cache(self):
        self.through(6)
        window = self.window()
        window.show()
        window.stage_tabs.setCurrentIndex(4)
        self.settle(window)
        selected = window.tiff_list.currentItem()
        changes = QtTest.QSignalSpy(window.tiff_list.currentRowChanged)
        QtTest.QTest.mouseClick(window.tiff_list.viewport(), QtCore.Qt.LeftButton,
                               pos=window.tiff_list.visualItemRect(selected).center())
        self.settle(window)
        self.assertEqual(len(changes), 0)
        self.assertEqual(window._last_payload["correction_scope"], "field")
        self.assertEqual(window._last_payload["field"], "F01")
        self.assertEqual(len(window._last_payload["corrections"]), 2)
        with patch.object(window._view_reader, "read", wraps=window._view_reader.read) as read:
            window.correction_scope.setCurrentIndex(0)
            self.settle(window)
            self.assertEqual(window._last_payload["correction_scope"], "overview")
            self.assertEqual(len(window._last_payload["corrections"]), 4)
            window.correction_scope.setCurrentIndex(1)
            self.settle(window)
            self.assertEqual(window._last_payload["correction_scope"], "field")
            self.assertEqual(len(window._last_payload["corrections"]), 2)
            read.assert_not_called()
        window.correction_scope.setCurrentIndex(0)
        self.settle(window)
        window.tiff_list.setCurrentRow(1)
        self.settle(window)
        self.assertEqual(window._last_payload["correction_scope"], "field")
        self.assertEqual(window._last_payload["field"], "F02")
        self.assertTrue(all(row["base_name"] == "F02" for row in window._last_payload["corrections"]))
        window._stage_changed()
        self.settle(window)
        self.assertEqual(window.correction_scope.currentData(), "field")
        window.stage_tabs.setCurrentIndex(5)
        self.settle(window)
        window.stage_tabs.setCurrentIndex(4)
        self.settle(window)
        self.assertEqual(window._last_payload["correction_scope"], "overview")

    def test_stage7_enters_all_fov_overlay_after_export_but_preserves_on_page_choices(self):
        self.through(8)
        window = self.window()
        self.assertEqual(window.current_stage(), 8)
        window.stage_tabs.setCurrentIndex(6)
        self.settle(window)
        self.assertTrue(window.all_fovs.isChecked())
        self.assertEqual(len(window._last_payload["overlay"]), 4)
        window.tiff_list.setCurrentRow(1)
        self.settle(window)
        self.assertFalse(window.all_fovs.isChecked())
        self.assertEqual(len(window._last_payload["overlay"]), 2)
        self.assertTrue(all(row["base_name"] == "F02" for row, _ in window._last_payload["overlay"]))
        window._stage_changed()
        self.settle(window)
        self.assertFalse(window.all_fovs.isChecked())
        window.stage_tabs.setCurrentIndex(7)
        self.settle(window)
        window.stage_tabs.setCurrentIndex(6)
        self.settle(window)
        self.assertTrue(window.all_fovs.isChecked())
        self.assertEqual(len(window._last_payload["overlay"]), 4)

    def test_legacy_calibration_overview_uses_applied_shift_not_unclipped_proposal(self):
        self.through(3)

        def excessive_shift(*args, **kwargs):
            return [dict(row, zfix_proposed_shift_nm=1000.) for row in self.fit(*args, **kwargs)]

        self.mocks[3].side_effect = excessive_shift
        pipeline.calibrate(self.project)
        entry = next(row for row in self.project.manifest["calibration_previews"]
                     if row.get("role") == "overview")
        curves = pd.read_csv((self.project.root / entry["path"]).with_name("05_zfit_before_after_curves.csv"))
        np.testing.assert_allclose(curves["retained_shift_nm"], 750.)
        np.testing.assert_allclose(curves["corrected_fitted_z_nm"] - curves["nominal_z_nm"], -725.)

    def test_spatial_decision_filter_updates_overlay_lists_and_empty_selection(self):
        self.through(6)
        self.project.save_review(("F01", 0), "final", "reject", 19.5, "", "tester")
        self.project.save_review(("F02", 1), "final", "needs_review", 20., "", "tester")
        window = self.window()
        window.show()
        window.stage_tabs.setCurrentIndex(6)
        window.all_fovs.setChecked(True)
        self.settle(window)
        self.assertEqual(len(window.field_canvas.picks), 4)
        for value, expected in (("accept", 2), ("reject", 1), ("all", 4), ("accept", 2)):
            window.spatial_filter.setCurrentIndex(window.spatial_filter.findData(value))
            self.settle(window)
            self.assertEqual(len(window.field_canvas.picks), expected)
            self.assertEqual(window.table.rowCount(), expected)
            if value != "all":
                self.assertTrue(window.filtered["effective_decision"].eq(value).all())
        self.assertEqual(window.current_key, ("F01", 1))
        window.spatial_filter.setCurrentIndex(window.spatial_filter.findData("reject"))
        window.tiff_list.setCurrentRow(1)
        self.settle(window)
        self.assertEqual(window.table.rowCount(), 0)
        self.assertEqual(window.roi_choice.count(), 0)
        self.assertEqual(len(window.field_canvas.picks), 0)
        self.assertIsNone(window.current_key)
        self.assertIsNone(window.current_row)
        self.assertEqual(len(window.strip.figure.axes), 0)
        window.all_fovs.setChecked(True)
        self.settle(window)
        self.assertEqual(window.current_key, ("F01", 0))
        self.assertEqual(window.tiff_list.currentRow(), 0)
        self.assertEqual(window._roi_key(), ("F01", 0))
        self.assertEqual(window.table.rowCount(), 1)
        self.assertTrue(window.all_fovs.isChecked())
        self.assertEqual(window.spatial_filter.currentData(), "reject")
        self.assertNotIn("Could not load", window.log.toPlainText())

    def test_parameter_help_gallery_and_psf_display_range(self):
        self.through(6)
        window = self.window()
        for stage, specs in stages.PARAMETERS.items():
            for spec in specs:
                self.assertGreater(len(window.parameter_help[stage, spec.key].toolTip()), 40)
        self.assertIn("All compatible inliers", stages.PARAMETER_HELP["minimum_inliers"])
        window.stage_tabs.setCurrentIndex(3)
        self.settle(window)
        self.assertEqual(window.gallery4.count(), 4)
        z = np.arange(-2850, 2851, 50)
        psf = {"spline": {"z_axis_nm": z, "psf_volume": np.ones((len(z), 9, 9)),
                          "support_counts": np.full(len(z), 4)}}
        window.psf_canvas.psf(psf, "slices")
        for axis in window.psf_canvas.figure.axes:
            self.assertLessEqual(abs(float(axis.get_title().split()[0])), 2000)
        window.psf_canvas.psf(psf, "support")
        self.assertEqual(window.psf_canvas.figure.axes[0].get_xlim(), (-2000, 2000))
        self.assertEqual(window.psf_canvas.figure.axes[0].get_ylim()[0], 0)
        self.assertEqual(window.psf_canvas.figure.axes[0].get_title(),
                         "Shared depth coverage, not brightness")
        self.assertEqual(len(window.psf_canvas.figure.texts), 0)
        self.assertEqual(psf["spline"]["z_axis_nm"][0], -2850)
        limits = {}
        save = diagnostics._save
        def capture_support(figure, root, path, *args):
            if path.name == "support_preview.png":
                limits["support"] = figure.axes[0].get_ylim()
            return save(figure, root, path, *args)
        folder = self.root / "support_axis_evidence"
        folder.mkdir()
        with patch.object(diagnostics, "_save", side_effect=capture_support):
            entries = diagnostics.calibration_evidence(
                self.root, folder, dict(psf, validation={"status": "SYNTHETIC_TEST"}),
                [], [], (4,), flat=True)
        self.assertEqual(limits["support"][0], 0)
        self.assertTrue(all((self.root / entry["path"]).is_file() for entry in entries))

    def test_psf_controls_preview_persistence_and_dependent_invalidation(self):
        self.through(8)
        window = self.window()
        window.stage_tabs.setCurrentIndex(3)
        self.settle(window)
        self.assertEqual(window.parameters[4]["aggregation"].currentData(), "mean")
        self.assertEqual(window.parameters[4]["half_window_frames"].value(), 40)
        window.parameters[4]["aggregation"].setCurrentIndex(1)
        window.parameters[4]["half_window_frames"].setValue(25)
        values = window._values(4)
        self.assertEqual(values["aggregation"], "median")
        self.assertEqual(values["half_window_frames"], 25)
        before = copy.deepcopy(self.project.manifest)
        preview = stages.preview_stage(self.project, 4, values, self.root / "psf_preview")
        self.assertEqual(self.project.manifest, before)
        preview_psf = stages.load_consensus(preview["project"])["spline"]
        self.assertEqual(preview_psf["aggregation"], "median")
        self.assertEqual(preview_psf["half_window_frames"], 25)
        self.assertEqual(preview_psf["psf_volume"].shape[0], 51)
        stages.set_options(self.project, 4, values)
        self.assertEqual(stages.status(self.project, 3), "Complete")
        for stage in (4, 5, 6, 7, 8):
            self.assertEqual(stages.status(self.project, stage), "Needs rerun")
        stages.run_stage(self.project, 4)
        saved = stages.load_consensus(self.project)["spline"]
        self.assertEqual(saved["aggregation"], "median")
        self.assertEqual(saved["half_window_frames"], 25)
        window.load_project(DatasetProject.open(self.project.root))
        self.settle(window)
        self.assertEqual(window.parameters[4]["aggregation"].currentData(), "median")
        self.assertEqual(window.parameters[4]["half_window_frames"].value(), 25)
        with self.assertRaisesRegex(ValueError, "must be one of"):
            stages.set_options(self.project, 4, dict(values, aggregation="average"))
        with self.assertRaisesRegex(ValueError, "integer"):
            stages.set_options(self.project, 4, dict(values, half_window_frames=25.5))
        self.assertEqual(stages.options(self.project, 4), values)

    def test_typical_is_third_choice_and_uses_one_reference_source_after_reopening(self):
        self.through(6)
        window = self.window()
        self.assertEqual([window.parameters[4]["aggregation"].itemText(index) for index in range(3)],
                         ["Mean", "Median", "Typical"])
        settings = dict(stages.options(self.project, 4), aggregation="medoid")
        stages.set_options(self.project, 4, settings)
        stages.run_stage(self.project, 4)
        reopened = DatasetProject.open(self.project.root)
        window.load_project(reopened)
        window.stage_tabs.setCurrentIndex(3)
        self.settle(window)
        self.assertEqual(window.parameters[4]["aggregation"].currentText(), "Typical")
        self.assertEqual(window.parameters[4]["per_depth_correlation_minimum"].value(), .75)
        self.assertIn("One whole measured ROI", window.psf_explanation.text())
        np.testing.assert_array_equal(stages.load_consensus(reopened)["spline"]["support_counts"], np.ones(81))
        window.preview_choices[4].setCurrentIndex(2)
        self.assertEqual(window.psf_canvas.figure.axes[0].get_title(), "Shape agreement at each depth")

    def test_psf_browser_shows_all_categories_and_shared_depth_without_clamping(self):
        self.through(4)
        path = stages.directory(self.project, 4) / "04_calibration_candidates.csv"
        candidates = pd.read_csv(path)
        candidates.loc[1, ["consensus_inlier", "selection_status", "selection_reason"]] = [
            0, "outlier", "Different middle-frame shape"]
        candidates.loc[2, ["consensus_inlier", "selection_status", "selection_reason"]] = [
            0, "ineligible", "Incomplete depth coverage"]
        candidates.to_csv(path, index=False)
        window = self.window()
        window.stage_tabs.setCurrentIndex(3)
        self.settle(window)
        self.assertEqual(window.gallery4.count(), 4)
        self.assertEqual(window._last_payload["gallery_counts"],
                         dict(inlier=2, outlier=1, ineligible=1, pending=0))
        self.assertTrue(window.gallery4.item(0).font().bold())
        window.psf_filter.setCurrentIndex(window.psf_filter.findData("outlier"))
        self.settle(window)
        self.assertEqual(window.gallery4.count(), 1)
        self.assertEqual(window.current_key, ("F01", 1))
        self.assertEqual(window.gallery4.currentItem().data(QtCore.Qt.UserRole), ("F01", 1))
        self.assertIn("Different middle-frame shape", window.gallery4.item(0).toolTip())
        window.psf_filter.setCurrentIndex(window.psf_filter.findData("ineligible"))
        self.settle(window)
        self.assertEqual(window.current_key, ("F02", 0))
        self.assertEqual(window._last_payload["field"], "F02")
        with patch.object(TiffPageCache, "frame", side_effect=AssertionError("Must not substitute an end frame")):
            window.psf_depth.setValue(40)
            self.settle(window)
        self.assertIsNone(window._last_payload["gallery"][0][0])
        self.assertIn("No acquired plane", window.gallery4.item(0).text())
        self.assertEqual(window._last_payload["depth_offset"], 40)
        self.assertIn("+2000 nm", window.psf_depth_label.text())
        window.psf_depth.setValue(0)
        window.psf_filter.setCurrentIndex(0)
        self.settle(window)
        self.assertEqual(window.gallery4.count(), 4)
        self.assertTrue(all(entry[0] is not None for entry in window._last_payload["gallery"]))
        window.psf_filter.setCurrentIndex(window.psf_filter.findData("outlier"))
        self.settle(window)
        self.assertEqual(window.gallery4.count(), 1)

    def test_shared_psf_depth_interpolates_fractional_focus_between_acquired_planes(self):
        self.through(3)
        self.project.save_review(("F01", 0), "stage3", "accept", 19.5)
        original = TiffPageCache.frame
        with patch.object(TiffPageCache, "frame", autospec=True, side_effect=original) as frame:
            result = ViewReader().read(
                self.project, 4, self.project.source_paths[0], ("F01", 0), False, 2,
                lambda text: None, lambda: False)
        indices = [call.args[2] for call in frame.call_args_list]
        self.assertEqual(indices[:2], [21, 22])
        self.assertTrue(all(index == 22 for index in indices[2:]))
        self.assertEqual(len(result["gallery"]), 4)
        self.assertIn("Saved reference: unavailable", result["details"][0])

    def test_older_whole_stack_only_reference_requires_rerun_without_changing_files(self):
        self.through(8)
        settings = self.project.manifest["stages"]["4"]["settings"]
        settings.pop("per_depth_correlation_minimum")
        path = stages.directory(self.project, 4) / "04_consensus_psf.npz"
        original = path.read_bytes()
        for stage in range(4, 9):
            self.assertEqual(stages.status(self.project, stage), "Needs rerun")
        self.assertEqual(path.read_bytes(), original)

    def test_historical_variable_coverage_psf_requires_rerun_without_rewriting(self):
        self.through(8)
        old = {"minimum_inliers": 3, "correlation_minimum": .75, "support_fraction": .5}
        self.project.manifest.setdefault("stage_options", {})["4"] = dict(old)
        self.project.manifest["stages"]["4"]["settings"] = dict(old)
        before = copy.deepcopy(self.project.manifest)
        path = stages.directory(self.project, 4) / "04_consensus_psf.npz"
        original = path.read_bytes()
        self.assertEqual(stages.options(self.project, 4)["aggregation"], "mean")
        self.assertNotIn("support_fraction", stages.options(self.project, 4))
        for stage in (4, 5, 6, 7, 8):
            self.assertEqual(stages.status(self.project, stage), "Needs rerun")
        self.assertEqual(self.project.manifest, before)
        self.assertEqual(path.read_bytes(), original)

    def test_fixed_cohort_plot_uses_saved_method_and_requested_depth_interval(self):
        self.through(4)
        window = self.window()
        z = np.arange(-60, 61) * 50.
        psf = {"spline": {"psf_volume": np.ones((len(z), 9, 9)) / 81,
                          "z_axis_nm": z, "support_counts": np.full(len(z), 4),
                          "aggregation": "median", "half_window_frames": 60,
                          "fixed_cohort": True}}
        window.psf_canvas.psf(psf, "support")
        axis = window.psf_canvas.figure.axes[0]
        self.assertEqual(axis.get_xlim(), (-3000, 3000))
        self.assertEqual(axis.get_ylim()[0], 0)
        self.assertIn("Median", axis.get_title())
        window.psf_canvas.figure.set_size_inches(4.8, 2.3)
        window.psf_canvas.draw()
        renderer = window.psf_canvas.get_renderer()
        for artist in (axis.xaxis, axis.yaxis, axis.title):
            bounds = artist.get_tightbbox(renderer)
            self.assertIsNotNone(bounds)
            self.assertTrue(window.psf_canvas.figure.bbox.contains(bounds.x0, bounds.y0), str(artist))
            self.assertTrue(window.psf_canvas.figure.bbox.contains(bounds.x1, bounds.y1), str(artist))
        window.psf_canvas.psf(psf, "slices")
        titles = [axis.get_title() for axis in window.psf_canvas.figure.axes]
        self.assertEqual(titles[0], "-3000 nm")
        self.assertEqual(titles[-1], "3000 nm")

    def test_legacy_calibration_uses_the_same_psf_settings(self):
        self.through(3)
        settings = dict(stages.options(self.project, 4), aggregation="median", half_window_frames=25)
        stages.set_options(self.project, 4, settings)
        pipeline.calibrate(self.project)
        self.assertEqual(self.mocks[2].call_args.kwargs, settings)
        self.assertEqual(self.project.manifest["calibration_psf_settings"], settings)
        self.assertEqual(stages.load_consensus(self.project)["spline"]["aggregation"], "median")

    def test_spatial_detail_button_transfers_exact_alias_fov_dna_and_saved_fractional_focus(self):
        self.through(6)
        self.project.save_review(("F02", 1), "final", "accept", 18.5, "saved focus", "tester")
        aliases = self.root / "source_aliases"
        aliases.mkdir()
        original = self.project.source_paths
        paths = [aliases / name for name in ("scan_alpha.tif", "scan_beta.tif")]
        for alias, target in zip(paths, original):
            alias.symlink_to(target)
        self.project.manifest.update(
            source_folder=str(aliases), source_files=[str(path) for path in paths],
            source_targets={str(alias): str(target.resolve()) for alias, target in zip(paths, original)})
        signature = stages.source_signature(self.project)
        for saved in self.project.manifest["stages"].values():
            saved["source_signature"] = signature
        self.project._write_manifest()
        window = self.window()
        window.stage_tabs.setCurrentIndex(5)
        self.settle(window)
        window.focus.setValue(10.75)
        self.settle(window)
        window.stage_tabs.setCurrentIndex(6)
        window.all_fovs.setChecked(True)
        self.settle(window)
        window.table.selectRow(3)
        self.settle(window)
        self.assertEqual(window.current_key, ("F02", 1))
        self.assertEqual(window.tiff_list.currentRow(), 1)
        self.assertTrue(window.spatial_edit_button.isEnabled())
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.spatial_edit_button.click()
            self.settle(window)
            warning.assert_not_called()
        self.assertEqual(window.current_stage(), 6)
        self.assertEqual(window.current_key, ("F02", 1))
        self.assertEqual(window._roi_key(), ("F02", 1))
        self.assertEqual(window.tiff_list.currentRow(), 1)
        self.assertEqual(window.table.item(window.table.currentRow(), 0).data(QtCore.Qt.UserRole), ("F02", 1))
        self.assertEqual(window.focus.value(), 19.5)
        self.assertEqual(window._last_payload["row"]["display_focus_index"], 18.5)
        self.assertEqual(window._last_payload["image_title"], "F02 · source plane 19")
        self.assertEqual(window._last_payload["source"], paths[1])

    def test_spatial_quick_final_decisions_preserve_focus_notes_audit_and_stale_export(self):
        self.through(6)
        self.project.save_review(("F02", 1), "final", "accept", 18.5, "retain audit note", "tester")
        exported = stages.run_stage(self.project, 8)["export"]["root"]
        self.assertEqual(stages.status(self.project, 8), "Complete")
        snapshots = set((self.project.root / "review").glob("final_*.csv"))
        counts = [mock.call_count for mock in self.mocks]
        window = self.window()
        window.stage_tabs.setCurrentIndex(6)
        window.all_fovs.setChecked(True)
        self.settle(window)
        window.table.selectRow(3)
        self.settle(window)
        for decision in ("reject", "accept"):
            self.assertTrue(window.spatial_decision_buttons[decision].isEnabled())
            with patch.object(QtWidgets.QMessageBox, "warning") as warning:
                window.spatial_decision_buttons[decision].click()
                self.settle(window)
                warning.assert_not_called()
            row = self.project.rows("final").query("base_name == 'F02' and candidate_id == 1").iloc[0]
            self.assertEqual(row["effective_decision"], decision)
            self.assertEqual(row["display_focus_index"], 18.5)
            self.assertEqual(row["human_note"], "retain audit note")
            self.assertEqual(row["decision_source"], "human")
            self.assertEqual(window.current_stage(), 7)
            self.assertEqual(window.current_key, ("F02", 1))
            self.assertEqual(stages.status(self.project, 6), "Complete")
            self.assertEqual(stages.status(self.project, 8), "Needs rerun")
        after = set((self.project.root / "review").glob("final_*.csv"))
        self.assertTrue(snapshots < after)
        self.assertEqual(len(after), len(snapshots) + 2)
        self.assertTrue((Path(exported) / "data_train/label.txt").is_file())
        self.assertEqual(counts, [mock.call_count for mock in self.mocks])
        window.next_dataset_button.click()
        self.settle(window)
        self.assertEqual(window.current_stage(), 8)
        self.assertTrue(window.run_next_button.isEnabled())

    def test_spatial_initial_only_acceptance_requires_correction_before_final_export(self):
        self.through(3)
        self.project.save_review(("F01", 0), "stage3", "reject", 20., "initial audit", "tester")
        for stage in (4, 5, 6):
            stages.run_stage(self.project, stage)
        window = self.window()
        window.all_fovs.setChecked(True)
        self.settle(window)
        window._select_view_key("F01", 0)
        self.settle(window)
        self.assertFalse(window.current_row["has_final_review"])
        self.assertIn("stage 3", window.spatial_edit_button.text())
        window.spatial_decision_buttons["accept"].click()
        self.settle(window)
        row = self.project.rows("final").query("base_name == 'F01' and candidate_id == 0").iloc[0]
        self.assertFalse(row["has_final_review"])
        self.assertEqual(row["stage3_decision"], "accept")
        self.assertEqual(row["display_focus_index"], 20.)
        self.assertEqual(row["stage3_note"], "initial audit")
        self.assertEqual(stages.status(self.project, 6), "Needs rerun")
        self.assertIn("Initial accept", window.table.item(window.table.currentRow(), 2).text())
        self.assertIn("rerun stages 4–6", window.metrics.text())
        window.spatial_edit_button.click()
        self.settle(window)
        self.assertEqual(window.current_stage(), 3)
        self.assertEqual(window.current_key, ("F01", 0))
        self.assertEqual(window.focus.value(), 21.)

    def test_review_frame_nudges_buttons_and_saved_notes_are_preserved(self):
        self.through(6)
        self.project.save_review(("F01", 0), "stage3", "accept", 20., "existing audit note", "tester")
        window = self.window()
        window.stage_tabs.setCurrentIndex(2)
        self.settle(window)
        window.nudge_buttons[-5].click()
        window.decision_buttons["reject"].click()
        self.settle(window)
        self.assertEqual(window.focus.value(), 16.)
        self.assertEqual(window.decision.currentData(), "reject")
        self.assertTrue(window._review_is_dirty())
        window.save_button.click()
        self.settle(window)
        row = self.project.stage3.iloc[0]
        self.assertEqual(row["stage3_decision"], "reject")
        self.assertEqual(row["stage3_human_focus_index"], 15.)
        self.assertEqual(row["stage3_note"], "existing audit note")
        self.assertFalse(window._review_is_dirty())

    def test_parameter_preview_is_isolated_until_explicit_run(self):
        self.through(6)
        window = self.window()
        window.stage_tabs.setCurrentIndex(2)
        self.settle(window)
        manifest = (self.project.root / "project.json").read_bytes()
        labels = self.project.stage3.copy()
        versions = list((self.project.root / "stages").iterdir())
        window.parameters[3]["minimum_track_points"].setValue(42)
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.preview_button.click()
            self.settle(window)
            warning.assert_not_called()
        self.assertIsNotNone(window._preview_project)
        self.assertEqual(window._preview_project.stage3["stage3_decision"].eq("reject").sum(), 4)
        self.assertIn("PREVIEW ONLY", window.details[3].toPlainText())
        self.assertFalse(window.save_button.isEnabled())
        self.assertTrue(window.run_next_button.isEnabled())
        pd.testing.assert_frame_equal(labels, self.project.stage3)
        self.assertEqual((self.project.root / "project.json").read_bytes(), manifest)
        self.assertEqual(list((self.project.root / "stages").iterdir()), versions)
        window.saved_button.click()
        self.settle(window)
        self.assertIsNone(window._preview_project)
        self.assertEqual(window.table.item(0, 2).text(), "Accept")

    def test_failed_parameter_preview_does_not_mark_saved_stage_failed(self):
        self.through(6)
        window = self.window()
        window.stage_tabs.setCurrentIndex(3)
        self.settle(window)
        manifest = (self.project.root / "project.json").read_bytes()
        self.mocks[2].side_effect = ValueError("Synthetic preview failure")
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.preview_button.click()
            self.settle(window)
            warning.assert_called_once()
        self.assertEqual((self.project.root / "project.json").read_bytes(), manifest)
        self.assertNotIn("stage_error", self.project.manifest)

    def test_split_table_checkboxes_export_all_labels_then_open_stage_eight(self):
        self.through(6)
        window = self.window()
        window.stage_tabs.setCurrentIndex(7)
        self.settle(window)
        window.split_table.item(1, 4).setCheckState(QtCore.Qt.Checked)
        self.settle(window)
        self.assertTrue(window.run_next_button.isEnabled())
        self.assertEqual(self.project.manifest["splits"], {"F01": "train", "F02": "test"})
        self.assertEqual(window.split_table.item(1, 3).checkState(), QtCore.Qt.Unchecked)
        self.assertIn("Train: 1 FOVs", window.export_summary.toPlainText())
        self.assertIn("Test: 1 FOVs", window.export_summary.toPlainText())
        counts = [mock.call_count for mock in self.mocks]
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.run_next_button.click()
            self.settle(window)
            warning.assert_not_called()
        self.assertEqual(window.current_stage(), 8)
        self.assertEqual([mock.call_count for mock in self.mocks], counts)
        root = Path(window.dataset_path.text())
        self.assertEqual(len(list((root / "data_train/clean").glob("*.mat"))), 82)
        self.assertEqual(len(list((root / "data_test/clean").glob("*.mat"))), 82)

    def test_allocation_preview_is_read_only_until_saved_results_are_restored(self):
        self.through(6)
        window = self.window()
        window.stage_tabs.setCurrentIndex(7)
        self.settle(window)
        before = (self.project.root / "project.json").read_bytes()
        window.preview_button.click()
        self.settle(window)
        self.assertIsNotNone(window._preview_project)
        self.assertFalse(window.split_table.isEnabled())
        self.assertEqual((self.project.root / "project.json").read_bytes(), before)
        window.saved_button.click()
        self.settle(window)
        self.assertTrue(window.split_table.isEnabled())
        self.assertIsNone(window._preview_project)
        self.assertTrue(window.run_next_button.isEnabled())

    def test_preview_retains_the_same_manual_overrides_as_a_saved_filter_rerun(self):
        self.through(3)
        self.project.save_review(("F01", 0), "stage3", "accept", 19.5, "retained", "tester")
        before = (self.project.root / "project.json").read_bytes()
        settings = dict(stages.options(self.project, 3), minimum_track_points=42)
        with TemporaryDirectory() as destination:
            result = stages.preview_stage(self.project, 3, settings, destination)
            rows = result["project"].stage3
            self.assertEqual(rows["stage3_decision"].eq("accept").sum(), 1)
            self.assertEqual(rows.iloc[0]["initial_focus_index"], 19.5)
        self.assertEqual((self.project.root / "project.json").read_bytes(), before)

    def test_lightweight_launcher_imports_before_numerical_libraries(self):
        result = subprocess.run(
            [sys.executable, "-c", "import sys; import gpp_dataset_preparations.launcher; "
             "assert 'numpy' not in sys.modules; assert 'pandas' not in sys.modules; "
             "assert 'matplotlib' not in sys.modules"],
            capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)


class ZFitOverviewTests(unittest.TestCase):
    @staticmethod
    def row(candidate=0, **changes):
        expected = np.arange(-44, 45, dtype=float) * 50
        return dict(dict(base_name=f"F{candidate % 5 + 1:02d}", candidate_id=candidate,
                         expected_z_nm=expected, zfit_curve_nm=expected + 25,
                         stage5_status="ZFIX_COMPUTED", proposed_focus_index=19.8,
                         proposed_retained_shift_nm=10., zfix_proposed_shift_nm=25.), **changes)

    def test_all_curves_are_paired_without_truncation_or_refitting_and_share_physical_axes(self):
        rows = [self.row(index) for index in range(55)]
        rows[0]["zfit_curve_nm"][44] = np.nan
        figure, source = diagnostics.zfit_before_after(rows, 50)
        try:
            self.assertEqual(len(figure.axes), 2)
            for axis in figure.axes:
                self.assertEqual(len(axis.lines), 56)
                self.assertEqual(axis.get_xlim(), (-2000, 2000))
                self.assertEqual(axis.get_ylim(), (-2000, 2000))
            for before, after in zip(figure.axes[0].lines[1:], figure.axes[1].lines[1:]):
                np.testing.assert_array_equal(before.get_xdata(), after.get_xdata())
                difference = before.get_ydata() - after.get_ydata()
                np.testing.assert_allclose(difference[np.isfinite(difference)], 10.)
                self.assertEqual(before.get_color(), after.get_color())
                self.assertEqual(before.get_label(), after.get_label())
            self.assertTrue(np.isnan(figure.axes[0].lines[1].get_ydata()[44]))
            self.assertTrue(np.isnan(figure.axes[1].lines[1].get_ydata()[44]))
            self.assertEqual(len(source.drop_duplicates(["base_name", "candidate_id"])), 55)
            self.assertEqual(len(source), 55 * 89)
            np.testing.assert_allclose((source["fitted_z_nm"] - source["corrected_fitted_z_nm"]).dropna(), 10.)
            np.testing.assert_array_equal(np.isfinite(source["fitted_z_nm"]),
                                          np.isfinite(source["corrected_fitted_z_nm"]))
            self.assertEqual(set(source["curve_status"]), {"corrected"})
        finally:
            figure.clear()

    def test_missing_corrections_are_explicitly_uncorrected_not_successful_zero_shifts(self):
        rows = [
            self.row(),
            self.row(1, stage5_status="CONSENSUS_UNAVAILABLE"),
            self.row(2, proposed_retained_shift_nm=np.nan),
            self.row(3, proposed_focus_index=np.nan),
            self.row(4, zfit_curve_nm=np.arange(3)),
            self.row(5, expected_z_nm=np.array([]), zfit_curve_nm=np.array([])),
            self.row(6, zfit_curve_nm=np.full(89, np.nan)),
        ]
        figure, source = diagnostics.zfit_before_after(rows, 50)
        try:
            summary = "\n".join(text.get_text() for text in figure.texts)
            self.assertIn("7 DNA · 1 corrected · 3 uncorrected · 3 missing/invalid saved curves", summary)
            self.assertIn("Dashed ROI traces", summary)
            uncorrected = source[source["curve_status"] == "uncorrected"]
            self.assertTrue(uncorrected["corrected_fitted_z_nm"].isna().all())
            self.assertTrue(uncorrected["retained_shift_nm"].isna().all())
            self.assertTrue(uncorrected["reason"].str.contains("No saved retained correction").all())
            self.assertEqual(len(source.drop_duplicates(["base_name", "candidate_id"])), 7)
            lines = [line for line in figure.axes[1].lines if "uncorrected" in line.get_label()]
            self.assertEqual(len(lines), 3)
            for line in lines:
                self.assertEqual(line.get_linestyle(), "--")
                np.testing.assert_allclose((line.get_ydata() - line.get_xdata())[4:-4], 25.)
        finally:
            figure.clear()

    def test_legend_identifies_every_roi_and_is_below_plots_without_pooling_corrections(self):
        rows = [self.row(index, base_name="F01", proposed_retained_shift_nm=float(index))
                for index in range(55)]
        figure, source = diagnostics.zfit_before_after(rows, 50)
        try:
            figure.canvas.draw()
            legend = figure.legends[0]
            self.assertEqual({text.get_text() for text in legend.get_texts()},
                             {f"F01 B{index:02d}" for index in range(55)} | {"Nominal z"})
            self.assertEqual(len({line.get_color() for line in figure.axes[0].lines[1:]}), 55)
            for index in range(55):
                samples = source[source["candidate_id"] == index]
                np.testing.assert_allclose(samples["retained_shift_nm"], index)
                np.testing.assert_allclose(samples["corrected_fitted_z_nm"] - samples["nominal_z_nm"], 25 - index)
            renderer = figure.canvas.get_renderer()
            self.assertLess(legend.get_window_extent(renderer).y1,
                            min(axis.get_tightbbox(renderer).y0 for axis in figure.axes))
            for axis in figure.axes:
                for text in figure.texts:
                    self.assertFalse(axis.title.get_window_extent(renderer).overlaps(
                        text.get_window_extent(renderer)))
        finally:
            figure.clear()

    def test_empty_and_malformed_curves_and_custom_acquisition_step(self):
        figure, source = diagnostics.zfit_before_after([], 50)
        try:
            self.assertTrue(source.empty)
            self.assertTrue(all(any("No drawable saved fits" in text.get_text() for text in axis.texts)
                                for axis in figure.axes))
        finally:
            figure.clear()
        figure, source = diagnostics.zfit_before_after([self.row(zfit_curve_nm=np.ones((89, 1)))], 25)
        try:
            self.assertEqual(figure.axes[0].get_xlim(), (-1000, 1000))
            self.assertEqual(source.iloc[0]["curve_status"], "curves_unavailable")
            self.assertIn("inconsistent", source.iloc[0]["reason"])
        finally:
            figure.clear()
        for invalid in (0, -50, np.nan):
            with self.assertRaisesRegex(ValueError, "positive"):
                diagnostics.zfit_before_after([], invalid)


class PSFReferenceTests(unittest.TestCase):
    @staticmethod
    def stack(value=1., frames=9):
        stack = np.zeros((frames, 5, 5))
        stack[:, 2, 1] = value
        stack[:, 2, 3] = 10 - value
        return stack

    def test_mean_and_median_use_exactly_the_same_complete_cohort(self):
        stacks = [self.stack(value) for value in (1., 2., 9.)]
        for method, expected in (("mean", .4), ("median", .2)):
            with self.subTest(method=method):
                result = calibration.build_consensus_spline(
                    stacks, [0, 1, 2], half_window_frames=2,
                    aggregation=method, smooth_sigma=0)
                self.assertEqual(result["psf_volume"].shape, (5, 5, 5))
                np.testing.assert_array_equal(result["z_axis_nm"], [-100, -50, 0, 50, 100])
                np.testing.assert_array_equal(result["support_counts"], np.full(5, 3))
                np.testing.assert_allclose(result["psf_volume"][:, 2, 1], expected)
                np.testing.assert_allclose(result["psf_volume"][:, 2, 3], 1 - expected)
                np.testing.assert_allclose(result["psf_volume"].sum(axis=(1, 2)), 1)
                self.assertEqual(result["aggregation"], method)
                self.assertTrue(result["fixed_cohort"])

    def test_missing_data_inside_interval_is_rejected_not_silently_omitted(self):
        stacks = [self.stack() for _ in range(3)]
        stacks[2][2] = np.nan
        for method in ("mean", "median"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "every requested depth"):
                calibration.build_consensus_spline(
                    stacks, [0, 1, 2], half_window_frames=2, aggregation=method)
        stacks[2] = self.stack()
        stacks[2][0] = np.nan
        result = calibration.build_consensus_spline(stacks, [0, 1, 2], half_window_frames=2)
        np.testing.assert_array_equal(result["support_counts"], np.full(5, 3))
        with self.assertRaisesRegex(ValueError, "cover"):
            calibration.build_consensus_spline(stacks, [0, 1, 2], half_window_frames=5)

    def test_minimum_plane_support_is_not_the_complete_cohort_size(self):
        pairs = [calibration.align_stack_to_focus(self.stack(frames=41), focus, output_frames=41)
                 for focus in [20] * 37 + [19] * 9 + [21] * 9]
        counts = np.stack([valid for _, valid in pairs]).sum(axis=0)
        self.assertEqual(counts.min(), 46)
        self.assertEqual(counts.max(), 55)
        stacks = [stack for stack, _ in pairs]
        selection = algorithms.select_densest_consensus_cluster(stacks, central_half_window=20)
        self.assertEqual(selection["inlier_indices"], list(range(37)))
        result = calibration.build_consensus_spline(
            stacks, selection["inlier_indices"], half_window_frames=20)
        np.testing.assert_array_equal(result["support_counts"], np.full(41, 37))

    def test_compatibility_checks_the_whole_requested_stack(self):
        stacks = [self.stack() for _ in range(4)]
        stacks[3][:2] = self.stack(9., frames=2)
        stacks[3][-2:] = self.stack(9., frames=2)
        central = algorithms.select_densest_consensus_cluster(stacks, central_half_window=2)
        whole = algorithms.select_densest_consensus_cluster(stacks, central_half_window=4)
        self.assertEqual(central["inlier_indices"], [0, 1, 2, 3])
        self.assertEqual(whole["inlier_indices"], [0, 1, 2])

    def test_real_heldout_fitting_and_saved_provenance_match_each_method(self):
        yy, xx = np.mgrid[-4:5, -4:5]
        raw = np.stack([1 + np.exp(-((xx - .4 * z) ** 2 + yy ** 2) / 2)
                        for z in range(-4, 5)])
        fields = {"F01": {"candidates": [
            dict(base_name="F01", candidate_id=index, tif_path="synthetic.tif",
                 x=4., y=4., initial_focus_index=4.) for index in range(3)]}}
        for method in ("mean", "median", "medoid"):
            with self.subTest(method=method), TemporaryDirectory() as temporary:
                with patch.object(algorithms.tifffile, "imread", return_value=raw), \
                        patch.object(algorithms.prep, "_crop_bead_stack_for_zfit", return_value=raw), \
                        patch.object(algorithms, "build_consensus_spline",
                                     wraps=calibration.build_consensus_spline) as build:
                    result = algorithms.build_stage4_consensus(
                        fields, Path(temporary), half_window_frames=2, aggregation=method)
                self.assertTrue(result["passed"], result["validation"])
                self.assertEqual(result["validation"]["heldout_pass_fraction"], 1.)
                self.assertEqual(result["validation"]["heldout_median_abs_error_nm"], 0.)
                self.assertEqual(build.call_count, 4)
                for call in build.call_args_list:
                    self.assertEqual(call.kwargs["aggregation"], method)
                    self.assertEqual(call.kwargs["half_window_frames"], 2)
                self.assertTrue(all(len(call.args[1]) == 2 for call in build.call_args_list[:-1]))
                self.assertEqual(build.call_args_list[-1].args[1], [0, 1, 2])
                with np.load(Path(temporary) / "04_consensus_psf.npz", allow_pickle=False) as saved:
                    self.assertEqual(saved["aggregation"].item(), method)
                    self.assertEqual(saved["half_window_frames"].item(), 2)
                    self.assertEqual(saved["psf_volume"].shape, (5, 9, 9))
                    np.testing.assert_array_equal(saved["support_counts"], np.full(5, 1 if method == "medoid" else 3))
                    self.assertEqual(len(saved["inlier_sources"]), 3)
                    self.assertEqual(len(saved["reference_sources"]), 1 if method == "medoid" else 3)
                heldout = pd.read_csv(Path(temporary) / "04_heldout_zfit.csv")
                for row in heldout.to_dict("records"):
                    self.assertNotIn(row["source"], row["reference_sources"].split("|"))

    def test_insufficient_complete_stacks_report_failure_without_a_reference(self):
        fields = {"F01": {"candidates": [
            dict(base_name="F01", candidate_id=index, tif_path="synthetic.tif",
                 x=2., y=2., initial_focus_index=4.) for index in range(3)]}}
        raw = self.stack()
        with TemporaryDirectory() as temporary, \
                patch.object(algorithms.tifffile, "imread", return_value=raw), \
                patch.object(algorithms.prep, "_crop_bead_stack_for_zfit", return_value=raw):
            result = algorithms.build_stage4_consensus(
                fields, Path(temporary), half_window_frames=5)
            self.assertFalse(result["passed"])
            self.assertEqual(result["validation"]["status"], "INSUFFICIENT_COMPLETE_PSFS")
            self.assertIn("Reduce", result["validation"]["message"])
            self.assertFalse((Path(temporary) / "04_consensus_psf.npz").exists())
            candidates = pd.read_csv(Path(temporary) / "04_calibration_candidates.csv")
            self.assertEqual(candidates["reference_complete"].sum(), 0)

    def test_each_depth_and_middle_must_agree_even_when_whole_stack_correlation_is_high(self):
        stacks = [self.stack(value=8., frames=81) for _ in range(4)]
        stacks[3][40] = self.stack(value=2., frames=1)[0]
        for method in ("mean", "median", "medoid"):
            result = algorithms.select_densest_consensus_cluster(
                stacks, central_half_window=40, aggregation=method)
            self.assertEqual(result["inlier_indices"], [0, 1, 2])
            self.assertGreater(result["pairwise_correlation"][0, 3], .99)
            self.assertLess(result["metrics"][3]["middle_correlation"], .75)
            self.assertEqual(len(result["metrics"][0]["depth_profile"]), 81)
        relaxed = algorithms.select_densest_consensus_cluster(
            stacks, central_half_window=40, per_depth_correlation_minimum=.4)
        self.assertEqual(relaxed["inlier_indices"], [0, 1, 2, 3])
        stacks[3] = self.stack(value=8., frames=81)
        stacks[3][0] = self.stack(value=2., frames=1)[0]
        result = algorithms.select_densest_consensus_cluster(stacks, central_half_window=40)
        self.assertEqual(result["inlier_indices"], [0, 1, 2])
        self.assertGreater(result["metrics"][3]["middle_correlation"], .99)
        self.assertLess(result["metrics"][3]["minimum_depth_correlation"], .75)
        exact = algorithms.select_densest_consensus_cluster(
            stacks[:3], central_half_window=40, correlation_minimum=1., per_depth_correlation_minimum=1.)
        self.assertEqual(exact["inlier_indices"], [0, 1, 2])

    def test_typical_uses_one_entire_measured_stack_not_a_different_source_at_each_depth(self):
        stacks = [self.stack(value) for value in (1., 1.2, 5.)]
        result = calibration.build_consensus_spline(
            stacks, [0, 1, 2], half_window_frames=2, aggregation="medoid", smooth_sigma=0)
        self.assertEqual(result["representative_index"], 1)
        processed, _ = calibration.preprocess_fixed_stack(stacks[1])
        np.testing.assert_allclose(result["psf_volume"], processed[2:7])
        np.testing.assert_array_equal(result["support_counts"], np.ones(5))
        self.assertEqual(result["n_inliers"], 3)
        self.assertEqual(result["n_reference_rois"], 1)
        with self.assertRaisesRegex(ValueError, "must belong"):
            calibration.build_consensus_spline(
                stacks, [0, 1, 2], half_window_frames=2, aggregation="medoid", representative_index=3)

    def test_all_input_exclusions_are_saved_and_tiffs_are_not_reloaded_per_roi(self):
        yy, xx = np.mgrid[-4:5, -4:5]
        raw = np.stack([1 + np.exp(-((xx - .4 * z) ** 2 + yy ** 2) / 2) for z in range(-4, 5)])
        candidates = [dict(base_name="F01", candidate_id=index, tif_path="synthetic.tif",
                           x=4., y=4., initial_focus_index=4.) for index in range(6)]
        candidates[0]["initial_focus_index"] = np.nan
        candidates[4]["x"] = 999.
        candidates[5]["overexposed_focus_crop"] = True
        with TemporaryDirectory() as temporary, \
                patch.object(algorithms.tifffile, "imread", return_value=raw) as read, \
                patch.object(algorithms.prep, "_crop_bead_stack_for_zfit",
                             side_effect=lambda image, x, y, size: None if x == 999 else raw):
            result = algorithms.build_stage4_consensus(
                {"F01": {"candidates": candidates}}, Path(temporary), half_window_frames=2)
            self.assertTrue(result["passed"])
            read.assert_called_once()
            saved = pd.read_csv(Path(temporary) / "04_calibration_candidates.csv").set_index("candidate_id")
            self.assertEqual(len(saved), 6)
            self.assertEqual(saved["selection_status"].value_counts().to_dict(), {"ineligible": 3, "inlier": 3})
            self.assertIn("middle frame", saved.loc[0, "selection_reason"])
            self.assertIn("outside", saved.loc[4, "selection_reason"])
            self.assertIn("Overexposed", saved.loc[5, "selection_reason"])
            profiles = pd.read_csv(Path(temporary) / "04_depth_agreement.csv")
            self.assertEqual(set(profiles["candidate_id"]), {1, 2, 3})
            self.assertEqual(len(profiles), 15)

    def test_invalid_psf_parameters_are_explicit_errors(self):
        stacks = [self.stack() for _ in range(3)]
        with self.assertRaises(ValueError):
            calibration.build_consensus_spline(stacks, [0, 1, 2], aggregation="average")
        with self.assertRaises(ValueError):
            calibration.build_consensus_spline(stacks, [0, 1, 2], half_window_frames=0)
        with self.assertRaises(ValueError):
            calibration.build_consensus_spline(stacks, [0, 1, 2], z_step_nm=0)


if __name__ == "__main__":
    unittest.main()
