"""Bounded synthetic tests: no research data, corpus generation or training."""

import json
import os
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import scipy.io as sio
import tifffile

from gpp_dataset_preparations import algorithms, pipeline
from gpp_dataset_preparations.calibration import align_stack_to_focus, preprocess_fixed_stack
from gpp_dataset_preparations.export import (
    bead_crop_bounds, export_dataset, export_gt, export_preview,
)
from gpp_dataset_preparations.images import TiffPageCache, normalized_crop, true_value
from gpp_dataset_preparations.project import (
    Calibration, DatasetProject, filter_candidates, source_tiffs, workspace_destination,
)


class DatasetPreparationsTests(unittest.TestCase):
    def setUp(self):
        from PyQt5 import QtCore
        self.root = Path(__file__).resolve().parent.parent / ".local" / ("dataset-preparations-test-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True)
        self.settings = QtCore.QSettings(str(self.root / "ui-settings.ini"), QtCore.QSettings.IniFormat)
        self.windows = []
        yy, xx = np.mgrid[:180, :180]
        self.stack = np.stack([
            100 + (i + 1) * 500 * np.exp(-((xx - 90.25) ** 2 + (yy - 91.5) ** 2) / 20)
            + .1 * xx + .05 * yy for i in range(3)]).astype(np.float32)
        self.source = self.root / "field.tif"
        tifffile.imwrite(self.source, self.stack, photometric="minisblack")
        rows = []
        for fov, candidate in (("F01", 0), ("F09", 1)):
            rows.append({"base_name": fov, "candidate_id": candidate,
                         "tif_path": str(self.source), "x": 90.25, "y": 91.5,
                         "num_frames": 3, "initial_focus_index": 1.0,
                         "final_focus_index": 1.0, "final_focus_frame": 2.0,
                         "gt_eligible": 1, "gt_frame_min": 1, "gt_frame_max": 3,
                         "n_gt_frames": 3, "final_decision": "GT_ACCEPTED_LOCAL_ZFIX",
                         "review_norm_median": 110.0, "review_norm_scale": 5.0,
                         "review_norm_display_low_z": -2, "review_norm_display_high_z": 300,
                         "focus_crop_saturation_fraction": 0.0})
        self.rows = pd.DataFrame(rows)

    def tearDown(self):
        for window in self.windows:
            window.close()
        if self.windows:
            self.application.processEvents()
        shutil.rmtree(self.root)

    def gui(self, project=None):
        from PyQt5 import QtWidgets
        from gpp_dataset_preparations.app import DatasetPreparationsWindow
        self.application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        window = DatasetPreparationsWindow(project, settings=self.settings)
        self.windows.append(window)
        return window

    def project(self, final=True, calibration=None):
        return DatasetProject.create(self.root / "workspace", self.rows, calibration,
                                     self.rows if final else None)

    def test_boolean_csv_values(self):
        self.assertFalse(true_value("False"))
        self.assertFalse(true_value(np.nan))
        self.assertFalse(true_value(0))
        self.assertTrue(true_value("True"))
        self.assertTrue(true_value(1))

    def test_crop_preserves_edge_shift_and_xy_convention(self):
        self.assertEqual(bead_crop_bounds((180, 200), 1.2, 179), (4, 180, 0, 176))
        r0, r1, c0, c1 = bead_crop_bounds((180, 180), 90.25, 91.5)
        self.assertEqual((r1 - r0, c1 - c0), (176, 176))

    def test_original_review_transform_is_shared_across_frames(self):
        row = self.rows.iloc[0].to_dict()
        crop, x, y = normalized_crop(self.stack[0], row)
        expected = np.clip(((self.stack[0, 48:136, 46:134].astype(float) - 110) / 5 + 2) / 302, 0, 1)
        np.testing.assert_allclose(crop, expected)
        self.assertEqual((x, y), (44.25, 43.5))

    def test_alignment_and_border_normalization(self):
        aligned, valid = align_stack_to_focus(self.stack[:, :5, :5], 1.5, output_frames=3)
        np.testing.assert_allclose(aligned[1], .5 * self.stack[1, :5, :5] + .5 * self.stack[2, :5, :5])
        self.assertEqual(valid.tolist(), [True, True, False])
        image = np.ones((1, 5, 5)) * 100
        image[0, 2, 2] += 10
        normalized, mask = preprocess_fixed_stack(image)
        self.assertTrue(mask[0])
        self.assertEqual(normalized[0, 2, 2], 1)
        self.assertEqual(normalized.sum(), 1)

    def test_cache_is_read_only_and_bounded(self):
        original = self.source.read_bytes()
        cache = TiffPageCache(max_pages=1, max_files=1)
        np.testing.assert_equal(cache.frame(self.source, 0), self.stack[0])
        cache.frame(self.source, 1)
        self.assertEqual(len(cache._pages), 1)
        self.assertEqual(cache.frame_count(self.source), 3)
        cache.close()
        self.assertEqual(self.source.read_bytes(), original)

    def test_review_history_and_stale_calibration(self):
        project = self.project()
        self.assertTrue(project.final_is_current)
        baseline = (project.root / project.manifest["stage3"]).read_bytes()
        project.save_review(("F01", 0), "stage3", "reject", 1, "manual", "reviewer")
        self.assertFalse(project.final_is_current)
        self.assertEqual((project.root / "review/stage3_000001.csv").read_bytes(), baseline)
        self.assertEqual(project.fov_results().keys(), {"F09"})
        with self.assertRaisesRegex(ValueError, "stale"):
            export_preview(project)
        with self.assertRaisesRegex(ValueError, "stale"):
            project.save_review(("F01", 0), "final", "accept", 1)
        reopened = DatasetProject.open(project.root)
        self.assertFalse(reopened.final_is_current)
        self.assertEqual(reopened.rows().iloc[0]["effective_decision"], "reject")

    def test_source_metadata_changes_invalidate_current_final_gt(self):
        project = self.project()
        stat = self.source.stat()
        os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
        self.assertFalse(project.final_is_current)
        with self.assertRaisesRegex(ValueError, "stale"):
            export_preview(project)

    def test_final_human_focus_updates_calibrated_gt_and_pending(self):
        project = self.project(calibration=Calibration(25, 100))
        project.save_review(("F01", 0), "final", "accept", .5, "half-frame", "r")
        row = project.final.iloc[0]
        self.assertEqual(row["final_focus_frame"], 1.5)
        self.assertEqual(row["gt_z_min_nm"], -12.5)
        self.assertEqual(row["gt_z_max_nm"], 37.5)
        project.save_review(("F09", 1), "final", "needs_review", 1)
        self.assertFalse(true_value(project.final.iloc[1]["gt_eligible"]))
        self.assertEqual(project.rows("final").iloc[1]["effective_decision"], "needs_review")
        self.assertTrue(project.final_is_current)

    def test_split_does_not_invalidate_calibration_and_is_per_field(self):
        project = self.project()
        project.set_split("F01", "test")
        self.assertTrue(project.final_is_current)
        self.assertEqual(project.rows()["dataset_split"].tolist(), ["test", "test"])
        with self.assertRaisesRegex(ValueError, "train"):
            export_preview(project)

    def test_independent_spatial_filters_and_explicit_empty_selection(self):
        project = self.project()
        rows = project.rows("final")
        self.assertEqual(len(filter_candidates(rows, fov="F09", search="B01")), 1)
        self.assertTrue(filter_candidates(rows, decisions=()).empty)
        self.assertTrue(filter_candidates(rows, sources=()).empty)
        with self.assertRaisesRegex(ValueError, "selected"):
            export_preview(project, keys=set())

    def test_new_workspace_and_export_never_reset_existing_folders(self):
        project = self.project()
        with self.assertRaises(FileExistsError):
            DatasetProject.create(project.root, self.rows)
        destination = self.root / "existing"
        destination.mkdir()
        marker = destination / "keep.txt"
        marker.write_text("unchanged")
        with self.assertRaises(FileExistsError):
            export_dataset(project, destination)
        self.assertEqual(marker.read_text(), "unchanged")

    def test_original_mat_and_label_contract_on_six_synthetic_samples(self):
        project = self.project(calibration=Calibration(50, 76))
        result = export_dataset(project, self.root / "dataset")
        self.assertEqual((result["train_samples"], result["test_samples"]), (3, 3))
        root = self.root / "dataset"
        for split in ("train", "test"):
            path = root / ("data_" + split)
            clean = sio.loadmat(path / "clean/im1.mat")["I0"]
            noise = sio.loadmat(path / "noise/im1.mat")["g"]
            self.assertEqual(clean.shape, (176, 176))
            self.assertEqual(clean.dtype, np.float32)
            np.testing.assert_array_equal(clean, noise)
            r0, r1, c0, c1 = bead_crop_bounds(self.stack.shape, 90.25, 91.5)
            raw = self.stack[:, r0:r1, c0:c1].astype(float)
            np.testing.assert_allclose(clean, ((raw[0] - raw.mean()) / raw.std()).astype(np.float32))
            labels = np.loadtxt(path / "label.txt", ndmin=2)
            self.assertEqual(labels.shape, (3, 5))
            np.testing.assert_allclose(labels[:, 3], [-50 / 76, 0, 50 / 76], atol=5e-5)
            self.assertAlmostEqual(labels[0, 1], 90.25 - c0)
            self.assertAlmostEqual(labels[0, 2], 91.5 - r0)
            self.assertAlmostEqual(labels[0, 4], 800, places=4)
        self.assertTrue(json.loads((root / "export.json").read_text())["clean_noise_identical"])
        self.assertTrue((root / "review_provenance.csv").is_file())

    def test_export_labels_all_selected_emitters_inside_primary_crop(self):
        rows = self.rows.copy()
        neighbor = rows.iloc[0].copy()
        neighbor["candidate_id"] = 2
        neighbor["x"] = 100.5
        rows = pd.concat([rows, neighbor.to_frame().T], ignore_index=True)
        project = DatasetProject.create(self.root / "workspace", rows, final=rows)
        export_dataset(project, self.root / "dataset")
        labels = np.loadtxt(self.root / "dataset/data_train/label.txt", ndmin=2)
        self.assertEqual(labels.shape, (12, 5))
        self.assertEqual(list(np.unique(labels[:, 0], return_counts=True)[1]), [2] * 6)

    def test_primary_subset_retains_unselected_accepted_neighbor_labels(self):
        rows = self.rows.copy()
        neighbor = rows.iloc[0].copy()
        neighbor["candidate_id"] = 2
        neighbor["x"] = 100.5
        rows = pd.concat([rows, neighbor.to_frame().T], ignore_index=True)
        project = DatasetProject.create(self.root / "workspace", rows, final=rows)
        result = export_dataset(project, self.root / "dataset", keys={("F01", 0), ("F09", 1)})
        labels = np.loadtxt(self.root / "dataset/data_train/label.txt", ndmin=2)
        self.assertEqual(labels.shape, (6, 5))
        self.assertEqual(list(np.unique(labels[:, 0], return_counts=True)[1]), [2] * 3)
        self.assertEqual(result["primary_crop_beads"], 2)
        self.assertEqual(result["accepted_beads"], 3)

    def test_export_cancellation_marks_incomplete_folder(self):
        project = self.project()
        with self.assertRaises(pipeline.CancelledError):
            export_dataset(project, self.root / "cancelled", cancelled=lambda: True)
        self.assertFalse((self.root / "cancelled").exists())
        calls = 0
        def cancel():
            nonlocal calls
            calls += 1
            return calls > 1
        with self.assertRaises(pipeline.CancelledError):
            export_dataset(project, self.root / "partial", cancelled=cancel)
        self.assertTrue((self.root / "partial/EXPORT_INCOMPLETE.txt").is_file())
        self.assertFalse((self.root / "partial/export.json").exists())

    def test_workspace_menu_only_creates_or_opens_native_workspaces(self):
        window = self.gui()
        self.assertEqual([action.text() for action in window.workspace_button.menu().actions()],
                         ["New data workspace...", "Open workspace…"])
        self.assertFalse(hasattr(DatasetProject, "import_legacy"))
        self.assertFalse(hasattr(window, "import_legacy"))
        with self.assertRaisesRegex(ValueError, "create a data workspace"):
            window.require_project()

    def test_review_exports_keep_native_tables_and_hashed_history(self):
        project = self.project()
        export_gt(project, self.root / "export")
        destination = self.root / "export"
        tables = destination / "review_tables"
        self.assertEqual(len(pd.read_csv(tables / "stage3_resolved_candidates.csv")), 2)
        self.assertEqual(len(pd.read_csv(tables / "resolved_all_candidates.csv")), 2)
        self.assertFalse((destination / "human_gt_review_v5").exists())
        provenance = pd.read_csv(destination / "review_provenance.csv")
        self.assertTrue(all((destination / path).is_file() for path in provenance["path"]))
        self.assertTrue(provenance["sha256"].str.fullmatch("[0-9a-f]{64}").all())

    def test_relocation_requires_unique_source_filenames(self):
        moved = self.root / "moved"
        moved.mkdir()
        shutil.copy2(self.source, moved / self.source.name)
        bad = self.rows.copy()
        bad["tif_path"] = "/unavailable/field.tif"
        from gpp_dataset_preparations.project import validate_rows
        rows = validate_rows(bad, moved)
        self.assertTrue(rows.iloc[0]["tif_path"].endswith("moved/field.tif"))
        (moved / "duplicate").mkdir()
        shutil.copy2(self.source, moved / "duplicate/field.tif")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate_rows(bad, moved)

    def test_workspace_relocation_retains_decisions_history_and_splits(self):
        project = self.project()
        project.save_review(("F01", 0), "stage3", "reject", 1)
        project.set_split("F01", "test")
        moved = self.root / "moved"
        moved.mkdir()
        shutil.copy2(self.source, moved / self.source.name)
        clone = DatasetProject.import_workspace(project.root, self.root / "relocated", moved)
        self.assertEqual(clone.rows().iloc[0]["effective_decision"], "reject")
        self.assertEqual(clone.manifest["splits"]["F01"], "test")
        self.assertFalse(clone.final_is_current)
        self.assertTrue((clone.root / "imported_review_history/event_000002.json").is_file())
        self.assertEqual(project.stage3.iloc[0]["tif_path"], str(self.source))

    def test_restore_initial_review_keeps_edit_history(self):
        project = self.project()
        project.save_review(("F01", 0), "stage3", "reject", 1)
        project.restore_initial_review(("F01", 0), "stage3", "reviewer")
        self.assertTrue(project.final_is_current)
        self.assertEqual(project.rows().iloc[0]["effective_decision"], "accept")
        self.assertTrue((project.root / "review/event_000002.json").is_file())
        self.assertTrue((project.root / "review/event_000003.json").is_file())

    def test_final_spatial_view_retains_stage3_only_candidates(self):
        project = DatasetProject.create(self.root / "workspace", self.rows, final=self.rows.iloc[:1])
        rows = project.rows("final")
        self.assertEqual(len(rows), 2)
        self.assertFalse(true_value(rows.iloc[1]["has_final_review"]))
        self.assertEqual(rows.iloc[1]["effective_decision"], "accept")

    def test_preparation_orchestration_calls_scientific_steps_without_source_writes(self):
        source = self.root / "acq_04.tif"
        stack = np.zeros((3, 704, 704), dtype=np.uint16)
        tifffile.imwrite(source, stack, photometric="minisblack")
        candidate = {"candidate_id": 0, "x": 352, "y": 352, "stage1_passed": True}
        analyzed = dict(candidate, initial_focus_index=1, track_points=0)
        with patch.object(algorithms, "detect_all_z_candidates", return_value=([candidate], stack[0], [])) as detect:
            with patch.object(algorithms, "analyze_lobe_candidate", return_value=(analyzed, [], {})) as analyze:
                project = pipeline.prepare([source], self.root / "workspace")
        self.assertTrue(detect.called and analyze.called)
        self.assertEqual(project.rows().iloc[0]["base_name"], "F04")
        self.assertEqual(project.rows().iloc[0]["effective_decision"], "accept")
        self.assertTrue((project.root / "03_lobe_filter/03_candidate_decisions.csv").is_file())
        np.testing.assert_array_equal(tifffile.imread(source), stack)

    def test_smaller_raw_images_fail_without_creating_workspace(self):
        with self.assertRaisesRegex(ValueError, "smaller"):
            pipeline.prepare([self.source], self.root / "workspace")
        self.assertFalse((self.root / "workspace").exists())

    def test_local_zfix_calibration_and_original_gate(self):
        row = dict(self.rows.iloc[0], stage5_status="ZFIX_COMPUTED", symmetry_candidate_count=5,
                   zfit_local_frame_count=41, zfit_local_median_abs_error_nm=20,
                   zfit_local_p90_abs_error_nm=80, zfit_local_slope=1,
                   zfit_local_spearman=1, zfix_proposed_shift_nm=25)
        result = algorithms.finalize_stage6_decisions([row], z_step_nm=25)[0]
        self.assertEqual(result["final_focus_index"], 0)
        self.assertEqual(result["gt_z_max_nm"], 50)
        row["zfit_local_p90_abs_error_nm"] = 401
        self.assertFalse(algorithms.finalize_stage6_decisions([row])[0]["gt_eligible"])

    def test_all_z_top_k_and_robust_review_normalization(self):
        stack = np.arange(10 * 4 * 4).reshape(10, 4, 4).astype(np.uint16)
        np.testing.assert_array_equal(algorithms.all_z_projection(stack), stack[-5:].mean(axis=0))
        norm = algorithms.compute_review_normalization(self.stack, 90, 90)
        reference = self.stack[:, 2:178, 2:178].astype(float)
        self.assertEqual(norm["median"], np.median(reference))
        self.assertEqual(norm["scale"], max(1.4826 * np.median(abs(reference - np.median(reference))), 1))

    def test_real_lobe_tracking_finds_synthetic_strength_peak_focus(self):
        yy, xx = np.mgrid[:64, :64]
        stack = []
        for frame in range(61):
            separation = 12 + 3 * np.exp(-((frame - 30) / 8) ** 2)
            strength = 500 + 1000 * np.exp(-((frame - 30) / 10) ** 2)
            first = np.exp(-((xx - 32) ** 2 + (yy - (32 - separation / 2)) ** 2) / 8)
            second = np.exp(-((xx - 32) ** 2 + (yy - (32 + separation / 2)) ** 2) / 8)
            stack.append(100 + strength * (first + second))
        row, track, _ = algorithms.analyze_lobe_candidate(
            np.asarray(stack), {"x": 32, "y": 32, "candidate_id": 0})
        self.assertEqual(len(track), 61)
        self.assertEqual(row["initial_focus_index"], 30)
        self.assertEqual(row["auto_quality_status"], "AUTO_QUALITY_PASS")
        self.assertGreaterEqual(row["symmetry_candidate_count"], 5)

    def test_real_consensus_cluster_excludes_incompatible_morphology(self):
        yy, xx = np.mgrid[:15, :15]
        def volume(shift=0, horizontal=False):
            output = []
            for frame in range(41):
                separation = 5 + 1.5 * np.exp(-((frame - 20) / 7) ** 2)
                if horizontal:
                    first = np.exp(-((xx - (7 - separation / 2)) ** 2 + (yy - 7) ** 2) / 2)
                    second = np.exp(-((xx - (7 + separation / 2)) ** 2 + (yy - 7) ** 2) / 2)
                else:
                    first = np.exp(-((xx - (7 + shift)) ** 2 + (yy - (7 - separation / 2)) ** 2) / 2)
                    second = np.exp(-((xx - (7 + shift)) ** 2 + (yy - (7 + separation / 2)) ** 2) / 2)
                output.append(100 + 1000 * (first + second))
            return np.asarray(output)
        selection = algorithms.select_densest_consensus_cluster(
            [volume(), volume(.1), volume(-.1), volume(horizontal=True)])
        self.assertTrue(selection["passed"])
        self.assertEqual(set(selection["inlier_indices"]), {0, 1, 2})

    def test_gt_table_export_preserves_original_columns(self):
        project = self.project()
        result = export_gt(project, self.root / "gt")
        rows = pd.read_csv(Path(result["root"]) / "06_final_labels/06_final_gt.csv")
        self.assertTrue(set(self.rows.columns).issubset(rows.columns))
        self.assertEqual(len(rows), 2)
        self.assertFalse((self.root / "gt/data_train").exists())

    def test_gui_shared_state_preview_save_and_smoke(self):
        window = self.gui(self.project())
        application = self.application
        window.show()
        application.processEvents()
        self.assertEqual(window.tabs.count(), 3)
        self.assertEqual(window.table.rowCount(), 2)
        self.assertEqual(window.stage(), "final")
        window.focus.setValue(1.5)
        window.decision.setCurrentIndex(window.decision.findData("accept"))
        window.save_review()
        self.assertEqual(window.project.final.iloc[0]["human_focus_index"], .5)
        window.check_visible()
        self.assertEqual(len(window.checked_keys), 2)
        window.export_selection.setCurrentIndex(1)
        window.refresh_export_preview()
        self.assertIn("Accepted primary candidates: 2", window.export_summary.toPlainText())
        window.close()
        application.processEvents()

    def test_gui_worker_completes_without_replacing_shared_state_mid_run(self):
        from PyQt5 import QtCore
        window = self.gui(self.project())
        application = self.application
        results = []
        window.start_operation(lambda progress, cancel: window.project, results.append)
        loop = QtCore.QEventLoop()
        window.worker.finished.connect(loop.quit)
        QtCore.QTimer.singleShot(3000, loop.quit)
        loop.exec_()
        application.processEvents()
        self.assertIsNone(window.worker)
        self.assertTrue(window.tabs.isEnabled())
        self.assertIs(results[0], window.project)
        window.close()

    def test_first_time_controls_calibration_values_and_context_help(self):
        from PyQt5 import QtWidgets
        window = self.gui()
        self.assertEqual(
            [window.tabs.tabText(i).replace("&&", "&") for i in range(3)],
            ["1–2 · Choose & prepare", "3–5 · Review & correct", "6 · Split & export"])
        self.assertIn("Start here", window.state_label.text())
        self.assertFalse(window.prepare_button.isEnabled())
        self.assertFalse(window.save_button.isEnabled())
        self.assertFalse(window.export_dataset_button.isEnabled())
        self.assertFalse(hasattr(window, "calibration_verified"))
        with patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(self.root)):
            with patch.object(window, "choose_data_workspace") as choose:
                window.add_tiffs()
        choose.assert_called_once()
        self.assertEqual(window.tiff_list.count(), 1)
        self.assertFalse(window.prepare_button.isEnabled())
        workspace = window.create_data_workspace(self.root)
        self.assertTrue(window.prepare_button.isEnabled())
        self.assertTrue(window.full_pipeline_button.isEnabled())
        self.assertEqual(window._calibration(), Calibration())
        window.z_step.setValue(25)
        self.assertTrue(window.prepare_button.isEnabled())
        self.assertTrue(window.full_pipeline_button.isEnabled())
        self.assertEqual(window._calibration().z_step_nm, 25)
        with patch.object(window, "start_operation") as start:
            window.prepare_tiffs()
        start.assert_called_once()
        window.show_help("calibration")
        self.application.processEvents()
        dialog = window.findChild(QtWidgets.QDialog)
        self.assertIn("NOT measurements", dialog.findChild(QtWidgets.QTextBrowser).toPlainText())
        dialog.close()
        self.assertEqual(self.settings.value("recent_workspaces", []), [str(workspace.root)])

    def test_manual_review_automatically_records_username_without_reviewer_input(self):
        project = self.project()
        window = self.gui(project)
        self.assertFalse(hasattr(window, "reviewer"))
        with patch("gpp_dataset_preparations.app.getpass.getuser", return_value="automatic-reviewer"):
            window.focus.setValue(1.5)
            window.save_review()
            self.assertEqual(project.final.iloc[0]["human_reviewer"], "automatic-reviewer")
            saved = json.loads((project.root / "review/event_000002.json").read_text())
            self.assertEqual(saved["details"]["reviewer"], "automatic-reviewer")
            window.restore_initial()
        restored = json.loads((project.root / "review/event_000003.json").read_text())
        self.assertEqual(restored["details"]["reviewer"], "automatic-reviewer")

    def test_recent_workspaces_success_only_deduplicated_and_reopenable(self):
        from PyQt5 import QtWidgets
        first = self.project()
        second = DatasetProject.create(self.root / "second-workspace", self.rows, final=self.rows)
        window = self.gui(first)
        window.load_project(second)
        window.open_workspace_path(first.root)
        expected = [str(first.root), str(second.root)]
        self.assertEqual(self.settings.value("recent_workspaces"), expected)
        self.assertEqual(window.workspace_label.toolTip(), str(first.root))
        reopened = self.gui()
        self.assertEqual(reopened.project.root, first.root)
        self.assertEqual(reopened.recent_workspaces.count(), 3)
        reopened._open_recent(2)
        self.assertEqual(reopened.project.root, second.root)
        self.assertEqual(self.settings.value("recent_workspaces"), expected[::-1])
        previous = reopened.project
        missing = self.root / "missing-workspace"
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            reopened.guard(lambda: reopened.open_workspace_path(missing))
        warning.assert_called_once()
        self.assertIn("project.json", warning.call_args.args[2])
        self.assertIs(reopened.project, previous)
        self.assertFalse(missing.exists())
        self.assertEqual(self.settings.value("recent_workspaces"), expected[::-1])
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No):
            self.source.rename(self.root / "moved.tif")
            reopened.open_workspace_path(first.root)
        self.assertIs(reopened.project, previous)
        self.assertEqual(self.settings.value("recent_workspaces"), expected[::-1])

    def test_saved_review_filters_and_stale_final_controls(self):
        project = self.project()
        baseline = (project.root / project.manifest["stage3"]).read_bytes()
        window = self.gui(project)
        window.review_stage.setCurrentIndex(0)
        window.check_visible()
        keys = window.checked_keys.copy()
        window.decision_filter.setCurrentIndex(window.decision_filter.findData("accept"))
        window.decision.setCurrentIndex(window.decision.findData("reject"))
        self.assertIn("Unsaved preview", window.metrics.text())
        window.save_next()
        self.assertEqual(window.current_key, ("F09", 1))
        self.assertEqual(window.checked_keys, keys)
        self.assertFalse(project.final_is_current)
        self.assertEqual((project.root / "review/stage3_000001.csv").read_bytes(), baseline)
        window.review_stage.setCurrentIndex(1)
        self.assertFalse(window.save_button.isEnabled())
        self.assertFalse(window.export_dataset_button.isEnabled())
        self.assertIn("stale", window.review_hint.text())
        window.review_stage.setCurrentIndex(0)
        window.search.setText("not-a-candidate")
        self.assertEqual(window.table.rowCount(), 0)
        self.assertFalse(window.save_button.isEnabled())
        window.reset_filters()
        self.assertEqual(window.table.rowCount(), 2)
        self.assertEqual(window.checked_keys, keys)
        self.assertTrue(window.save_button.isEnabled())

    def test_whole_field_assignment_and_human_readable_export_scope(self):
        rows = pd.concat([self.rows, self.rows.iloc[[0]].assign(candidate_id=2)], ignore_index=True)
        project = DatasetProject.create(self.root / "workspace", rows, final=rows)
        window = self.gui(project)
        window.tabs.setCurrentIndex(2)
        self.assertEqual(window.split_table.rowCount(), 2)
        window.split_field.setCurrentText("F01")
        window.split.setCurrentIndex(window.split.findData("test"))
        window.save_split()
        self.assertEqual(project.rows()["dataset_split"].tolist(), ["test", "test", "test"])
        self.assertTrue(project.final_is_current)
        self.assertFalse(window.export_dataset_button.isEnabled())
        self.assertTrue(window.export_gt_button.isEnabled())
        self.assertIn("BOTH whole-field splits", window.export_summary.toPlainText())
        window.split.setCurrentIndex(window.split.findData("train"))
        window.save_split()
        self.assertTrue(window.export_dataset_button.isEnabled())
        window.export_selection.setCurrentIndex(1)
        self.assertIn("No accepted final", window.export_summary.toPlainText())
        self.assertFalse(window.export_gt_button.isEnabled())
        window.checked_keys = {("F01", 0), ("F09", 1)}
        window.refresh_export_preview()
        text = window.export_summary.toPlainText()
        self.assertIn("Accepted primary candidates: 2", text)
        self.assertIn("Accepted label contributor pool (selected fields): 3", text)
        self.assertEqual(window._export_keys(), {("F01", 0), ("F09", 1)})
        self.assertTrue(window.export_dataset_button.isEnabled())

    def test_unsaved_previews_cannot_silently_enter_correction_or_exports(self):
        window = self.gui(self.project())
        window.focus.setValue(1.5)
        for action in (window.run_calibration, window.export_gt_action, window.export_dataset_action):
            with self.subTest(action=action.__name__), patch.object(window, "start_operation") as start:
                with self.assertRaisesRegex(ValueError, "Save the current review"):
                    action()
                start.assert_not_called()
        window.save_review()
        self.assertFalse(window._review_is_dirty())

    def test_cancellation_locks_workspace_and_preserves_disabled_affordances(self):
        import threading
        from PyQt5 import QtCore, QtWidgets
        window = self.gui(self.project())
        wait = threading.Event()
        def operation(progress, cancelled):
            progress("Bounded cancellation test")
            while not cancelled():
                wait.wait(.01)
            pipeline.checkpoint(cancelled)
        results = []
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.start_operation(operation, results.append)
            self.assertFalse(window.workspace_bar.isEnabled())
            self.assertFalse(window.tabs.isEnabled())
            for action in (lambda: window.open_workspace_path(window.project.root),
                           window.save_review, window.prepare_tiffs):
                with self.assertRaisesRegex(RuntimeError, "job is running"):
                    action()
            loop = QtCore.QEventLoop()
            window.worker.finished.connect(loop.quit)
            QtCore.QTimer.singleShot(40, window.cancel_operation)
            QtCore.QTimer.singleShot(3000, loop.quit)
            loop.exec_()
            self.application.processEvents()
        self.assertIsNone(window.worker)
        self.assertEqual(results, [])
        warning.assert_called_once()
        self.assertIn("Cancelled at a safe checkpoint", warning.call_args.args[2])
        self.assertTrue(window.workspace_bar.isEnabled())
        self.assertTrue(window.tabs.isEnabled())
        self.assertFalse(window.prepare_button.isEnabled())
        self.assertFalse(window.cancel_button.isEnabled())
        self.assertIn("Operation did not complete", window.progress_label.text())
        self.assertTrue(window.project.final_is_current)

    def test_copied_standalone_folder_launches_without_private_repository_imports(self):
        publication = Path(__file__).resolve().parent.parent
        copied = self.root / "copied_publication"
        package = copied / "gpp_dataset_preparations"
        package.mkdir(parents=True)
        for path in (publication / "gpp_dataset_preparations").glob("*.py"):
            shutil.copy2(path, package / path.name)
        shutil.copy2(publication / "gpp_dataset_preparations.py", copied)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", QT_QPA_PLATFORM="offscreen",
                   MPLCONFIGDIR=str(self.root / "mpl"), XDG_CONFIG_HOME=str(self.root / "config"))
        result = subprocess.run(
            [sys.executable, "-c",
             "from pathlib import Path; import sys; import gpp_dataset_preparations as p; "
             "from gpp_dataset_preparations.app import main; "
             "assert Path(p.__file__).resolve().parent == Path.cwd() / 'gpp_dataset_preparations'; "
             "assert 'tiffhandling' not in sys.modules; "
             "raise SystemExit(main(['--smoke-test']))"],
            cwd=copied, env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def distinct_fields(self, count):
        source = self.root / "source-fields"
        source.mkdir()
        rows = []
        for index in range(count):
            path = source / f"field_{index + 1:02d}.tif"
            shutil.copy2(self.source, path)
            rows.append(dict(self.rows.iloc[0], base_name=f"F{index + 1:02d}",
                             candidate_id=index, tif_path=str(path)))
        return source, pd.DataFrame(rows)

    def test_draft_workspaces_have_source_history_and_preserve_multiple_attempts(self):
        source, _ = self.distinct_fields(2)
        first = DatasetProject.create_workspace(source, workspace_destination(self.root, source))
        second = DatasetProject.create_workspace(source, workspace_destination(self.root, source))
        self.assertNotEqual(first.root, second.root)
        self.assertIn("_preps_source-fields", first.root.name)
        self.assertEqual(DatasetProject.open(first.root).source_paths, source_tiffs(source))
        self.assertFalse(first.final_is_current)
        self.assertEqual(first.fov_results(), {})
        self.assertTrue(first.root.is_dir())
        window = self.gui(first)
        window.load_project(second)
        self.assertEqual(window.recent_workspaces.count(), 3)
        restored = self.gui()
        self.assertEqual(restored.project.root, second.root)
        self.assertEqual(restored.tiff_list.count(), 2)

    def linked_source(self, large=False):
        source = self.root / "selected-tiffs"
        source.mkdir()
        targets = []
        for index in (1, 2):
            folder = self.root / f"physical-source-{index}"
            folder.mkdir()
            target = folder / f"original-{index}.tif"
            stack = np.zeros((3, 704, 704), dtype=np.uint16) if large else self.stack
            tifffile.imwrite(target, stack, photometric="minisblack")
            (source / f"acq_{index:02d}.tif").symlink_to(target)
            targets.append(target)
        return source, targets

    def test_symlink_source_keeps_selected_folder_on_create_and_reopen(self):
        source, targets = self.linked_source()
        project = DatasetProject.create_workspace(source, self.root / "workspace")
        self.assertEqual(project.source_folder, source)
        self.assertEqual(project.source_paths, source_tiffs(source))
        reopened = DatasetProject.open(project.root)
        self.assertEqual(reopened.source_folder, source)
        self.assertEqual(reopened.source_paths, source_tiffs(source))
        self.assertEqual([path.resolve() for path in reopened.source_paths], targets)
        self.assertTrue(all(path.is_symlink() for path in reopened.source_paths))

    def test_workspace_dialog_accepts_default_and_other_parent_for_linked_tiffs(self):
        from PyQt5 import QtWidgets
        source, _ = self.linked_source()
        window = self.gui()
        other_parent = self.root / "other-workspaces"
        other_parent.mkdir()
        for selected_parent in (None, other_parent):
            def accept(dialog):
                if selected_parent is not None:
                    dialog.findChild(QtWidgets.QLineEdit).setText(str(selected_parent))
                return QtWidgets.QDialog.Accepted
            with patch.object(QtWidgets.QDialog, "exec_", new=accept):
                window.select_source_folder(source)
            self.assertEqual(window.project.root.parent, selected_parent or self.root)
            self.assertEqual(window.project.source_folder, source)
            self.assertEqual(window.source_folder, source)
            self.assertEqual(window.tiff_list.item(0).text(), "acq_01.tif")
        self.assertEqual(window.recent_workspaces.count(), 3)

    def test_prepare_linked_tiffs_preserves_alias_ids_and_validates_physical_sources(self):
        source, targets = self.linked_source(large=True)
        original = [(p.stat().st_size, p.stat().st_mtime_ns) for p in targets]
        candidate = {"candidate_id": 0, "x": 352, "y": 352, "stage1_passed": True}
        analyzed = dict(candidate, initial_focus_index=1, track_points=0)
        for draft in (False, True):
            destination = self.root / f"prepared-links-{draft}"
            if draft:
                DatasetProject.create_workspace(source, destination)
            with patch.object(algorithms, "detect_all_z_candidates", return_value=(
                    [candidate], np.zeros((704, 704)), [])), \
                    patch.object(algorithms, "analyze_lobe_candidate",
                                 side_effect=lambda *_: (analyzed.copy(), [], {})):
                project = pipeline.prepare(source_tiffs(source), destination)
            reopened = DatasetProject.open(project.root)
            self.assertEqual(reopened.source_folder, source)
            self.assertEqual(reopened.stage3["base_name"].tolist(), ["F01", "F02"])
            self.assertEqual(reopened.stage3["tif_path"].tolist(), [str(p) for p in targets])
            self.assertEqual(set(reopened.fov_results()), {"F01", "F02"})
        self.assertEqual(original, [(p.stat().st_size, p.stat().st_mtime_ns) for p in targets])

    def test_duplicate_links_to_one_tiff_are_rejected_before_workspace_creation(self):
        source = self.root / "duplicate-links"
        source.mkdir()
        for index in (1, 2):
            (source / f"acq_{index:02d}.tif").symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "distinct"):
            DatasetProject.create_workspace(source, self.root / "workspace")
        self.assertFalse((self.root / "workspace").exists())
        with self.assertRaisesRegex(ValueError, "distinct"):
            pipeline.prepare(source_tiffs(source), self.root / "prepared")
        self.assertFalse((self.root / "prepared").exists())

    def test_workspace_rejects_retargeted_source_links(self):
        source, targets = self.linked_source()
        project = DatasetProject.create_workspace(source, self.root / "workspace")
        link = source / "acq_01.tif"
        link.unlink()
        link.symlink_to(targets[1])
        with self.assertRaisesRegex(ValueError, "link target changed"):
            DatasetProject.open(project.root)

    def test_source_switch_clears_all_active_workspace_and_review_state(self):
        from PyQt5 import QtWidgets
        original = self.project()
        window = self.gui(original)
        window.check_visible()
        window.evidence_stage.setCurrentIndex(5)
        window.export_selection.setCurrentIndex(1)
        window.progress_label.setText("Old dataset complete")
        other, _ = self.distinct_fields(2)
        with patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=""):
            window.add_tiffs()
        self.assertIs(window.project, original)
        window.select_source_folder(other, choose_workspace=False)
        self.assertIsNone(window.project)
        self.assertIsNone(window.current_key)
        self.assertEqual(window.table.rowCount(), 0)
        self.assertEqual(window.split_table.rowCount(), 0)
        self.assertEqual(window.checked_keys, set())
        self.assertEqual(window.dataset_path.text(), "")
        self.assertEqual(len(window.field_canvas.picks), 0)
        self.assertEqual(window.evidence_stage.currentIndex(), 0)
        self.assertEqual(window.export_selection.currentIndex(), 0)
        self.assertNotIn("Old dataset", window.progress_label.text())
        self.assertEqual(window.tiff_list.count(), 2)
        self.assertEqual(window.recent_workspaces.count(), 1)
        self.assertTrue(original.root.is_dir())
        with self.assertRaisesRegex(ValueError, "different TIFF folder"):
            window.open_workspace_path(original.root)
        window.select_source_folder(self.root, choose_workspace=False)
        self.assertEqual(window.recent_workspaces.count(), 2)

    def test_automatic_ten_percent_split_is_deterministic_and_whole_field(self):
        _, rows = self.distinct_fields(20)
        project = DatasetProject.create(self.root / "workspace", rows, final=rows)
        project.assign_automatic_split(10)
        self.assertEqual({field for field, split in project.manifest["splits"].items()
                          if split == "test"}, {"F10", "F20"})
        self.assertTrue(project.final_is_current)
        self.assertTrue(project.manifest["split_configured"])
        self.assertEqual(project.rows("final").groupby("tif_path")["dataset_split"].nunique().max(), 1)
        before = project.manifest["splits"].copy()
        project.assign_automatic_split(10)
        self.assertEqual(project.manifest["splits"], before)
        for value in (0, 100, np.nan):
            with self.assertRaises(ValueError):
                project.assign_automatic_split(value)

    def test_automatic_split_never_promotes_failed_or_uncalibrated_objects(self):
        _, rows = self.distinct_fields(2)
        final = rows.copy()
        final.loc[1, "gt_eligible"] = 0
        project = DatasetProject.create(self.root / "workspace", rows, final=final)
        with self.assertRaisesRegex(ValueError, "at least two"):
            project.assign_automatic_split()
        self.assertEqual(int(project.final["gt_eligible"].sum()), 1)
        other = DatasetProject.create(self.root / "partial", rows, final=rows.iloc[:1])
        self.assertEqual(len(other.rows("spatial")), 2)
        self.assertEqual(export_preview(other, dataset=False)["accepted_beads"], 1)
        with self.assertRaisesRegex(ValueError, "at least two"):
            other.assign_automatic_split()

    def test_automatic_split_rejects_multiple_aliases_for_one_tiff(self):
        with self.assertRaisesRegex(ValueError, "multiple field IDs"):
            self.project().assign_automatic_split()

    def test_continuation_keeps_saved_final_overrides_and_versions_exports(self):
        project = self.project()
        project.save_review(("F01", 0), "final", "accept", .5, "retained override")
        with patch.object(pipeline, "calibrate", side_effect=AssertionError("Must not refit saved final reviews")):
            first = pipeline.run_to_dataset(project)
            second = pipeline.run_to_dataset(project)
        self.assertNotEqual(first["export"]["root"], second["export"]["root"])
        self.assertTrue(Path(first["export"]["root"]).is_dir())
        self.assertEqual(len(project.manifest["exports"]), 2)
        self.assertEqual(project.final.iloc[0]["human_focus_index"], .5)
        metadata = pd.read_csv(Path(second["export"]["root"]) / "data_train/label_metadata.csv")
        self.assertTrue((metadata["z_nm"] == (metadata["source_frame"] - 1 - .5) * 50).all())
        window = self.gui()
        window._pipeline_finished(second)
        self.assertEqual(window.stage(), "spatial")
        self.assertEqual(window.tabs.currentIndex(), 1)
        self.assertFalse(window.save_button.isEnabled())
        self.assertEqual(window.table.rowCount(), 2)
        window.copy_dataset_path()
        from PyQt5 import QtWidgets
        self.assertEqual(QtWidgets.QApplication.clipboard().text(), second["export"]["root"])
        window.edit_spatial_candidate()
        self.assertEqual(window.stage(), "final")
        self.assertTrue(window.save_button.isEnabled())

    def test_continuation_recomputes_stale_initial_reviews_not_current_final_edits(self):
        project = self.project()
        project.save_review(("F01", 0), "stage3", "accept", .5)
        def finish_calibration(current, progress, cancelled):
            current.install_final(self.rows.copy(), "runs/test", current.fingerprint())
            return current
        with patch.object(pipeline, "calibrate", side_effect=finish_calibration) as calibrate:
            pipeline.run_to_dataset(project)
        calibrate.assert_called_once()
        self.assertEqual(project.stage3.iloc[0]["initial_focus_index"], .5)

    def test_full_pipeline_runs_to_real_mat_export_and_preserves_stage_evidence(self):
        # Stub numerical boundaries; exercise orchestration, diagnostics, gates and MAT export.
        source = self.root / "raw"
        source.mkdir()
        plane = np.full((704, 704), 100, dtype=np.uint16)
        plane[322:382, 322:382] = self.stack[-1, 62:122, 60:120]
        plane[452:512, 452:512] = self.stack[-1, 62:122, 60:120]
        for index in (1, 2):
            tifffile.imwrite(source / f"acq_{index:02d}.tif",
                             np.broadcast_to(plane, (41, 704, 704)), photometric="minisblack")
        project = DatasetProject.create_workspace(source, self.root / "automatic")
        original = [(p.stat().st_size, p.stat().st_mtime_ns) for p in project.source_paths]
        candidates = [dict(candidate_id=i, x=x, y=x, stage1_passed=True)
                      for i, x in enumerate((352, 482))]
        def analyze(_stack, candidate):
            return dict(candidate, initial_focus_index=20, symmetry_candidate_count=5), [], {}
        def fits(fields, _consensus, _output, _step):
            expected = np.arange(-20, 21) * 50
            return [dict(candidate, base_name=field, stage5_status="ZFIX_COMPUTED",
                         zfit_local_frame_count=41, zfit_local_median_abs_error_nm=1,
                         zfit_local_p90_abs_error_nm=2, zfit_local_slope=1,
                         zfit_local_spearman=1, zfix_proposed_shift_nm=25,
                         expected_z_nm=expected, zfit_curve_nm=expected + 25,
                         zfit_correlation_curve=np.ones(41),
                         zfit_used_mask=np.ones(41, bool), zfit_local_mask=np.ones(41, bool))
                    for field, result in fields.items() for candidate in result["candidates"]]
        consensus = {"passed": True, "validation": {"status": "TEST_VALIDATED"},
                     "spline": {"psf_volume": np.ones((5, 9, 9)) / 81,
                                "z_axis_nm": np.arange(-2, 3) * 50}}
        from PyQt5 import QtWidgets
        window = self.gui(project)
        self.assertTrue(window.full_pipeline_button.isEnabled())
        with patch.object(algorithms, "detect_all_z_candidates", return_value=(candidates, plane, [])), \
                patch.object(algorithms, "analyze_lobe_candidate", side_effect=analyze), \
                patch.object(algorithms, "build_stage4_consensus", return_value=consensus), \
                patch.object(algorithms, "run_stage5_zfix", side_effect=fits), \
                patch.object(window, "_pipeline_finished", wraps=window._pipeline_finished) as finished, \
                patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window.full_pipeline_button.click()
            self.assertIsNotNone(window.worker)
            self.assertFalse(window.source_bar.isEnabled())
            self.assertTrue(window.worker.wait(60000))
            self.application.processEvents()
        warning.assert_not_called()
        finished.assert_called_once()
        result = finished.call_args.args[0]
        self.assertIsNone(window.worker)
        self.assertEqual(window.stage(), "spatial")
        self.assertEqual(window.tabs.currentIndex(), 1)
        self.assertTrue(window.copy_dataset_button.isEnabled())
        self.assertEqual(window.table.rowCount(), 4)
        prepared = DatasetProject.open(project.root)
        self.assertTrue(prepared.final_is_current)
        self.assertEqual(prepared.manifest["automatic_test_percent"], 10)
        previews = prepared.manifest["preparation_previews"] + prepared.manifest["calibration_previews"]
        self.assertEqual({entry["stage"] for entry in previews}, set(range(1, 7)))
        self.assertTrue(all((project.root / entry["path"]).is_file() for entry in previews))
        curve = pd.read_csv(project.root / prepared.manifest["calibration_run"] / "05_psf_zfix/object_0001_curves.csv")
        self.assertTrue((curve["fitted_minus_retained_shift_nm"] == curve["expected_z_nm"]).all())
        self.assertTrue(curve["zfit_used_mask"].all())
        root = Path(result["export"]["root"])
        self.assertTrue(root.is_relative_to(project.root))
        self.assertEqual(result["export"]["train_samples"], 82)
        self.assertEqual(result["export"]["test_samples"], 82)
        samples = pd.read_csv(root / "sample_manifest.csv")
        self.assertEqual(samples.groupby("base_name")["split"].nunique().max(), 1)
        np.testing.assert_array_equal(sio.loadmat(root / "data_train/clean/im1.mat")["I0"],
                                      sio.loadmat(root / "data_train/noise/im1.mat")["g"])
        from main_workbench.adaptation import validate_source_dataset
        from main_workbench.inference import CheckpointConfig
        from main_workbench.noise import select_gt_preview
        validated, counts = validate_source_dataset(root, CheckpointConfig.from_checkpoint())
        self.assertEqual(validated, root)
        self.assertEqual(counts, {"data_train": 82, "data_test": 82})
        examples = select_gt_preview(root, 6)
        self.assertEqual(len(examples), 6)
        self.assertEqual({example["source_video"] for example in examples}, {"F01"})
        self.assertFalse(list(root.rglob("*.tif")))
        self.assertEqual(original, [(p.stat().st_size, p.stat().st_mtime_ns) for p in project.source_paths])
        self.assertIn("GT dataset ready", window.log.toPlainText())
        failed = DatasetProject.create_workspace(source, self.root / "failed-consensus")
        with patch.object(algorithms, "detect_all_z_candidates", return_value=(candidates, plane, [])), \
                patch.object(algorithms, "analyze_lobe_candidate", side_effect=analyze), \
                patch.object(algorithms, "build_stage4_consensus", return_value={
                    "passed": False, "validation": {"status": "TEST_CONSENSUS_FAILED"}}):
            with self.assertRaisesRegex(ValueError, "at least two"):
                pipeline.run_full_pipeline(failed, Calibration())
        preserved = DatasetProject.open(failed.root)
        self.assertTrue(preserved.final_is_current)
        self.assertFalse(preserved.final["gt_eligible"].map(true_value).any())
        self.assertNotIn("latest_gt_dataset", preserved.manifest)
        self.assertTrue((failed.root / preserved.manifest["calibration_run"] /
                         "04_consensus_psf/consensus_preview.png").is_file())

    def test_preparation_layout_keeps_stage_evidence_visible_with_log_open(self):
        from PyQt5 import QtCore
        source, _ = self.distinct_fields(2)
        project = DatasetProject.create_workspace(source, self.root / "draft")
        window = self.gui(project)
        window.show()
        for width, height in ((1440, 900), (1800, 1080)):
            for log_visible in (False, True):
                window.resize(width, height)
                window.log_toggle.setChecked(log_visible)
                self.application.processEvents()
                self.assertEqual((window.width(), window.height()), (width, height))
                self.assertGreaterEqual(window.evidence_image.height(), 150)
                self.assertGreaterEqual(window.evidence_image.width(), 600)
                self.assertEqual(window.tiff_list.item(0).text(), "field_01.tif")
                self.assertEqual(window.tiff_list.item(0).data(QtCore.Qt.UserRole), str(source / "field_01.tif"))

    def test_full_pipeline_errors_reload_completed_stages_without_claiming_success(self):
        from PyQt5 import QtWidgets
        project = self.project()
        window = self.gui(project)
        project.save_review(("F01", 0), "final", "reject", 1)
        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            window._operation_failed("Stopped before export: no accepted test field")
        warning.assert_called_once()
        self.assertEqual(window.stage(), "spatial")
        self.assertEqual(window.project.rows("final").iloc[0]["effective_decision"], "reject")
        self.assertIn("Operation did not complete", window.progress_label.text())
        self.assertNotIn("latest_gt_dataset", window.project.manifest)

    def test_single_source_automatic_run_stops_before_detection(self):
        project = DatasetProject.create_workspace(self.root, self.root / "draft")
        with patch.object(pipeline, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, "at least two source TIFF"):
                pipeline.run_full_pipeline(project, Calibration())
        prepare.assert_not_called()
        self.assertTrue(DatasetProject.open(project.root).manifest["draft"])


class SpatialMapResizeTests(unittest.TestCase):
    def test_spatial_labels_stay_inside_canvas_at_both_window_sizes(self):
        from types import SimpleNamespace
        from PyQt5 import QtCore, QtTest, QtWidgets
        from gpp_dataset_preparations.app import DatasetPreparationsWindow
        from gpp_dataset_preparations.project import spatial_columns

        class MemoryCache:
            image = np.zeros((1000, 1000), dtype=np.float32)

            def frame_count(self, _path):
                return 121

            def frame(self, _path, _index):
                return self.image

            def close(self):
                pass

        rows = spatial_columns(pd.DataFrame([{
            "base_name": "F01", "candidate_id": 0, "tif_path": "in-memory",
            "x": 695.5, "y": 428.0, "frame_width": 1000, "frame_height": 1000,
            "num_frames": 121, "initial_focus_index": 39.0, "display_focus_index": 39.0,
            "effective_decision": "accept", "decision_source": "human", "dataset_split": "train",
            "has_final_review": True, "auto_quality_status": "AUTO_REVIEW_WARNING",
            "lobe_status": "STRENGTH_PEAK_SYMMETRY_FAILED", "track_points": 41,
            "median_lobe_balance": .866, "midpoint_residual_p90_px": .75,
            "zfit_local_median_corr": .859, "zfit_local_median_abs_error_nm": 50,
            "zfit_local_p90_abs_error_nm": 200, "zfit_applied_shift_nm": -300,
            "zfit_failure_reasons": np.nan,
        }]))
        project = SimpleNamespace(
            root=Path("in-memory dataset"), calibration=Calibration(), stage3=rows,
            final_is_current=True, rows=lambda _stage="stage3": rows.copy(),
            summary=lambda: "1 candidate · final calibration current")
        application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        settings_root = Path(__file__).resolve().parent.parent / ".local" / ("spatial-settings-" + uuid.uuid4().hex)
        settings_root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, settings_root)
        settings = QtCore.QSettings(str(settings_root / "ui.ini"), QtCore.QSettings.IniFormat)
        window = DatasetPreparationsWindow(settings=settings)
        cache = MemoryCache()
        window.cache = window.field_canvas.cache = window.strip.cache = cache
        window.load_project(project)
        window.workspace_label.set_path("/chosen/" + "long-workspace-folder/" * 30)
        window.show()
        application.processEvents()
        crops = [axis.images[0].get_array().copy() for axis in window.strip.figure.axes]
        titles = [axis.get_title() for axis in window.strip.figure.axes]
        strip_height = window.strip.height()
        try:
            for width, height, more_filters in (
                    (1800, 1080, False), (1440, 900, False),
                    (1440, 900, True), (1800, 1080, True), (1800, 1080, False)):
                with self.subTest(width=width, height=height, more_filters=more_filters):
                    window.more_filters.setChecked(more_filters)
                    window.resize(width, height)
                    QtTest.QTest.qWait(40)
                    window.field_canvas.draw()
                    application.processEvents()
                    self.assertEqual((window.width(), window.height()), (width, height))
                    self.assertIn("…", window.workspace_label.text())
                    self.assertLessEqual(abs(
                        window.workspace_button.y() + window.workspace_button.height() / 2
                        - window.recent_workspaces.y() - window.recent_workspaces.height() / 2), 1)
                    canvas = window.field_canvas
                    axis = canvas.figure.axes[0]
                    renderer = canvas.get_renderer()
                    bounds = canvas.figure.bbox
                    artists = [axis.xaxis.label, axis.yaxis.label, axis.title]
                    for dimension, limits in ((axis.xaxis, axis.get_xlim()),
                                              (axis.yaxis, axis.get_ylim())):
                        artists += [tick.label1 for tick in dimension.get_major_ticks()
                                    if min(limits) <= tick.get_loc() <= max(limits)]
                    for artist in artists:
                        if not artist.get_visible() or not artist.get_text():
                            continue
                        box = artist.get_window_extent(renderer)
                        self.assertGreaterEqual(box.x0, bounds.x0 - .5, artist.get_text())
                        self.assertGreaterEqual(box.y0, bounds.y0 - .5, artist.get_text())
                        self.assertLessEqual(box.x1, bounds.x1 + .5, artist.get_text())
                        self.assertLessEqual(box.y1, bounds.y1 + .5, artist.get_text())
                    self.assertLessEqual(
                        canvas.mapToGlobal(QtCore.QPoint(0, canvas.height())).y(),
                        window.strip.mapToGlobal(QtCore.QPoint(0, 0)).y())
                    self.assertEqual(axis.get_xlim(), (-1.08, 1.08))
                    self.assertEqual(axis.get_ylim(), (1.08, -1.08))
                    self.assertEqual(axis.get_aspect(), 1.0)
                    annotation = next(iter(canvas.picks))
                    self.assertEqual(annotation.xy, (rows.iloc[0]["field_x"], rows.iloc[0]["field_y"]))
                    self.assertEqual(len(window.strip.figure.axes), 9)
                    self.assertEqual(window.strip.height(), strip_height)
                    for strip_axis, crop, title in zip(window.strip.figure.axes, crops, titles):
                        np.testing.assert_array_equal(strip_axis.images[0].get_array(), crop)
                        self.assertEqual(strip_axis.get_title(), title)
        finally:
            window.close()
            application.processEvents()


if __name__ == "__main__":
    unittest.main()
