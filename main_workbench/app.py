"""FineLocNet Workbench: localization, review, reporting, and adaptation."""

import argparse
import copy
import json
import math
import sys
import traceback
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
from PyQt5 import QtCore, QtGui, QtWidgets

from . import __version__, _widgets, pipeline
from .adaptation import (
    prepare_in_subprocess,
    train_prepared,
    training_checkpoint,
    training_model_directory,
    validate_source_dataset,
)
from .inference import BUNDLED_CHECKPOINT, CheckpointConfig
from .modality import detect_tiff_modality
from .noise import NoiseOptions, gt_preview_label
from .project import Project
from .report import export_html_report_subprocess
from .roi import CUTOFF_REL
from .storage import DEFAULT_PIXEL_SIZE_NM
from .track_editing import detect_jump_outliers
from .tracking import fill_track_gaps
from .view_data import VideoReader, VideoView
from .viewer import (
    DEFAULT_DISPLAY_GAMMA,
    EnsembleWidget,
    RegistrationSettingsDialog,
    RelativeMSDWidget,
    VideoWidget,
)


OPERATION_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError)
ROI_CUTOFF_SCALE = 100
LOW_ROI_CUTOFF = 2
GAMMA_SCALE = 10
DEFAULT_PROCESSING_OPTIONS = {
    "eps_px": 12.0,
    "min_samples": 5,
    "min_age": 3,
    "z_weight": 0.0,
}


def _user_settings():
    return QtCore.QSettings(
        QtCore.QSettings.IniFormat,
        QtCore.QSettings.UserScope,
        "FineLocNet",
        "Workbench",
    )


class JobThread(QtCore.QThread):
    progress = QtCore.pyqtSignal(str)
    completed = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, operation, parent=None):
        super().__init__(parent)
        self.operation = operation

    def run(self):
        try:
            result = self.operation(self.progress.emit)
        except OPERATION_ERRORS:
            self.failed.emit(traceback.format_exc())
        else:
            self.completed.emit(result)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, data_folder=None, settings=None):
        super().__init__()
        self.setWindowTitle("FineLocNet Workbench")
        self.resize(1500, 900)
        self.project = None
        self.cur_vr = None
        self.tracks = pd.DataFrame(columns=["frame", "id", "x", "y", "z"])
        self.selected_beads = set()
        self._removed_points = []
        self._job = None
        self._loading = False
        self._video_loading = False
        self._video_generation = 0
        self._video_worker = None
        self._pending_video = None
        self._video_reader = VideoReader()
        self._gamma_video_key = None
        self._closing = False
        self._video_timer = QtCore.QTimer(self)
        self._video_timer.setSingleShot(True)
        self._video_timer.setInterval(40)
        self._video_timer.timeout.connect(self._start_video_load)
        self._prepared_run = None
        self._preview_pixmaps = []
        self._trained_checkpoint = None
        self._processing_options = DEFAULT_PROCESSING_OPTIONS.copy()
        self.settings = settings if settings is not None else _user_settings()
        self._recent_folders = []
        self._recent_gt_folders = []
        self._recent_models = []
        self._session_model_path = None
        self._noise_options = NoiseOptions()
        self._detected_noise_snr = None
        self._noise_slider_max_scale = 2.0
        self._build_ui()
        last = self._invoke(self._load_folder_history)
        self._invoke(self._load_model_history)
        self._invoke(self._load_gt_folder_history)
        if data_folder is not None:
            self._invoke(self.open_data_folder, Path(data_folder))
        else:
            if last:
                self._invoke(self.open_data_folder, last)
        self._update_model_label()
        self._update_enabled()

    def _button(self, text, handler, tooltip=""):
        button = QtWidgets.QPushButton(text)
        button.setToolTip(tooltip or text)
        button.clicked.connect(lambda _checked=False: self._invoke(handler))
        return button

    def _info(self, title, text):
        button = QtWidgets.QToolButton()
        button.setText("(i)")
        button.setToolTip(title)
        button.clicked.connect(
            lambda: QtWidgets.QMessageBox.information(self, title, text)
        )
        return button

    def _invoke(self, operation, *arguments):
        try:
            return operation(*arguments)
        except OPERATION_ERRORS:
            self._show_error(traceback.format_exc())
            return None

    def _show_error(self, message):
        self.log(message)
        QtWidgets.QMessageBox.critical(self, "FineLocNet Workbench", message)

    def log(self, message):
        self.log_view.appendPlainText(str(message))
        self.training_log_view.appendPlainText(str(message))
        if str(message).strip():
            self.statusBar().showMessage(str(message).splitlines()[-1])

    def _build_ui(self):
        central = QtWidgets.QWidget()
        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)
        self.folder_controls = QtWidgets.QWidget()
        folder_layout = QtWidgets.QHBoxLayout(self.folder_controls)
        folder_layout.setContentsMargins(0, 0, 0, 0)
        folder_row = folder_layout
        root_layout.addWidget(self.folder_controls)
        self.mode_tabs = QtWidgets.QTabWidget()
        self.inference_workspace = QtWidgets.QWidget()
        outer = QtWidgets.QHBoxLayout(self.inference_workspace)
        outer.setContentsMargins(0, 0, 0, 0)
        self.mode_tabs.addTab(self.inference_workspace, "Inference")
        root_layout.addWidget(self.mode_tabs, 1)
        self.sidebar = QtWidgets.QWidget()
        left = QtWidgets.QVBoxLayout(self.sidebar)
        self.left_mode_stack = QtWidgets.QStackedWidget()
        self.left_mode_stack.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored
        )
        left.addWidget(self.left_mode_stack, 1)
        inference_panel = QtWidgets.QWidget()
        inference_layout = QtWidgets.QVBoxLayout(inference_panel)
        inference_layout.setContentsMargins(4, 6, 4, 6)
        self.folder_button = self._button(
            "Choose new data folder...",
            self.choose_data_folder,
            "Select the folder containing TIFF videos. Settings and results are managed automatically.",
        )
        folder_row.addWidget(self.folder_button)
        self.recent_folders_combo = QtWidgets.QComboBox()
        self.recent_folders_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.recent_folders_combo.setMinimumContentsLength(15)
        self.recent_folders_combo.setToolTip("Reopen a recent data folder.")
        self.recent_folders_combo.activated.connect(
            lambda index: self._invoke(self.open_recent_folder, index)
        )
        folder_row.addWidget(QtWidgets.QLabel("Recent folders:"))
        folder_row.addWidget(self.recent_folders_combo, 1)
        folder_row.addWidget(QtWidgets.QLabel("Selected:"))
        self.folder_label = QtWidgets.QLineEdit()
        self.folder_label.setReadOnly(True)
        self.folder_label.setPlaceholderText("Choose a TIFF data folder")
        folder_row.addWidget(self.folder_label, 2)
        self.inputs_group = QtWidgets.QGroupBox("Input videos")
        inputs = QtWidgets.QVBoxLayout(self.inputs_group)
        input_buttons = QtWidgets.QHBoxLayout()
        self.refresh_folder_button = self._button(
            "Refresh TIFF list",
            self.refresh_data_folder,
            "Scan the same data folder again. Existing settings and result files are preserved.",
        )
        input_buttons.addWidget(self.refresh_folder_button)
        input_buttons.addWidget(
            self._button("Select all", lambda: self.video_table.selectAll())
        )
        inputs.addLayout(input_buttons)
        self.video_table = QtWidgets.QTableWidget(0, 3)
        self.video_table.setHorizontalHeaderLabels(["Video", "Channels", "Result"])
        self.video_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.video_table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.video_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.video_table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.Stretch
        )
        for column in (1, 2):
            self.video_table.horizontalHeader().setSectionResizeMode(
                column, QtWidgets.QHeaderView.ResizeToContents
            )
        self.video_table.setTextElideMode(QtCore.Qt.ElideLeft)
        self.video_table.setWordWrap(False)
        self.video_table.setMinimumHeight(120)
        self.video_table.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding
        )
        self.video_table.currentCellChanged.connect(
            lambda row, _column, old_row, _old_column: (
                self._invoke(self.load_row, row) if row != old_row else None
            )
        )
        self.video_table.itemSelectionChanged.connect(self._selection_changed)
        inputs.addWidget(self.video_table, 1)
        selected_hint = QtWidgets.QLabel("Ctrl / Shift: select a batch")
        selected_hint.setStyleSheet("color: #666;")
        inputs.addWidget(selected_hint)

        self.setup_group = QtWidgets.QGroupBox("1. Video settings")
        setup = QtWidgets.QFormLayout(self.setup_group)
        self.dna_combo = QtWidgets.QComboBox()
        self.cell_combo = QtWidgets.QComboBox()
        for combo in (self.dna_combo, self.cell_combo):
            combo.setSizeAdjustPolicy(
                QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(8)
        self.cell_combo.setToolTip(
            "Optional cell reference. For single-channel videos, choose the same channel for masked-image registration, or None for absolute analysis only."
        )
        self.dna_combo.currentIndexChanged.connect(self._refresh_cell_channels)
        self.pixel_spin = self._double_spin(0, 100000, 3, DEFAULT_PIXEL_SIZE_NM)
        self.pixel_spin.setSpecialValueText("Set pixel size")
        self.interval_spin = self._double_spin(0, 100000, 6, 0)
        self.interval_spin.setSpecialValueText("Set frame interval")
        self.dna_combo.setToolTip(
            "PSF / object channel used for ROI detection and inference."
        )
        setup.addRow("Object channel:", self.dna_combo)
        setup.addRow("Cell reference:", self.cell_combo)
        setup.addRow("XY pixel size (nm):", self.pixel_spin)
        setup.addRow("Frame interval (s):", self.interval_spin)
        setup.addRow(
            self._button(
                "Confirm and save",
                self.save_setup,
                "Confirm channel roles and calibration; apply these values to every selected video.",
            )
        )
        self.model_group = QtWidgets.QGroupBox("Model")
        model_layout = QtWidgets.QVBoxLayout(self.model_group)
        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.model_combo.setMinimumContentsLength(15)
        self.model_combo.activated.connect(
            lambda index: self._invoke(self.select_model_entry, index)
        )
        model_buttons = QtWidgets.QHBoxLayout()
        model_buttons.addWidget(self.model_combo, 1)
        model_buttons.addWidget(
            self._button(
                "Browse...",
                self.choose_model,
                "Choose .pt/.pth weights with their matching .json, or an original ckpt_* file beside setup_params.json.",
            )
        )
        model_layout.addLayout(model_buttons)
        gpu_row = QtWidgets.QHBoxLayout()
        gpu_row.addWidget(QtWidgets.QLabel("NVIDIA GPU index:"))
        self.gpu_spin = QtWidgets.QSpinBox()
        self.gpu_spin.setRange(0, 31)
        gpu_row.addWidget(self.gpu_spin)
        model_layout.addLayout(gpu_row)
        inference_layout.addWidget(self.model_group)
        inference_layout.addWidget(self.inputs_group, 1)
        inference_layout.addWidget(self.setup_group)
        self.processing_settings_button = self._button(
            "3. FineLocNet postprocessing...",
            lambda: self.processing_settings("postprocessing"),
            "Convert the network intensity volume and offsets into 3D detections.",
        )
        self.dbscan_settings_button = self._button(
            "4. DBSCAN tracking...",
            lambda: self.processing_settings("tracking"),
            "Group detections into object tracks. MSD fills missing frames automatically.",
        )
        self.sidebar.setMinimumWidth(420)
        self.sidebar.setMaximumWidth(420)
        self.sidebar.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Ignored
        )
        outer.addWidget(self.sidebar)

        self.tabs = QtWidgets.QTabWidget()
        self.detect_button = self._button("Detect ROIs", self.detect_selected)
        self.localize_button = self._button(
            "Run inference + analysis",
            self.process_selected,
            "Run FineLocNet, postprocessing, DBSCAN, absolute MSD and, when a cell channel is assigned, registration and relative MSD for all selected videos.",
        )
        inference_actions = QtWidgets.QHBoxLayout()
        inference_actions.addWidget(self.localize_button, 1)
        inference_actions.addWidget(
            self._info(
                "Inference and analysis",
                "1. Select videos and confirm/save their channels and calibration.\n"
                "2. Use the left ROI controls to detect and review 176 x 176 boxes in the right preview. Edits are saved automatically.\n"
                "3. Review FineLocNet postprocessing settings.\n"
                "4. Review DBSCAN tracking settings.\n"
                "Then run inference + analysis. FineLocNet postprocessing, DBSCAN tracks and MSD run together. "
                "Cell movement and relative MSD also run when a cell-reference channel is assigned.\n\n"
                "Choose no cell reference for absolute-only analysis. Re-track this video reuses saved detections; "
                "re-register reuses reviewed tracks. Both replace the corresponding existing analysis.\n"
                "Export selected videos from Ensemble report; export one video from Track data.",
            )
        )
        self.video_widget = VideoWidget()
        roi_controls = self.video_widget.roi_controls.layout()
        roi_settings = QtWidgets.QGridLayout()
        roi_settings.setColumnStretch(1, 1)
        self.roi_cutoff_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.roi_cutoff_slider.setRange(50, 30 * ROI_CUTOFF_SCALE)
        self.roi_cutoff_slider.setSingleStep(10)
        self.roi_cutoff_slider.setPageStep(ROI_CUTOFF_SCALE)
        self.roi_cutoff_slider.setTracking(False)
        self.roi_cutoff_slider.setToolTip(
            "Lower to find dimmer spots. Release to replace this video's ROI boxes."
        )
        self.roi_cutoff_value = QtWidgets.QLabel()
        self._restore_roi_cutoff(CUTOFF_REL)
        self.roi_cutoff_slider.valueChanged.connect(self._roi_cutoff_changed)
        self.roi_cutoff_slider.sliderMoved.connect(self._show_roi_cutoff)
        self.roi_cutoff_reset_button = self._button(
            "Reset",
            lambda: self.roi_cutoff_slider.setValue(round(CUTOFF_REL * ROI_CUTOFF_SCALE)),
            f"Restore the default cutoff ({CUTOFF_REL:g}) and update ROIs.",
        )
        self.gamma_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.gamma_slider.setRange(1, 5 * GAMMA_SCALE)
        self.gamma_slider.setTracking(False)
        self.gamma_slider.setToolTip(
            "Move right to brighten dim detail in both previews. Display only."
        )
        self.gamma_value = QtWidgets.QLabel()
        self.gamma_reset_button = self._button(
            "Reset", self._reset_preview_gamma, "Restore gamma to 1.0."
        )
        self.gamma_slider.valueChanged.connect(self._preview_gamma_changed)
        self.gamma_slider.sliderMoved.connect(
            lambda value: self.gamma_value.setText(f"{value / GAMMA_SCALE:.1f}")
        )
        self._reset_preview_gamma()
        for row, (title, slider, readout, reset) in enumerate(
            (
                ("Gamma", self.gamma_slider, self.gamma_value, self.gamma_reset_button),
                (
                    "Local cutoff",
                    self.roi_cutoff_slider,
                    self.roi_cutoff_value,
                    self.roi_cutoff_reset_button,
                ),
            )
        ):
            label = QtWidgets.QLabel(title)
            label.setBuddy(slider)
            slider.setAccessibleName(title)
            reset.setAccessibleName(f"Reset {title.lower()}")
            readout.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            roi_settings.addWidget(label, row, 0)
            roi_settings.addWidget(slider, row, 1)
            roi_settings.addWidget(readout, row, 2)
            roi_settings.addWidget(reset, row, 3)

        roi_actions = self.video_widget.roi_actions
        roi_actions.insertWidget(0, self.detect_button)
        roi_actions.insertWidget(
            1,
            self._info(
                "Detect and review ROIs",
                "For each pixel, detection takes the highest value across all frames of the "
                "object channel. It smooths this projection, subtracts a broader background, "
                "and looks for peaks that stand above their surroundings in both directions.\n\n"
                "The cutoff is measured against local noise, so a dim spot can be found "
                "even when another part of the field is very bright. Start at the default "
                f"({CUTOFF_REL:g}); lower it for dimmer spots or raise it to reject weak candidates. "
                "Zero accepted peaks means there are no automatic boxes to review.\n\n"
                "Nearby peaks are grouped into 176 x 176 boxes where they fit. Releasing "
                "Local cutoff replaces the current video's ROI boxes, including manual "
                "edits. Below 2, detection may take longer and asks before starting. "
                "Detect ROIs applies the cutoff to all selected videos. The cutoff row's "
                "Reset restores the default.\n\n"
                "Before tracking, green crosses mark proposed spot centers. Raise Gamma "
                "to see dim detail in both panes; its Reset restores 1.0. Gamma changes "
                "the display only. Use Move, Add or Remove in the right pane and click "
                "the active tool again to exit editing.",
            )
        )
        roi_controls.insertLayout(0, roi_settings)
        self.video_widget.layout().removeWidget(self.video_widget.roi_controls)
        inference_layout.addWidget(self.video_widget.roi_controls)
        inference_layout.addWidget(self.processing_settings_button)
        inference_layout.addWidget(self.dbscan_settings_button)
        inference_layout.addLayout(inference_actions)
        self.video_widget.setMinimumHeight(220)
        self.review_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.review_splitter.setChildrenCollapsible(False)
        self.review_splitter.setHandleWidth(10)
        self.review_splitter.setStyleSheet(
            "QSplitter::handle:vertical { background: #3a7bd5; height: 8px; "
            "margin: 1px 4px; border-radius: 3px; } "
            "QSplitter::handle:vertical:hover { background: #2456a0; }"
        )
        self.review_splitter.addWidget(self.video_widget)
        self.analysis_panel = QtWidgets.QWidget()
        analysis_layout = QtWidgets.QHBoxLayout(self.analysis_panel)
        self.dna_panel = QtWidgets.QWidget()
        self.dna_panel.setMaximumWidth(240)
        selection_layout = QtWidgets.QVBoxLayout(self.dna_panel)
        selection_layout.setContentsMargins(0, 0, 0, 0)
        lists_layout = QtWidgets.QHBoxLayout()
        self.bead_list = QtWidgets.QListWidget()
        self.ensemble_bead_list = QtWidgets.QListWidget()
        for widget, label in (
            (self.bead_list, "Show"),
            (self.ensemble_bead_list, "Ensemble"),
        ):
            column = QtWidgets.QVBoxLayout()
            column.addWidget(QtWidgets.QLabel(label))
            widget.setMaximumWidth(115)
            column.addWidget(widget, 1)
            lists_layout.addLayout(column)
        self.bead_list.setToolTip(
            "Check object IDs to show in the preview and per-video plots."
        )
        self.ensemble_bead_list.setToolTip(
            "Check object IDs to include in ensemble statistics and HTML reports. "
            "Excluding an object does not renumber the others."
        )
        self.bead_list.itemChanged.connect(
            lambda item: self._invoke(self._dna_changed, item)
        )
        self.bead_list.currentItemChanged.connect(
            lambda current, _previous: self._invoke(self._focus_dna, current)
        )
        self.ensemble_bead_list.currentItemChanged.connect(
            lambda current, _previous: self._invoke(self._focus_dna, current)
        )
        self.ensemble_bead_list.itemChanged.connect(
            lambda item: self._invoke(self._dna_changed, item, True)
        )
        selection_layout.addLayout(lists_layout, 1)
        for ensemble, label in ((False, "Show"), (True, "Include")):
            buttons = QtWidgets.QHBoxLayout()
            for checked, suffix in ((True, "all"), (False, "none")):
                buttons.addWidget(
                    self._button(
                        f"{label} {suffix}",
                        lambda e=ensemble, c=checked: self._set_dna_checks(e, c),
                    )
                )
            selection_layout.addLayout(buttons)
        self.dna_status = QtWidgets.QLabel("0 / 0 included")
        selection_layout.addWidget(self.dna_status)
        tracking_group = QtWidgets.QGroupBox("Tracking")
        tracking_layout = QtWidgets.QVBoxLayout(tracking_group)
        tracking_layout.addWidget(QtWidgets.QLabel("DBSCAN"))
        tracking_layout.addWidget(
            self._button(
                "Tracking settings...", lambda: self.processing_settings("tracking")
            )
        )
        self.retrack_current_button = self._button(
            "Re-track this video",
            lambda: self.retrack_selected([str(self._require_current().video_path)]),
        )
        tracking_layout.addWidget(self.retrack_current_button)
        selection_layout.addWidget(tracking_group)
        analysis_layout.addWidget(self.dna_panel)
        self.export_video_button = self._button(
            "Export video HTML report...",
            self.export_current,
            "Export included object IDs, labelled previews, 3D coordinates, trajectories, and MSD.",
        )
        self.right_data_tabs = QtWidgets.QTabWidget()
        self.bead_table = _widgets.BeadTableWidget()
        self.bead_table.layout().addWidget(self.export_video_button)
        self.trajectory_widget = _widgets.Traj3DWidget()
        self.xyz_widget = _widgets.XYZTimeWidget()
        self.msd_widget = _widgets.MSDWidget()
        self.relative_msd_widget = RelativeMSDWidget()
        for widget, label in (
            (self.trajectory_widget, "3D trajectory"),
            (self.xyz_widget, "X/Y/Z vs frame"),
            (self.msd_widget, "Absolute MSD"),
            (self.relative_msd_widget, "Relative MSD"),
        ):
            self.tabs.addTab(widget, label)
        self.right_data_tabs.addTab(self.bead_table, "Track data")
        analysis_layout.addWidget(self.tabs, 1)
        self.analysis_panel.setMinimumHeight(220)
        self.review_splitter.addWidget(self.analysis_panel)
        self.review_splitter.setStretchFactor(0, 3)
        self.review_splitter.setStretchFactor(1, 4)
        self.review_splitter.setSizes([350, 450])

        self.ensemble = EnsembleWidget(self._result_for)
        self.ensemble.export_report_btn.clicked.connect(
            lambda _checked=False: self._invoke(self.export_selected)
        )
        self.workspace_tabs = QtWidgets.QTabWidget()
        self.workspace_tabs.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored
        )
        self.workspace_tabs.setToolTip(
            "Video review shows one result. Ensemble report uses the videos selected on the left."
        )
        self.adaptive_preview = QtWidgets.QLabel(
            "Prepare adaptive data to see its preview here."
        )
        self.adaptive_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.adaptive_preview.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored
        )
        preview_scroll = QtWidgets.QScrollArea()
        preview_scroll.setWidgetResizable(True)
        preview_scroll.setWidget(self.adaptive_preview)
        self.training_preview_tab = QtWidgets.QWidget()
        preview_layout = QtWidgets.QVBoxLayout(self.training_preview_tab)
        preview_layout.addWidget(self._adaptive_noise_controls())
        self.training_example_combo = QtWidgets.QComboBox()
        self.training_example_combo.setToolTip(
            "Inspect each of the sampled GT examples; changing this selection does not prepare more data."
        )
        self.training_example_combo.currentIndexChanged.connect(
            lambda index: self._invoke(self._show_training_example, index)
        )
        example_row = QtWidgets.QHBoxLayout()
        example_row.addWidget(self.training_example_combo, 1)
        example_row.addWidget(
            self._info(
                "Read the training preview",
                "The dropdown selects up to six GT images, each from a different source video "
                "when GT provenance supplies enough sources. Source and frame are shown; "
                "older datasets without provenance are labelled source unknown.\n\n"
                "Adaptive preview, top row: up to four real target ROIs, from least noisy "
                "(highest SNR) to noisiest (lowest SNR), with the nearest 33% and 66% "
                "ranked examples between the true extremes. No synthetic percentile image "
                "is created. The full list remains in Target object SNRs.\n"
                "Bottom row: one raw GT, SNR comparison, highlighted noise-added GT, and "
                "the added Gaussian field. Each dot is a measured example; horizontal lines "
                "show min-max ranges, not uncertainty. The outlined raw-GT dot is the selected image; "
                "the dashed line is the requested SNR. The GT range covers only preview examples.\n\n"
                "Target images share contrast with one another; raw/noised GT share separate "
                "contrast. This does not imply matching absolute brightness across targets and GT. "
                "The added-noise panel uses its own symmetric intensity scale and excludes "
                "the constant baseline shift. Gaussian sigma is in input-intensity units; "
                "correlation sigma is a spatial width in pixels.\n"
                "The orange-bordered target is the saved SNR reference. Its orange/cyan/lime "
                "circles show configured signal/background-inner/background-outer radii "
                "(zero radii are not drawn).",
            )
        )
        preview_layout.addLayout(example_row)
        preview_layout.addWidget(preview_scroll, 1)
        self.inference_scroll = QtWidgets.QScrollArea()
        self.inference_scroll.setWidgetResizable(True)
        self.inference_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.inference_scroll.setWidget(inference_panel)
        self.left_mode_stack.addWidget(self.inference_scroll)
        report_panel = QtWidgets.QWidget()
        report_layout = QtWidgets.QVBoxLayout(report_panel)
        report_layout.addWidget(
            QtWidgets.QLabel("Videos contributing to ensemble report")
        )
        self.report_table = QtWidgets.QTableView()
        self.report_table.setModel(self.video_table.model())
        self.report_table.setSelectionModel(self.video_table.selectionModel())
        self.report_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.report_table.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection
        )
        self.report_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.report_table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.Stretch
        )
        for column in (1, 2):
            self.report_table.horizontalHeader().setSectionResizeMode(
                column, QtWidgets.QHeaderView.ResizeToContents
            )
        self.report_table.setWordWrap(False)
        self.report_table.setTextElideMode(QtCore.Qt.ElideLeft)
        report_layout.addWidget(self.report_table, 1)
        report_buttons = QtWidgets.QHBoxLayout()
        report_buttons.addWidget(
            self._button("Select all tracked", self.select_all_tracked)
        )
        report_buttons.addWidget(
            self._button("Clear selection", self.video_table.clearSelection)
        )
        report_layout.addLayout(report_buttons)
        self.report_selection_label = QtWidgets.QLabel("0 contributing / 0 selected")
        report_layout.addWidget(self.report_selection_label)
        report_layout.addWidget(
            self._button("Export HTML report...", self.export_selected)
        )
        self.left_mode_stack.addWidget(report_panel)
        self.tabs.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored
        )
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        self.log_view.setPlaceholderText("Processing messages and errors appear here.")
        self.right_data_tabs.addTab(self.log_view, "Log")
        self.right_data_tabs.setMinimumWidth(300)
        self.right_data_tabs.setMaximumWidth(360)
        self.right_data_tabs.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Ignored
        )
        self.video_review = QtWidgets.QWidget()
        review_layout = QtWidgets.QHBoxLayout(self.video_review)
        review_layout.setContentsMargins(0, 0, 0, 0)
        review_layout.addWidget(self.review_splitter, 1)
        review_layout.addWidget(self.right_data_tabs)
        self.workspace_tabs.addTab(self.video_review, "Video review")
        self.workspace_tabs.addTab(self.ensemble, "Ensemble report")
        self.workspace_tabs.currentChanged.connect(self._workspace_tab_changed)
        outer.addWidget(self.workspace_tabs, 1)
        self.training_workspace = QtWidgets.QWidget()
        training_layout = QtWidgets.QHBoxLayout(self.training_workspace)
        self.training_sidebar = QtWidgets.QWidget()
        self.training_sidebar.setFixedWidth(420)
        training_controls = QtWidgets.QVBoxLayout(self.training_sidebar)
        self.training_targets_group = QtWidgets.QGroupBox(
            "Target videos for next preparation"
        )
        target_layout = QtWidgets.QVBoxLayout(self.training_targets_group)
        self.training_video_table = QtWidgets.QTableView()
        self.training_video_table.setModel(self.video_table.model())
        self.training_video_table.setSelectionModel(self.video_table.selectionModel())
        self.training_video_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )
        self.training_video_table.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection
        )
        self.training_video_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.training_video_table.setWordWrap(False)
        self.training_video_table.setTextElideMode(QtCore.Qt.ElideLeft)
        self.training_video_table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.Stretch
        )
        self.training_video_table.setMinimumHeight(100)
        self.training_video_table.setMaximumHeight(180)
        target_layout.addWidget(self.training_video_table)
        target_layout.addWidget(
            self._info(
                "Target videos",
                "Choose a TIFF data folder using the top header. Select target videos, "
                "confirm/save their object channel and calibration in Inference, then detect and review their ROIs. "
                "Noise matching uses those saved object ROIs only; it does not require existing inference results.",
            )
        )
        training_scroll = QtWidgets.QScrollArea()
        training_scroll.setWidgetResizable(True)
        training_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        training_scroll.setWidget(self._adaptation_panel())
        training_controls.addWidget(training_scroll, 1)
        training_layout.addWidget(self.training_sidebar)
        self.training_tabs = QtWidgets.QTabWidget()
        self.training_tabs.addTab(self.training_preview_tab, "Preparation preview")
        self.training_log_view = QtWidgets.QPlainTextEdit()
        self.training_log_view.setReadOnly(True)
        self.training_log_view.setMaximumBlockCount(2000)
        self.training_tabs.addTab(self.training_log_view, "Log")
        self.training_snr_table = QtWidgets.QTableWidget(0, 5)
        self.training_snr_table.setHorizontalHeaderLabels(
            ["Target object ROI", "Frame", "Measured SNR", "SNR rank", "Reference"]
        )
        self.training_snr_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.training_snr_table.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.Stretch
        )
        for column in range(1, 5):
            self.training_snr_table.horizontalHeader().setSectionResizeMode(
                column, QtWidgets.QHeaderView.ResizeToContents
            )
        self.training_tabs.addTab(self.training_snr_table, "Target object SNRs")
        self.training_tabs.setTabEnabled(2, False)
        training_layout.addWidget(self.training_tabs, 1)
        self.mode_tabs.addTab(self.training_workspace, "Training")
        self.mode_tabs.setCurrentIndex(0)
        self._training_mode_changed()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumHeight(6)
        self.progress.hide()
        root_layout.addWidget(self.progress)
        self.setCentralWidget(central)
        for widget in (
            self.trajectory_widget,
            self.xyz_widget,
            self.msd_widget,
            self.relative_msd_widget,
        ):
            widget.canvas.mpl_connect(
                "resize_event", lambda event: event.canvas.figure.tight_layout()
            )
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.resize(
                min(1500, int(available.width() * 0.92)),
                min(900, int(available.height() * 0.90)),
            )
        self.video_widget.roisEdited.connect(
            lambda rois: self._invoke(self.save_rois, rois)
        )
        self.video_widget.frameChanged.connect(self._frame_changed)
        self.video_widget.registrationSettingsRequested.connect(
            lambda: self._invoke(self.registration_settings)
        )
        self.video_widget.registrationRunRequested.connect(
            lambda: self._invoke(self.register_current)
        )
        self.bead_table.pointRemoved.connect(
            lambda identifier, frame: self._invoke(
                self.remove_points, [(identifier, frame)]
            )
        )
        self.bead_table.pointsRemoved.connect(
            lambda points: self._invoke(self.remove_points, points)
        )
        self.bead_table.undoRemove.connect(lambda: self._invoke(self.undo_remove))
        self.bead_table.autoRemoveRequested.connect(
            lambda: self._invoke(self.auto_remove)
        )
        self.bead_table.recalcRequested.connect(
            lambda: self._invoke(self.interpolate_tracks)
        )
        self.bead_table.framePicked.connect(self._frame_picked)
        self.xyz_widget.framePicked.connect(self._frame_picked)
        for widget in (self.msd_widget, self.relative_msd_widget):
            widget.alphaSettingsChanged.connect(
                lambda mode, alpha: self._invoke(self.save_alpha, mode, alpha)
            )
        for widget in (self.trajectory_widget, self.xyz_widget, self.msd_widget):
            widget.beadPicked.connect(
                lambda identifier: self._invoke(self.show_dna, identifier)
            )

    @staticmethod
    def _double_spin(minimum, maximum, decimals, value):
        widget = QtWidgets.QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setValue(value)
        return widget

    def _adaptation_panel(self):
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        title = QtWidgets.QHBoxLayout()
        title.addWidget(QtWidgets.QLabel("<b>Train FineLocNet from scratch</b>"))
        title.addWidget(
            self._info(
                "Training workflow",
                "Both methods initialize a new network with random weights; no pretrained weights are loaded.\n\n"
                "GT directly uses the exported GT folder's measured images and labels without extra noise. "
                "GT + adaptive noise adds correlated Gaussian noise matched to selected target ROIs.\n\n"
                "Choose the GT folder exported by GPP Dataset Preparations, preview six examples, then explicitly prepare the full data and train. "
                "Each selected target object ROI is measured; the lowest positive SNR is the common reference. "
                "A new SNR-named output folder is created beside the GT folder; its name uses the effective target after any SNR override/noise scale. "
                "The best-loss model is tested on held-out GT and automatically selected for Inference. "
                "Training stops after the chosen patience without validation-loss improvement greater than 1e-4. "
                "The Log starts with a TensorBoard command for live monitoring. "
                "The GT source, target TIFFs and pretrained GPP model are never rewritten.",
            )
        )
        layout.addLayout(title)
        form = QtWidgets.QFormLayout()
        source_row = QtWidgets.QHBoxLayout()
        self.source_folder_button = self._button("Browse...", self.choose_source_data)
        source_row.addWidget(self.source_folder_button)
        self.recent_gt_folders_combo = QtWidgets.QComboBox()
        self.recent_gt_folders_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.recent_gt_folders_combo.setMinimumContentsLength(8)
        self.recent_gt_folders_combo.setToolTip("Select a recently used GT folder.")
        self.recent_gt_folders_combo.activated.connect(
            lambda index: self._invoke(self.open_recent_gt_folder, index)
        )
        source_row.addWidget(self.recent_gt_folders_combo, 1)
        self.source_data_edit = QtWidgets.QLineEdit()
        self.source_data_edit.setPlaceholderText("Prepared labelled source dataset")
        self.source_data_edit.setReadOnly(True)
        self.source_data_edit.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        source_row.addWidget(self.source_data_edit, 1)
        form.addRow("GT folder:", source_row)
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItem("GT directly (no added noise)", "direct_gt")
        self.preset_combo.addItem("GT + adaptive Gaussian noise", "bead_noise")
        form.addRow("Training method:", self.preset_combo)
        self.training_output_edit = QtWidgets.QLineEdit()
        self.training_output_edit.setReadOnly(True)
        self.training_output_edit.setPlaceholderText(
            "Auto beside GT; SNR named after preview"
        )
        output_row = QtWidgets.QHBoxLayout()
        output_row.addWidget(self.training_output_edit)
        form.addRow("Output folder:", output_row)
        self.noise_settings_button = self._button(
            "Noise matching parameters...", self.noise_settings
        )
        form.addRow(self.noise_settings_button)
        layout.addLayout(form)
        layout.addWidget(self.training_targets_group)
        parameters = QtWidgets.QFormLayout()
        self.training_gpu_spin = QtWidgets.QSpinBox()
        self.training_gpu_spin.setRange(0, 31)
        self.gpu_spin.valueChanged.connect(self.training_gpu_spin.setValue)
        self.training_gpu_spin.valueChanged.connect(self.gpu_spin.setValue)
        parameters.addRow("NVIDIA GPU index:", self.training_gpu_spin)
        self.epochs_spin = QtWidgets.QSpinBox()
        self.epochs_spin.setRange(1, 10000)
        self.epochs_spin.setValue(200)
        self.batch_spin = QtWidgets.QSpinBox()
        self.batch_spin.setRange(1, 512)
        self.batch_spin.setValue(48)
        self.lr_spin = self._double_spin(0.00000001, 1, 8, 0.0002)
        parameters.addRow("Maximum epochs:", self.epochs_spin)
        self.early_stop_spin = QtWidgets.QSpinBox()
        self.early_stop_spin.setRange(1, 10000)
        self.early_stop_spin.setValue(20)
        self.early_stop_spin.setToolTip(
            "Stop after this many epochs without validation-loss improvement greater than 1e-4. "
            "The best-loss checkpoint is retained and evaluated on data_test."
        )
        parameters.addRow("Early-stop patience:", self.early_stop_spin)
        parameters.addRow("Batch size:", self.batch_spin)
        parameters.addRow("Learning rate:", self.lr_spin)
        layout.addLayout(parameters)
        buttons = QtWidgets.QVBoxLayout()
        self.prepare_button = self._button(
            "1. Preview six GT examples",
            self.prepare_adaptation,
            "Measure selected target object ROIs and preview at most six GT examples. This does not copy or noise-match the full GT dataset.",
        )
        self.train_button = self._button(
            "2. Train a new network", self.train_adaptation
        )
        buttons.addWidget(self.prepare_button)
        buttons.addWidget(self.train_button)
        layout.addLayout(buttons)
        self.adaptive_status = QtWidgets.QLabel(
            "Choose a GT folder, then preview a few examples."
        )
        self.adaptive_status.setWordWrap(True)
        layout.addWidget(self.adaptive_status)
        self.preset_combo.currentIndexChanged.connect(self._training_mode_changed)
        self.source_data_edit.textChanged.connect(self._invalidate_training_preview)
        layout.addStretch(1)
        return panel

    def _adaptive_noise_controls(self):
        self.adaptive_noise_group = QtWidgets.QGroupBox("Adaptive noise level")
        layout = QtWidgets.QVBoxLayout(self.adaptive_noise_group)
        header = QtWidgets.QHBoxLayout()
        self.noise_snr_label = QtWidgets.QLabel()
        self.noise_snr_label.setWordWrap(True)
        header.addWidget(self.noise_snr_label, 1)
        self.match_detected_button = self._button(
            "Match detected SNR", lambda: self._noise_slider_changed(0)
        )
        header.addWidget(self.match_detected_button)
        self.noise_preview_button = self._button(
            "Update preview",
            self.prepare_adaptation,
            "Regenerate six examples with the selected noise level; no full-dataset preparation or training.",
        )
        header.addWidget(self.noise_preview_button)
        header.addWidget(
            self._info(
                "Adjust noise and preview",
                "First create a preview to measure the lowest target-object SNR.\n"
                "The centre matches that detected SNR. Move left for less noise/higher SNR, "
                "or right for more noise/lower SNR. The left endpoint adds no Gaussian noise; "
                "each GT example retains its original SNR. Background-level matching is unchanged.\n"
                "The default right endpoint targets half the detected SNR. "
                "Custom stronger settings from Noise matching parameters remain available.\n\n"
                "Moving the slider does not process images. Click Update preview, review the six examples, "
                "then train using those saved settings. Training is disabled until the updated preview is ready.\n"
                "Adding noise cannot denoise an already noisier GT image. The plots show achieved SNR, "
                "which can differ from the requested target.",
            )
        )
        layout.addLayout(header)
        self.noise_snr_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.noise_snr_slider.setRange(-1000, 1000)
        self.noise_snr_slider.setValue(0)
        self.noise_snr_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.noise_snr_slider.setTickInterval(1000)
        self.noise_snr_slider.setPageStep(100)
        self.noise_snr_slider.setAccessibleName("Adaptive target SNR adjustment")
        self.noise_snr_slider.valueChanged.connect(
            lambda value: self._invoke(self._noise_slider_changed, value)
        )
        layout.addWidget(self.noise_snr_slider)
        captions = QtWidgets.QHBoxLayout()
        self.noise_more_label = QtWidgets.QLabel("More noise / lower SNR")
        self.noise_detected_label = QtWidgets.QLabel("Detected SNR")
        captions.addWidget(QtWidgets.QLabel("No added noise"), 1)
        captions.addWidget(self.noise_detected_label, 1, QtCore.Qt.AlignCenter)
        captions.addWidget(self.noise_more_label, 1, QtCore.Qt.AlignRight)
        layout.addLayout(captions)
        return self.adaptive_noise_group

    def _sync_noise_slider(self):
        self.adaptive_noise_group.setVisible(
            self.preset_combo.currentData() == "bead_noise"
        )
        detected = self._detected_noise_snr
        position = 0
        if detected is None:
            self.noise_snr_label.setText("Create a preview to detect the target SNR.")
            self.noise_more_label.setText("More noise / lower SNR")
            self.noise_detected_label.setText("Detected SNR")
        else:
            base_snr = self._noise_options.target_snr or detected
            scale = self._noise_options.noise_scale * detected / base_snr
            self._noise_slider_max_scale = max(self._noise_slider_max_scale, scale)
            position = round(
                1000 * (scale - 1)
                if scale <= 1
                else 1000 * (scale - 1) / (self._noise_slider_max_scale - 1)
            )
            target = (
                f"Target SNR: {base_snr / self._noise_options.noise_scale:.3f}"
                if self._noise_options.noise_scale > 0
                else "No added Gaussian noise"
            )
            self.noise_snr_label.setText(f"Detected SNR: {detected:.3f} | {target}")
            self.noise_more_label.setText(
                f"More noise / SNR {detected / self._noise_slider_max_scale:.3f}"
            )
            self.noise_detected_label.setText(f"Detected SNR {detected:.3f}")
        self.noise_snr_slider.blockSignals(True)
        self.noise_snr_slider.setValue(position)
        self.noise_snr_slider.blockSignals(False)
        self.noise_snr_slider.setToolTip(self.noise_snr_label.text())

    def _noise_slider_changed(self, position):
        if self._job is not None:
            raise RuntimeError("Wait for the current operation before changing noise.")
        if self._detected_noise_snr is None:
            raise ValueError(
                "Create an adaptive preview to detect the target SNR first."
            )
        scale = (
            1 + position / 1000
            if position <= 0
            else 1 + position / 1000 * (self._noise_slider_max_scale - 1)
        )
        options = replace(self._noise_options, target_snr=0.0, noise_scale=scale)
        options.validate()
        self._noise_options = options
        self._invalidate_training_preview(keep_noise_reference=True)
        self.adaptive_status.setText(
            "Noise level changed. Click Update preview, then review before training."
        )

    def _training_mode_changed(self):
        adaptive = self.preset_combo.currentData() == "bead_noise"
        self.training_targets_group.setVisible(adaptive)
        self.noise_settings_button.setEnabled(adaptive)
        self.train_button.setText(
            "2. Prepare full data + train" if adaptive else "2. Train a new network"
        )
        self._invalidate_training_preview()

    def _invalidate_training_preview(self, *, keep_noise_reference=False):
        self._prepared_run = None
        self._trained_checkpoint = None
        self._preview_pixmaps = []
        self.training_example_combo.blockSignals(True)
        self.training_example_combo.clear()
        self.training_example_combo.blockSignals(False)
        if not keep_noise_reference:
            self._detected_noise_snr = None
            self._noise_slider_max_scale = 2.0
            self.training_snr_table.setRowCount(0)
            self.training_tabs.setTabEnabled(2, False)
        self.adaptive_preview.clear()
        self.adaptive_preview.setText(
            "Preview a few GT examples before preparing the full training dataset."
        )
        self.adaptive_status.setText("Training inputs changed. Prepare a new preview.")
        self.training_output_edit.clear()
        source = self.source_data_edit.text().strip()
        self.source_data_edit.setToolTip(source)
        self.training_output_edit.setToolTip(
            f"A new run will be created beside {source} using the effective target SNR."
            if source
            else "Choose a GT folder; output is created automatically beside it."
        )
        self._sync_noise_slider()
        self._update_enabled()

    def noise_settings(self):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Correlated-Gaussian noise matching")
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(
            self._info(
                "SNR and noise matching",
                "SNR = (signal percentile - outer-background median) / robust background-noise sigma. "
                "Background noise is measured after subtracting a smoothed image.\n\n"
                "Signal radius 0 uses the full ROI (legacy default); a positive radius restricts signal to its centre. "
                "Background starts outside the inner radius; outer radius 0 includes all remaining pixels.\n"
                "Target SNR 0 measures a reference from target videos automatically. Noise scale changes its effective SNR "
                "(target SNR / scale); correlation sigma controls Gaussian smoothing. No denoising is performed.\n"
                "Inspect source, target, SNR masks and achieved SNR in the preview before training.",
            )
        )
        form = QtWidgets.QFormLayout()
        fields = {}
        for key, label, low, high, decimals in (
            ("percentile", "Target-frame noise percentile", 0, 100, 1),
            ("max_frames_per_video", "Sampled frames per ROI", 1, 10000, 0),
            ("signal_radius_px", "Signal radius (px; 0 = full ROI)", 0, 124, 1),
            ("background_inner_radius_px", "Background inner radius (px)", 0, 124, 1),
            (
                "background_outer_radius_px",
                "Background outer radius (px; 0 = all)",
                0,
                124,
                1,
            ),
            ("signal_percentile", "Signal intensity percentile", 0.1, 100, 1),
            ("background_smooth_sigma", "Background smoothing sigma (px)", 0.1, 100, 2),
            ("highpass_sigma", "Frame-selection high-pass sigma (px)", 0.1, 100, 2),
            ("smooth_sigma", "Gaussian correlation sigma (px)", 0, 100, 2),
            ("noise_scale", "Noise scale", 0, 100, 2),
            ("target_snr", "Target SNR (0 = automatic)", 0, 100000, 2),
            ("seed", "Random seed", 0, 2147483647, 0),
        ):
            fields[key] = self._double_spin(
                low, high, decimals, getattr(self._noise_options, key)
            )
            form.addRow(label + ":", fields[key])
        layout.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel
            | QtWidgets.QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        buttons.button(QtWidgets.QDialogButtonBox.RestoreDefaults).clicked.connect(
            lambda: [
                widget.setValue(getattr(NoiseOptions(), key))
                for key, widget in fields.items()
            ]
        )
        layout.addWidget(buttons)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            values = {
                key: int(widget.value())
                if key in ("seed", "max_frames_per_video")
                else widget.value()
                for key, widget in fields.items()
            }
            options = replace(self._noise_options, **values)
            options.validate()
            self._noise_options = options
            self._invalidate_training_preview()

    def choose_data_folder(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Choose the folder containing TIFF videos",
            str(self.project.data_folder)
            if self.project is not None and self.project.data_folder
            else "",
        )
        if directory:
            self.open_data_folder(Path(directory))

    def open_data_folder(self, path):
        self._open_workspace(Project.from_data_folder(path))
        self._remember_data_folder(self.project.data_folder)

    def _load_folder_history(self):
        self.settings.sync()
        if self.settings.status() != QtCore.QSettings.NoError:
            raise OSError(f"Cannot read folder history: {self.settings.fileName()}")
        folders = self.settings.value("recentDataFolders", [])
        last = self.settings.value("lastDataFolder", "")
        if not isinstance(folders, list) or not isinstance(last, str):
            raise ValueError("Saved folder history has an invalid format.")
        for folder in folders + ([last] if last else []):
            if (
                not isinstance(folder, str)
                or not folder.strip()
                or not Path(folder).is_absolute()
            ):
                raise ValueError("Saved data-folder locations must be absolute paths.")
        self._recent_folders = list(dict.fromkeys(folders))
        self._populate_recent_folders()
        return last

    def _populate_recent_folders(self):
        self.recent_folders_combo.blockSignals(True)
        self.recent_folders_combo.clear()
        self.recent_folders_combo.addItem("Select a recent data folder...", None)
        for folder in self._recent_folders:
            self.recent_folders_combo.addItem(folder, folder)
            index = self.recent_folders_combo.count() - 1
            self.recent_folders_combo.setItemData(index, folder, QtCore.Qt.ToolTipRole)
        if self.project is not None and self.project.data_folder is not None:
            self.recent_folders_combo.setCurrentIndex(
                self.recent_folders_combo.findData(str(self.project.data_folder))
            )
        self.recent_folders_combo.blockSignals(False)

    def _remember_data_folder(self, folder):
        folder = str(Path(folder).resolve())
        self._recent_folders = [folder] + [
            item for item in self._recent_folders if item != folder
        ]
        self.settings.setValue("lastDataFolder", folder)
        self.settings.setValue("recentDataFolders", self._recent_folders)
        self.settings.sync()
        if self.settings.status() != QtCore.QSettings.NoError:
            raise OSError(f"Cannot save folder history: {self.settings.fileName()}")
        self._populate_recent_folders()

    def open_recent_folder(self, index):
        folder = self.recent_folders_combo.itemData(index)
        if folder is None:
            return
        try:
            self.open_data_folder(folder)
        except OPERATION_ERRORS:
            self._populate_recent_folders()
            raise

    def _open_workspace(self, project):
        project.save()
        self.project = project
        self._clear_review()
        if self.preset_combo.currentData() == "bead_noise":
            self._invalidate_training_preview()
        self._processing_options = {
            key: project.processing_options.get(key, value)
            for key, value in DEFAULT_PROCESSING_OPTIONS.items()
        }
        pipeline.set_registration_options(
            {
                **pipeline.get_default_registration_options(),
                **project.registration_options,
            }
        )
        folder = project.data_folder or project.root
        self.folder_label.setText(str(folder))
        self.folder_label.setToolTip(f"Settings and results: {project.root}")
        self._update_model_label()
        self._discover_models(project.root / "adaptation")
        self.refresh_inputs()
        if self.video_table.rowCount():
            self.video_table.selectRow(0)
        self._update_enabled()
        self.log(
            f"Settings/results: {project.root}\n"
            "Saved results are ready for review. Confirm setup before processing new videos."
        )
        self._log_legacy_imports()

    def _log_legacy_imports(self):
        if self.project.imported_videos:
            self.log(
                f"Imported {len(self.project.imported_videos)} app_v2 results "
                "with their saved calibration, object IDs and inclusions. "
                "The original _locnet_results_v2 folder was not changed."
            )

    def _clear_review(self):
        self._video_generation += 1
        self._pending_video = None
        self._video_timer.stop()
        if self._video_worker is not None:
            self._video_worker.requestInterruption()
        self._video_loading = False
        self._video_reader = VideoReader()
        self.statusBar().clearMessage()
        self.cur_vr = None
        self.tracks = pd.DataFrame(columns=["frame", "id", "x", "y", "z"])
        self.selected_beads = set()
        self._removed_points = []
        self.video_widget.timer.stop()
        self._gamma_video_key = None
        with self.video_widget.batch_update():
            self.video_widget.set_data(None, None, self.tracks, [])
            self._reset_preview_gamma()
        self.bead_list.clear()
        self.ensemble_bead_list.clear()
        self.dna_status.setText("0 / 0 included")
        self.bead_table.set_data(self.tracks, set(), 0)
        self.bead_table.set_undo_enabled(False, 0)
        for widget in (self.trajectory_widget, self.xyz_widget):
            widget.set_data(self.tracks, set(), 0)
        for widget in (self.msd_widget, self.relative_msd_widget):
            widget.show_msd({}, pd.DataFrame(), selected=set(), tracks=self.tracks)
        self.ensemble.set_videos([])
        self.workspace_tabs.setCurrentIndex(0)
        self.tabs.setCurrentIndex(0)

    def refresh_data_folder(self):
        if self.project is None or self.project.data_folder is None:
            raise ValueError("Choose a TIFF data folder first.")
        self.project = Project.from_data_folder(self.project.data_folder)
        if (
            self.cur_vr is not None
            and str(self.cur_vr.video_path) not in self.project.videos
        ):
            self._clear_review()
        self.refresh_inputs()
        if self.video_table.rowCount() and self.video_table.currentRow() < 0:
            self.video_table.selectRow(0)
        elif self.video_table.currentRow() >= 0:
            self.load_row(self.video_table.currentRow())
        self._update_enabled()
        self._log_legacy_imports()
        if self.workspace_tabs.currentWidget() is self.ensemble:
            self.refresh_ensemble()

    def refresh_inputs(self):
        selected = set(self.selected_videos())
        current = str(self.cur_vr.video_path) if self.cur_vr is not None else None
        self.video_table.blockSignals(True)
        self.video_table.setRowCount(0)
        if self.project is not None:
            for row, settings in enumerate(self.project.videos.values()):
                self.video_table.insertRow(row)
                item = QtWidgets.QTableWidgetItem(Path(settings.path).name)
                item.setData(QtCore.Qt.UserRole, settings.path)
                item.setToolTip(settings.path)
                self.video_table.setItem(row, 0, item)
                mode = (
                    "Object + cell"
                    if settings.cell_channel is not None
                    else "Object only"
                )
                self.video_table.setItem(row, 1, QtWidgets.QTableWidgetItem(mode))
                result = self.project.result(settings.path)
                metadata = result.load_meta()
                state = (
                    "Confirm setup"
                    if not settings.roles_confirmed
                    else "Rebuild tracks"
                    if metadata.get("calibration_pending")
                    else "Tracked"
                    if result.has_tracks()
                    else "ROIs ready"
                    if metadata.get("rois")
                    else "Ready"
                )
                self.video_table.setItem(row, 2, QtWidgets.QTableWidgetItem(state))
                if settings.path in selected:
                    for column in range(3):
                        self.video_table.item(row, column).setSelected(True)
                if settings.path == current:
                    self.video_table.setCurrentCell(
                        row, 0, QtCore.QItemSelectionModel.NoUpdate
                    )
        self.video_table.blockSignals(False)

    def selected_videos(self):
        return [
            self.video_table.item(index.row(), 0).data(QtCore.Qt.UserRole)
            for index in sorted(
                self.video_table.selectionModel().selectedRows(),
                key=lambda item: item.row(),
            )
        ]

    def _workspace_tab_changed(self, _index):
        is_report = self.workspace_tabs.currentWidget() is self.ensemble
        self.left_mode_stack.setCurrentIndex(1 if is_report else 0)
        if is_report:
            self._invoke(self.refresh_ensemble)

    def _selection_changed(self):
        if (
            self._prepared_run is not None or self._detected_noise_snr is not None
        ) and self.preset_combo.currentData() == "bead_noise":
            self._invalidate_training_preview()
        self._update_enabled()
        selected = self.selected_videos()
        contributing = (
            sum(
                self.project.result(path).has_tracks()
                and not self.project.result(path).load_meta().get("calibration_pending")
                for path in selected
            )
            if self.project is not None
            else 0
        )
        self.report_selection_label.setText(
            f"{contributing} contributing / {len(selected)} selected"
        )
        if self.workspace_tabs.currentWidget() is self.ensemble:
            self._invoke(self.refresh_ensemble)

    def select_all_tracked(self):
        selection = QtCore.QItemSelection()
        for row in range(self.video_table.rowCount()):
            path = self.video_table.item(row, 0).data(QtCore.Qt.UserRole)
            result = self.project.result(path)
            if result.has_tracks() and not result.load_meta().get(
                "calibration_pending"
            ):
                selection.select(
                    self.video_table.model().index(row, 0),
                    self.video_table.model().index(
                        row, self.video_table.columnCount() - 1
                    ),
                )
        self.video_table.selectionModel().select(
            selection,
            QtCore.QItemSelectionModel.ClearAndSelect | QtCore.QItemSelectionModel.Rows,
        )

    def _result_for(self, path):
        if self.project is None:
            raise ValueError("Choose a TIFF data folder first.")
        return self.project.result(path)

    def load_row(self, row):
        if self._loading or self._closing or row < 0 or self.project is None:
            return
        item = self.video_table.item(row, 0)
        if item is None:
            return
        path = item.data(QtCore.Qt.UserRole)
        try:
            self._load_video_settings(path)
        except OPERATION_ERRORS:
            self._clear_review()
            self._update_enabled()
            raise
        self._removed_points = []
        self._reload_current()

    def _load_video_settings(self, path):
        settings = self.project.videos[path]
        modality = detect_tiff_modality(path)
        self.dna_combo.blockSignals(True)
        self.dna_combo.clear()
        self.cell_combo.clear()
        for index, name in enumerate(modality.channel_names):
            label = f"{index + 1}: {name}"
            self.dna_combo.addItem(label, index)
        self.dna_combo.setCurrentIndex(self.dna_combo.findData(settings.dna_channel))
        self.dna_combo.blockSignals(False)
        self._refresh_cell_channels()
        cell_index = self.cell_combo.findData(settings.cell_channel)
        if cell_index < 0:
            raise ValueError(
                "The saved cell reference is unavailable or conflicts with the object channel. "
                "Only single-channel videos may use the same channel for both roles."
            )
        self.cell_combo.setCurrentIndex(cell_index)
        self.pixel_spin.setValue(
            settings.pixel_size_nm
            if settings.pixel_size_nm is not None
            else DEFAULT_PIXEL_SIZE_NM
        )
        self.interval_spin.setValue(settings.frame_interval_s or 0)
        self.cur_vr = self.project.result(path)

    def _refresh_cell_channels(self):
        selected = self.cell_combo.currentData()
        self.cell_combo.clear()
        self.cell_combo.addItem("None - absolute analysis only", None)
        for index in range(self.dna_combo.count()):
            channel = self.dna_combo.itemData(index)
            if channel != self.dna_combo.currentData() or self.dna_combo.count() == 1:
                label = self.dna_combo.itemText(index)
                if self.dna_combo.count() == 1:
                    label += " (shared, DNA masked)"
                self.cell_combo.addItem(label, channel)
        cell_index = self.cell_combo.findData(selected)
        self.cell_combo.setCurrentIndex(max(0, cell_index))
        self.cell_combo.setEnabled(self.dna_combo.count() > 0)
        if selected is not None and cell_index < 0:
            self.log(
                "Cell reference cleared because it is now the object channel. "
                "Choose a different cell channel or leave None, then Confirm and save."
            )

    def save_setup(self):
        if self._video_loading:
            raise ValueError("Wait for the selected video to finish loading.")
        if not self.selected_videos():
            raise ValueError("Select the videos whose setup should be confirmed.")
        updates = []
        for path in self.selected_videos():
            old = self.project.videos[path]
            updated = replace(
                old,
                dna_channel=self.dna_combo.currentData(),
                cell_channel=self.cell_combo.currentData(),
                pixel_size_nm=self.pixel_spin.value(),
                frame_interval_s=self.interval_spin.value(),
                roles_confirmed=True,
            )
            updated.validate()
            updates.append((old, updated))
        for old, updated in updates:
            result = self.project.result(old.path)
            if result.has_tracks() and (
                old.pixel_size_nm != updated.pixel_size_nm
                or old.frame_interval_s != updated.frame_interval_s
            ):
                metadata = result.load_meta()
                metadata["calibration_pending"] = True
                result.save_meta(metadata)
            self.project.videos[old.path] = updated
        self.project.save()
        self.refresh_inputs()
        self.load_row(self.video_table.currentRow())
        self.log("Selected-video setup confirmed.")

    def _selected_ready(self, videos=None):
        videos = self.selected_videos() if videos is None else videos
        if not videos:
            raise ValueError("Select at least one video.")
        return [
            (self.project.result(path), self.project.videos[path].acquisition())
            for path in videos
        ]

    def _update_model_label(self):
        current = (
            self.project.model_path
            if self.project is not None
            else self._session_model_path
        )
        paths = list(self._recent_models)
        if current and current not in paths:
            paths.insert(0, current)
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("Pretrained GPP model", str(BUNDLED_CHECKPOINT))
        for path in paths:
            if Path(path).resolve() == BUNDLED_CHECKPOINT.resolve():
                continue
            location = Path(path)
            label = (
                f"{location.parent.parent.name} | {location.name}"
                if location.parent.name == "model"
                else f"{location.parent.name} | {location.name}"
                if location.name.startswith("ckpt_")
                else location.name
            )
            if not location.is_file():
                label += " [missing]"
            self.model_combo.addItem(label, path)
        for index in range(self.model_combo.count()):
            self.model_combo.setItemData(
                index, self.model_combo.itemData(index), QtCore.Qt.ToolTipRole
            )
        self.model_combo.setCurrentIndex(
            self.model_combo.findData(current or str(BUNDLED_CHECKPOINT))
        )
        self.model_combo.blockSignals(False)

    def _load_model_history(self):
        self.settings.sync()
        if self.settings.status() != QtCore.QSettings.NoError:
            raise OSError(f"Cannot read model history: {self.settings.fileName()}")
        values = self.settings.value("recentModels", [])
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not Path(value).is_absolute()
            for value in values
        ):
            raise ValueError("Saved model history must contain absolute model paths.")
        self._recent_models = list(dict.fromkeys(values))
        self._update_model_label()

    def _remember_model(self, path):
        path = str(Path(path).expanduser().resolve())
        CheckpointConfig.from_checkpoint(path)
        self._recent_models = [path] + [
            value for value in self._recent_models if value != path
        ]
        self.settings.setValue("recentModels", self._recent_models)
        self.settings.sync()
        if self.settings.status() != QtCore.QSettings.NoError:
            raise OSError(f"Cannot save model history: {self.settings.fileName()}")
        self._update_model_label()

    def _discover_models(self, directory):
        if not directory.is_dir():
            return
        candidates = [
            *directory.glob("*/model/checkpoint.pt"),
            *directory.glob("*/*_FineLocNet_*/ckpt_best_loss"),
        ]
        for path in sorted(candidates):
            try:
                metadata = json.loads(path.with_suffix(".json").read_text())
                if (
                    metadata.get("training_complete") is True
                    and metadata.get("optimizer_steps", 0) > 0
                ):
                    self._remember_model(path)
            except OPERATION_ERRORS:
                self.log(f"Could not add saved model {path}:\n{traceback.format_exc()}")

    def select_model_entry(self, index):
        path = self.model_combo.itemData(index)
        try:
            if path == str(BUNDLED_CHECKPOINT):
                self.use_bundled_model()
            elif path is not None:
                self.set_model(path)
        except OPERATION_ERRORS:
            self._update_model_label()
            raise

    def _model_config(self):
        path = (
            self.project.model_path
            if self.project is not None
            else self._session_model_path
        )
        config = CheckpointConfig.from_checkpoint(path or BUNDLED_CHECKPOINT)
        for key, value in (
            self.project.postprocessing_options if self.project is not None else {}
        ).items():
            setattr(config, key, value)
        config.validate()
        return config

    def use_bundled_model(self):
        self._session_model_path = None
        if self.project is not None:
            self.project.model_path = None
            self.project.postprocessing_options = {}
            self.project.save()
        self._update_model_label()

    def choose_model(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Choose FineLocNet model",
            "",
            "FineLocNet checkpoints (*.pt *.pth *.ckpt ckpt_*);;All files (*)",
        )
        if path:
            self.set_model(path)

    def set_model(self, path):
        CheckpointConfig.from_checkpoint(path)
        path = str(Path(path).expanduser().resolve())
        self._remember_model(path)
        self._session_model_path = path
        if self.project is not None:
            self.project.model_path = path
            self.project.postprocessing_options = {}
            self.project.save()
        self._update_model_label()
        self.log("Selected model: " + path)
        location = Path(path)
        if (
            location.name.startswith("ckpt_")
            and not location.with_suffix(".json").is_file()
        ):
            self.log(
                "Model architecture read from setup_params.json. Inference uses "
                "the original viewer's postprocessing defaults; adjust them in "
                "3. FineLocNet postprocessing if needed. Source checkpoint is unchanged."
            )

    def processing_settings(self, section="postprocessing"):
        if section not in ("postprocessing", "tracking"):
            raise ValueError(
                "Choose FineLocNet postprocessing or DBSCAN tracking settings."
            )
        config = self._model_config() if section == "postprocessing" else None
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle(
            "FineLocNet postprocessing"
            if section == "postprocessing"
            else "DBSCAN tracking"
        )
        layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(
            self._info(
                "Processing parameters",
                "FineLocNet postprocessing converts intensity voxels and XYZ offsets into detections. "
                "DBSCAN then groups spatially separated, slowly moving object detections into tracks. "
                "It is not a crossing-particle linker. Interpolation and endpoint extension are optional and off by default. "
                "Re-tracking replaces manual edits and resets object IDs / inclusions.",
            )
        )
        form = QtWidgets.QFormLayout()
        fields = {}
        for key, label, minimum, maximum, decimals in (
            ("eps_px", "DBSCAN XY radius (px)", 0.01, 1000, 2),
            ("min_samples", "Minimum detections per cluster", 1, 100000, 0),
            ("min_age", "Minimum track observations", 1, 100000, 0),
            ("z_weight", "Relative Z weight (0 ignores Z)", 0, 100, 3),
        ):
            widget = self._double_spin(
                minimum, maximum, decimals, self._processing_options[key]
            )
            if section == "tracking":
                fields[key] = widget
                form.addRow(label + ":", widget)
        post_fields = {}
        for key, label, minimum, maximum, decimals in (
            ("postpro_thresh", "Voxel intensity threshold", 0, 100000, 3),
            ("postpro_radius", "Cluster radius XY (px)", 0, 100, 0),
            ("postpro_z_radius", "Cluster radius Z (bins)", 0, 60, 0),
            ("postpro_edge_width", "Excluded ROI border (px)", 0, 80, 0),
            ("postpro_rel_thresh", "Relative cluster threshold", 0, 1, 3),
        ):
            if section == "postprocessing":
                widget = self._double_spin(
                    minimum, maximum, decimals, getattr(config, key)
                )
                post_fields[key] = widget
                form.addRow(label + ":", widget)
        layout.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            tracking_values = {
                key: int(widget.value())
                if key in ("min_samples", "min_age")
                else widget.value()
                for key, widget in fields.items()
            }
            if section == "tracking":
                self._processing_options.update(tracking_values)
                self.project.processing_options = dict(self._processing_options)
            values = {
                key: int(widget.value())
                if key in ("postpro_radius", "postpro_z_radius", "postpro_edge_width")
                else widget.value()
                for key, widget in post_fields.items()
            }
            if section == "postprocessing":
                replace(config, **values).validate()
                self.project.postprocessing_options = values
            self.project.save()

    def _preview_gamma_changed(self, value: int):
        gamma = value / GAMMA_SCALE
        self.gamma_value.setText(f"{gamma:.1f}")
        self.video_widget.set_display_gamma(gamma)

    def _reset_preview_gamma(self):
        self.gamma_slider.setValue(round(DEFAULT_DISPLAY_GAMMA * GAMMA_SCALE))

    def _show_roi_cutoff(self, value: int):
        self.roi_cutoff_value.setText(f"{value / ROI_CUTOFF_SCALE:.2f}")

    def _restore_roi_cutoff(self, cutoff: float):
        with QtCore.QSignalBlocker(self.roi_cutoff_slider):
            self.roi_cutoff_slider.setValue(round(cutoff * ROI_CUTOFF_SCALE))
        self._show_roi_cutoff(self.roi_cutoff_slider.value())

    def _roi_cutoff_changed(self, value: int):
        self._show_roi_cutoff(value)
        if self.roi_cutoff_slider.isEnabled() and self.cur_vr is not None:
            self._invoke(self._detect_current_rois, self.cur_vr)

    def _detect_current_rois(self, result):
        cutoff = self.roi_cutoff_slider.value() / ROI_CUTOFF_SCALE
        if cutoff < LOW_ROI_CUTOFF and not self._confirm(
            "Use a low ROI cutoff?",
            f"A cutoff below {LOW_ROI_CUTOFF:g} may find many candidates and take "
            "longer. Continue and replace this video's ROI boxes?",
        ):
            metadata = result.load_meta()
            self._restore_roi_cutoff(float(metadata.get("roi_cutoff_rel", CUTOFF_REL)))
            return
        self._detect_roi_targets([result])

    def detect_selected(self):
        targets = [result for result, _acquisition in self._selected_ready()]
        if any(result.load_rois() for result in targets):
            if not self._confirm(
                "Replace ROI boxes?",
                "Detection replaces the saved ROI boxes for every selected video. Existing inference results remain unchanged until you run inference again.",
            ):
                return
        self._detect_roi_targets(targets)

    def _detect_roi_targets(self, targets):
        cutoff = self.roi_cutoff_slider.value() / ROI_CUTOFF_SCALE
        current_root = self.cur_vr.root if self.cur_vr is not None else None
        current_stack = self.video_widget.dna_stack
        generation = self._video_generation
        if self.preset_combo.currentData() == "bead_noise":
            self._invalidate_training_preview()

        def operation(progress):
            current_rois = None
            for result in targets:
                progress(f"{result.stem}: detecting object ROIs.")
                is_current = result.root == current_root
                rois = pipeline.detect_rois(
                    result, cutoff=cutoff, stack=current_stack if is_current else None
                )
                if is_current:
                    current_rois = (rois, result.load_meta().get("beads", ()))
                if rois:
                    progress(f"{result.stem}: {len(rois)} ROI boxes ready for review.")
                else:
                    progress(
                        f"{result.stem}: no peaks passed the local cutoff. "
                        "Lower the cutoff and try again, or add boxes in the right preview."
                    )
            return current_rois

        def display(current_rois):
            self.refresh_inputs()
            if current_rois is not None and generation == self._video_generation:
                rois, beads = current_rois
                self.video_widget.set_detected_rois(
                    rois, beads if self.tracks.empty else ()
                )
            self.log("Operation completed.")

        self._start_job("Detecting object ROIs", operation, display)

    def process_selected(self):
        targets = self._selected_ready()
        config = self._model_config()
        tracking = dict(self._processing_options)
        gpu = str(self.gpu_spin.value())
        register = True
        if any(result.has_tracks() for result, _acquisition in targets):
            if not self._confirm(
                "Replace selected results?",
                "Localization replaces existing tracks in _finelocnet_results, "
                "manual edits, and object inclusions for the selected videos.",
            ):
                return

        def operation(progress):
            for result, acquisition in targets:
                pipeline.process_video(
                    result,
                    config,
                    acquisition,
                    tracking,
                    gpu,
                    register_cell=register,
                    progress=progress,
                )
            return None

        self._start_job(
            "Localizing selected videos", operation, self._refresh_after_job
        )

    def retrack_selected(self, videos=None):
        targets = self._selected_ready(videos)
        if not self._confirm(
            "Rebuild object tracks?",
            "Rebuilding uses saved detections and the confirmed calibration. "
            "It discards manual edits and resets object IDs / inclusions.",
        ):
            return
        tracking = dict(self._processing_options)
        register = True

        def operation(progress):
            for result, acquisition in targets:
                progress(f"{result.stem}: rebuilding DBSCAN tracks.")
                pipeline.retrack_video(
                    result, acquisition, tracking, register, progress
                )
            return None

        self._start_job("Rebuilding tracks", operation, self._refresh_after_job)

    def registration_settings(self):
        shared_reference = (
            self.cur_vr is not None
            and self.cur_vr.modality.has_cell_reference
            and not self.cur_vr.modality.is_dual_channel
        )
        dialog = RegistrationSettingsDialog(self, shared_reference=shared_reference)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            self.project.registration_options = pipeline.get_registration_options()
            self.project.save()
            self.log(
                "Registration settings saved; use Re-register to update existing results."
            )

    def register_current(self):
        result = self._require_current()
        if not result.modality.has_cell_reference:
            raise ValueError(
                "Choose a Cell reference and Confirm and save before registration. "
                "For single-channel videos, choose the same channel for masked-image registration."
            )
        acquisition = self.project.videos[str(result.video_path)].acquisition()

        def operation(progress):
            return pipeline.reregister_video(result, acquisition, progress)

        self._start_job(
            "Registering attached-cell motion", operation, self._refresh_after_job
        )

    def save_rois(self, rois):
        if (
            self._loading
            or self._video_loading
            or self.cur_vr is None
            or self._job is not None
        ):
            return
        metadata = self.cur_vr.load_meta()
        metadata.update(
            rois=[roi.to_dict() for roi in rois],
            manual_rois=[roi.to_dict() for roi in rois],
            manual_rois_used=True,
            n_rois=len(rois),
        )
        self.cur_vr.save_meta(metadata)
        if (
            self.preset_combo.currentData() == "bead_noise"
            and str(self.cur_vr.video_path) in self.selected_videos()
        ):
            self._invalidate_training_preview()
        self.refresh_inputs()
        self.log(f"{self.cur_vr.stem}: saved {len(rois)} reviewed ROIs.")

    def _reload_current(self):
        if self.cur_vr is None or self._closing:
            return
        self._video_generation += 1
        self._pending_video = (self._video_generation, self.cur_vr)
        self._video_loading = True
        message = f"Loading {self.cur_vr.video_path.name}..."
        self.video_widget.begin_loading(message)
        self.statusBar().showMessage(message)
        if self._video_worker is not None:
            self._video_worker.requestInterruption()
        self._video_timer.start()
        self._update_enabled()

    def _start_video_load(self):
        if (
            self._video_worker is not None
            or self._pending_video is None
            or self._closing
        ):
            return
        generation, result = self._pending_video
        self._pending_video = None
        reader = self._video_reader
        worker = JobThread(
            lambda progress: reader.read(
                result, progress, QtCore.QThread.currentThread().isInterruptionRequested
            ),
            self,
        )
        self._video_worker = worker
        worker.progress.connect(
            lambda message: self.statusBar().showMessage(message)
            if generation == self._video_generation and not self._closing
            else None
        )
        worker.completed.connect(lambda data: self._video_loaded(generation, data))
        worker.failed.connect(lambda message: self._video_failed(generation, message))
        worker.finished.connect(self._video_finished)
        worker.start()

    def _video_loaded(self, generation, data):
        if generation != self._video_generation or self._closing:
            return
        try:
            self._apply_video(data)
        except OPERATION_ERRORS:
            self._video_failed(generation, traceback.format_exc())
            return
        self._video_loading = False
        self.statusBar().showMessage(f"Ready: {self.cur_vr.video_path.name}")
        self._update_enabled()

    def _video_failed(self, generation, message):
        if generation != self._video_generation or self._closing:
            return
        self._clear_review()
        self.statusBar().showMessage("Video loading failed. See Log for details.")
        self._update_enabled()
        self._show_error(message)

    def _video_finished(self):
        worker = self._video_worker
        self._video_worker = None
        if worker is not None:
            worker.deleteLater()
        if self._closing:
            QtCore.QTimer.singleShot(0, self.close)
        elif self._pending_video is not None:
            self._video_timer.start()

    def _apply_video(self, data: VideoView):
        self._loading = True
        try:
            with self.video_widget.batch_update():
                metadata = data.metadata
                modality = data.modality
                cutoff = float(metadata.get("roi_cutoff_rel", CUTOFF_REL))
                self._restore_roi_cutoff(cutoff)
                if self._gamma_video_key != self.cur_vr.root:
                    self._gamma_video_key = self.cur_vr.root
                    self._reset_preview_gamma()
                self.tracks = data.tracks
                self.selected_beads = set(self.tracks["id"].astype(int))
                pixel = metadata.get("pixel_size_nm")
                if pixel is not None and float(pixel) > 0:
                    self.video_widget.set_pixel_size(float(pixel))
                self.video_widget.set_data(
                    data.stack,
                    data.detections,
                    self.tracks,
                    data.rois,
                    limits=data.limits,
                    beads=metadata.get("beads", ()) if self.tracks.empty else (),
                )
                self.video_widget.set_channel_stacks(
                    data.stack,
                    data.cell_stack,
                    modality.dna_channel_name,
                    (
                        modality.cell_channel_name + " (shared reference)"
                        if modality.has_cell_reference and not modality.is_dual_channel
                        else modality.cell_channel_name
                    ),
                    shared_reference=modality.has_cell_reference
                    and not modality.is_dual_channel,
                    limits=data.limits,
                )
                for widget in (self.msd_widget, self.relative_msd_widget):
                    widget.set_alpha_settings(
                        metadata.get("msd_alpha_mode", "auto"),
                        float(metadata.get("msd_fixed_alpha", 1.0)),
                        redraw=False,
                    )
                self._populate_dna(data.included)
                self._refresh_charts(data)
                self.bead_table.set_undo_enabled(
                    bool(self._removed_points), len(self._removed_points)
                )
            if metadata.get("calibration_pending"):
                self.log(
                    "Calibration changed: rebuild tracks before exporting this video."
                )
        finally:
            self._loading = False

    def _populate_dna(self, included=None):
        identifiers = sorted(self.tracks["id"].astype(int).unique())
        if included is None:
            included = self.cur_vr.load_ensemble_bead_ids(identifiers)
        focus = self.video_widget.active_dna_id
        if focus not in identifiers:
            focus = identifiers[0] if identifiers else None
        for widget, selected in (
            (self.bead_list, self.selected_beads),
            (self.ensemble_bead_list, included),
        ):
            widget.blockSignals(True)
            widget.clear()
            for identifier in identifiers:
                item = QtWidgets.QListWidgetItem(f"Object {identifier}")
                item.setForeground(
                    QtGui.QColor.fromRgbF(*_widgets.bead_color(identifier)[:3])
                )
                item.setData(QtCore.Qt.UserRole, identifier)
                item.setFlags(
                    QtCore.Qt.ItemIsUserCheckable
                    | QtCore.Qt.ItemIsEnabled
                    | QtCore.Qt.ItemIsSelectable
                )
                item.setCheckState(
                    QtCore.Qt.Checked if identifier in selected else QtCore.Qt.Unchecked
                )
                widget.addItem(item)
                if identifier == focus:
                    widget.setCurrentItem(item)
            widget.blockSignals(False)
        self.video_widget.set_active_dna_id(focus)
        self.dna_status.setText(f"{len(included)} / {len(identifiers)} included")

    def _focus_dna(self, item):
        if self.cur_vr is not None and item is not None:
            self.video_widget.set_active_dna_id(item.data(QtCore.Qt.UserRole))

    def _dna_changed(self, _item, ensemble=False):
        if self._loading or self._video_loading or self.cur_vr is None:
            return
        widget = self.ensemble_bead_list if ensemble else self.bead_list
        selected = {
            int(widget.item(row).data(QtCore.Qt.UserRole))
            for row in range(widget.count())
            if widget.item(row).checkState() == QtCore.Qt.Checked
        }
        if ensemble:
            self.cur_vr.save_ensemble_bead_ids(selected)
            self.dna_status.setText(f"{len(selected)} / {widget.count()} included")
        else:
            self.selected_beads = selected
        self._refresh_charts()
        if ensemble and self.workspace_tabs.currentWidget() is self.ensemble:
            self.refresh_ensemble()

    def _set_dna_checks(self, ensemble, checked):
        self._require_current()
        selected = set(self.tracks["id"].astype(int)) if checked else set()
        if ensemble:
            self.cur_vr.save_ensemble_bead_ids(selected)
        else:
            self.selected_beads = selected
        self._populate_dna()
        self._refresh_charts()
        if ensemble and self.workspace_tabs.currentWidget() is self.ensemble:
            self.refresh_ensemble()

    def show_dna(self, identifier):
        self.selected_beads = {int(identifier)}
        self.video_widget.set_active_dna_id(identifier)
        self._populate_dna()
        self._refresh_charts()

    def _refresh_charts(self, data: VideoView | None = None):
        if self.cur_vr is None:
            return
        frame = self.video_widget.cur_frame
        selected = self.selected_beads
        self.video_widget.set_tracks(self.tracks)
        self.video_widget.set_selected_beads(selected)
        self.bead_table.set_data(self.tracks, selected, frame)
        metadata = self.cur_vr.load_meta() if data is None else data.metadata
        shape = metadata.get("frame_shape")
        if shape and metadata.get("pixel_size_nm"):
            self.trajectory_widget.set_fov(
                shape[1], shape[0], float(metadata["pixel_size_nm"]), redraw=False
            )
        self.trajectory_widget.set_data(self.tracks, selected, frame)
        self.xyz_widget.set_data(self.tracks, selected, frame)
        per_track, average = (
            pipeline.load_msd(self.cur_vr, self.tracks) if data is None else data.msd
        )
        self.msd_widget.show_msd(
            per_track,
            average,
            selected=selected,
            tracks=fill_track_gaps(self.tracks, self.cur_vr.n_frames),
        )
        relative = (
            pipeline.relative_tracks_for_msd(self.cur_vr, self.tracks)
            if data is None
            else data.relative
        )
        relative_available = relative is not None and not relative.empty
        relative_index = self.tabs.indexOf(self.relative_msd_widget)
        self.tabs.setTabEnabled(relative_index, relative_available)
        self.tabs.setTabToolTip(
            relative_index,
            ""
            if relative_available
            else "Requires a cell channel and completed registration.",
        )
        relative_curves, relative_average = (
            pipeline.load_relative_msd(self.cur_vr, relative)
            if data is None
            else data.relative_msd
        )
        self.relative_msd_widget.show_msd(
            relative_curves,
            relative_average,
            selected=selected,
            tracks=relative,
        )
        self.video_widget.set_relative_data(
            relative, self.cur_vr.load_cell_motion() if data is None else data.cell_motion
        )

    def _frame_picked(self, frame):
        self.video_widget.set_current_frame(frame, emit=True)

    def _frame_changed(self, frame):
        for widget in (self.bead_table, self.trajectory_widget, self.xyz_widget):
            widget.set_current_frame(frame)

    def save_alpha(self, mode, value):
        if self._loading or self._video_loading or self.cur_vr is None:
            return
        metadata = self.cur_vr.load_meta()
        metadata.update(msd_alpha_mode=mode, msd_fixed_alpha=float(value))
        self.cur_vr.save_meta(metadata)
        for widget in (self.msd_widget, self.relative_msd_widget):
            widget.blockSignals(True)
            widget.set_alpha_settings(mode, value)
            widget.blockSignals(False)

    def _require_current(self):
        if self._video_loading:
            raise ValueError("Wait for the selected video to finish loading.")
        if self.cur_vr is None:
            raise ValueError("Select a video first.")
        if self.cur_vr.load_meta().get("calibration_pending"):
            raise ValueError(
                "Calibration changed: rebuild tracks before analysis or export."
            )
        return self.cur_vr

    def remove_points(self, points):
        self._require_current()
        if self.tracks.empty:
            raise ValueError("No tracked detections are available.")
        points = sorted({(int(identifier), int(frame)) for identifier, frame in points})
        keys = pd.MultiIndex.from_arrays(
            [self.tracks["id"].astype(int), self.tracks["frame"].astype(int)]
        )
        removed = self.tracks[keys.isin(pd.MultiIndex.from_tuples(points))]
        self._removed_points.extend(removed.to_dict("records"))
        self.tracks = self.tracks.drop(removed.index).reset_index(drop=True)
        self._save_edits()
        self.log(
            f"Removed {len(removed)} selected detections; Undo restores them individually."
        )

    def undo_remove(self):
        self._require_current()
        if not self._removed_points:
            raise ValueError("No removed detections remain to undo.")
        record = self._removed_points.pop()
        self.tracks = pd.concat(
            [self.tracks, pd.DataFrame([record])], ignore_index=True
        )
        self._save_edits()

    def auto_remove(self):
        self._require_current()
        points = detect_jump_outliers(self.tracks)
        if not points:
            self.log("No sudden-jump outliers found.")
        elif self._confirm(
            "Remove jump outliers?",
            f"Remove {len(points)} flagged detections using the robust "
            "local-median criterion? Each removal can be undone.",
        ):
            self.remove_points(points)

    def interpolate_tracks(self):
        self._require_current()
        if not self._confirm(
            "Interpolate and extend tracks?",
            "Save the full-video positions used for MSD in the editable tracks? "
            "Missing internal positions are interpolated and endpoints held constant. "
            "Positions without a saved "
            "cell transform are excluded from relative MSD until Re-register is run. "
            "This clears the removal Undo history.",
        ):
            return
        self._save_edits(fill_tracks=True)
        self._removed_points = []
        self.bead_table.set_undo_enabled(False)

    def _save_edits(self, fill_tracks=False):
        acquisition = self.project.videos[str(self.cur_vr.video_path)].acquisition()
        self.tracks, _, _ = pipeline.save_cleaned_tracks(
            self.cur_vr,
            self.tracks,
            acquisition,
            fill_tracks=fill_tracks,
            progress=self.log,
        )
        self.selected_beads.intersection_update(set(self.tracks["id"].astype(int)))
        self._populate_dna()
        self._refresh_charts()
        self.bead_table.set_undo_enabled(
            bool(self._removed_points), len(self._removed_points)
        )
        self.refresh_inputs()

    def refresh_ensemble(self, videos=None):
        if self.project is None or self._job is not None:
            return
        self.ensemble.set_videos(self.selected_videos() if videos is None else videos)

    def export_selected(self):
        self.refresh_ensemble()
        self._export_snapshot("selected_videos.html")

    def export_current(self):
        result = self._require_current()
        self.refresh_ensemble([str(result.video_path)])
        self._export_snapshot(result.stem + "_report.html")

    def _export_snapshot(self, filename, destination=None):
        entries = copy.deepcopy(self.ensemble._report_inputs)
        if not any(not entry["tracks"].empty for entry in entries):
            raise ValueError("No included object tracks are available for this report.")
        if destination is None:
            directory = self.project.root / "reports"
            directory.mkdir(exist_ok=True)
            destination, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export self-contained HTML report",
                str(directory / filename),
                "HTML report (*.html)",
            )
        if not destination:
            return
        records = self.ensemble._records.copy(deep=True)
        fraction = self.ensemble.fit_fraction_spin.value()

        def operation(progress):
            export_html_report_subprocess(
                destination, entries, records, fraction, progress=progress
            )
            return Path(destination)

        self._start_job(
            "Exporting offline HTML report",
            operation,
            lambda path: self.log(f"Report saved: {path}"),
        )

    def choose_source_data(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose prepared labelled source dataset"
        )
        if directory:
            self.select_source_data(directory)

    def select_source_data(self, folder):
        source, _counts = validate_source_dataset(
            folder, CheckpointConfig.from_checkpoint()
        )
        self.source_data_edit.setText(str(source))
        self._remember_gt_folder(source)

    def _load_gt_folder_history(self):
        self.settings.sync()
        if self.settings.status() != QtCore.QSettings.NoError:
            raise OSError(f"Cannot read GT folder history: {self.settings.fileName()}")
        folders = self.settings.value("recentGTFolders", [])
        last = self.settings.value("lastGTFolder", "")
        if not isinstance(folders, list) or not isinstance(last, str):
            raise ValueError("Saved GT folder history has an invalid format.")
        if any(
            not isinstance(folder, str)
            or not folder.strip()
            or not Path(folder).is_absolute()
            for folder in folders + ([last] if last else [])
        ):
            raise ValueError("Saved GT folder locations must be absolute paths.")
        self._recent_gt_folders = list(dict.fromkeys(folders))
        if last:
            if Path(last).is_dir():
                self.source_data_edit.setText(last)
            else:
                self.log(
                    f"Last GT folder is unavailable: {last}. Choose another GT folder."
                )
        self._populate_recent_gt_folders()

    def _populate_recent_gt_folders(self):
        combo = self.recent_gt_folders_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Recent GT folders...", None)
        for folder in self._recent_gt_folders:
            combo.addItem(folder, folder)
            combo.setItemData(combo.count() - 1, folder, QtCore.Qt.ToolTipRole)
        index = combo.findData(self.source_data_edit.text())
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.blockSignals(False)

    def _remember_gt_folder(self, folder):
        folder = str(Path(folder).resolve())
        self._recent_gt_folders = [folder] + [
            item for item in self._recent_gt_folders if item != folder
        ]
        self.settings.setValue("lastGTFolder", folder)
        self.settings.setValue("recentGTFolders", self._recent_gt_folders)
        self.settings.sync()
        if self.settings.status() != QtCore.QSettings.NoError:
            raise OSError(f"Cannot save GT folder history: {self.settings.fileName()}")
        self._populate_recent_gt_folders()

    def open_recent_gt_folder(self, index):
        folder = self.recent_gt_folders_combo.itemData(index)
        if folder is None:
            return
        try:
            self.select_source_data(folder)
        except OPERATION_ERRORS:
            self._populate_recent_gt_folders()
            raise

    def prepare_adaptation(self):
        source = self.source_data_edit.text().strip()
        if not source:
            raise ValueError("Choose a prepared labelled source dataset.")
        preset = self.preset_combo.currentData()
        videos = self.selected_videos() if preset == "bead_noise" else []
        if preset == "bead_noise":
            self._selected_ready()
        source_path = Path(source).expanduser().resolve()
        run = source_path.parent / (
            f".{source_path.name}_finelocnet_preview_"
            + datetime.now().strftime("%Y%m%d-%H%M%S")
            + "-"
            + uuid4().hex[:6]
        )
        project = self.project
        options = asdict(self._noise_options)

        def operation(progress):
            return prepare_in_subprocess(
                project,
                videos,
                source,
                run,
                preset,
                progress,
                options,
                auto_output=True,
            )

        self.training_tabs.setCurrentWidget(self.training_log_view)
        self._start_job(
            "Preparing a six-example preview only", operation, self._adaptive_prepared
        )

    def _adaptive_prepared(self, run):
        from PyQt5.QtGui import QPixmap

        run = Path(run).resolve()
        manifest = json.loads((run / "prepared.json").read_text())
        preset = manifest["preset"]
        if preset not in ("direct_gt", "bead_noise"):
            raise ValueError("This training preparation is not supported.")
        options = self._noise_options
        if manifest.get("noise_options") is not None:
            options = NoiseOptions(**manifest["noise_options"])
            options.validate()
        images = manifest.get("preview_images", [manifest["preview"]])
        if (
            not isinstance(images, list)
            or not images
            or not all(isinstance(path, str) for path in images)
        ):
            raise ValueError("The training preview image list is invalid.")
        pixmaps = [QPixmap(path) for path in images]
        if any(pixmap.isNull() for pixmap in pixmaps):
            raise ValueError("A training preview example could not be opened.")
        original_snrs = manifest.get("preview_original_snr")
        if original_snrs is not None and (
            not isinstance(original_snrs, list)
            or len(original_snrs) != len(images)
            or any(
                not isinstance(snr, (int, float)) or not math.isfinite(snr)
                for snr in original_snrs
            )
        ):
            raise ValueError("The preview's original GT SNR values are invalid.")
        preview_examples = manifest.get("preview_examples")
        if preview_examples is not None and (
            not isinstance(preview_examples, list)
            or len(preview_examples) != len(images)
            or any(not isinstance(example, dict) for example in preview_examples)
        ):
            raise ValueError("The GT preview source/frame provenance is invalid.")
        example_labels = (
            [gt_preview_label(example) for example in preview_examples]
            if preview_examples is not None
            else ["source/frame not recorded"] * len(images)
        )
        snr_values = []
        detected_snr = None
        profile_path = manifest.get("noise_profile")
        if profile_path:
            profile_path = Path(profile_path)
            samples_path = profile_path.with_name("target_noise_samples.csv")
            if profile_path.is_file() and samples_path.is_file():
                profile = json.loads(profile_path.read_text())
                detected_snr = profile["reference"]["target_snr"]
                if (
                    not isinstance(detected_snr, (int, float))
                    or not math.isfinite(detected_snr)
                    or detected_snr <= 0
                ):
                    raise ValueError(
                        "The detected target SNR must be positive and finite."
                    )
                if profile.get("reference_selection", {}).get("rule") != "lowest_snr":
                    self.log(
                        "Older noise reference preserved. Create a new preview to use the lowest object SNR."
                    )
                samples = pd.read_csv(samples_path).sort_values("target_snr")
                for rank, (_, row) in enumerate(samples.iterrows(), start=1):
                    label = Path(str(row.get("source_video", row["target_video"]))).name
                    if "source_roi_index" in row and pd.notna(row["source_roi_index"]):
                        label += f" / ROI {int(row['source_roi_index']) + 1}"
                    snr_values.append(
                        [
                            label,
                            str(int(row["target_frame"])),
                            f"{float(row['target_snr']):.3f}",
                            str(rank),
                            "Yes"
                            if row["target_video"]
                            == profile["reference"]["target_video"]
                            else "",
                        ]
                    )
            elif not manifest.get("dataset_ready", True):
                raise FileNotFoundError(
                    "This preview's target noise profile or SNR measurements are missing."
                )
            else:
                self.log(
                    "Target SNR measurements are unavailable in this older prepared run."
                )
        checkpoint = training_checkpoint(run)
        provenance = None
        if checkpoint.is_file():
            CheckpointConfig.from_checkpoint(checkpoint)
            provenance = json.loads(checkpoint.with_suffix(".json").read_text())
        self._prepared_run = run
        self._trained_checkpoint = None
        self._noise_options = options
        self._detected_noise_snr = detected_snr
        self._preview_pixmaps = pixmaps
        self.training_example_combo.blockSignals(True)
        self.training_example_combo.clear()
        self.training_example_combo.addItems(
            [
                f"GT {index + 1}/{len(images)} | {example_labels[index]} | "
                + (
                    f"original SNR {original_snrs[index]:.3f}"
                    if original_snrs is not None
                    else "original SNR not recorded"
                )
                for index in range(len(images))
            ]
        )
        self.training_example_combo.blockSignals(False)
        self.training_snr_table.setRowCount(len(snr_values))
        for row, values in enumerate(snr_values):
            for column, value in enumerate(values):
                self.training_snr_table.setItem(
                    row, column, QtWidgets.QTableWidgetItem(value)
                )
        self.training_tabs.setTabEnabled(2, bool(snr_values))
        if "source_dataset" in manifest:
            self.source_data_edit.blockSignals(True)
            self.source_data_edit.setText(manifest["source_dataset"])
            self.source_data_edit.setToolTip(manifest["source_dataset"])
            self.source_data_edit.blockSignals(False)
            if Path(manifest["source_dataset"]).is_dir():
                self._remember_gt_folder(manifest["source_dataset"])
        self.training_output_edit.blockSignals(True)
        self.training_output_edit.setText(str(run))
        self.training_output_edit.setToolTip(str(run))
        self.training_output_edit.blockSignals(False)
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(self.preset_combo.findData(preset))
        self.preset_combo.blockSignals(False)
        self.train_button.setText(
            "2. Prepare full data + train"
            if preset == "bead_noise"
            else "2. Train a new network"
        )
        self.training_targets_group.setVisible(preset == "bead_noise")
        self.noise_settings_button.setEnabled(preset == "bead_noise")
        self._sync_noise_slider()
        self.adaptive_status.setText(
            f"Preview ready: {len(images)} GT examples. Review, then explicitly start training."
        )
        if manifest.get("preview_noise_added_count") == 0:
            self.adaptive_status.setText(
                f"Preview ready: {len(images)} examples; no Gaussian noise added.\n"
                "Review the SNRs and noise settings before training."
            )
        self.adaptive_status.setToolTip(str(run))
        self.mode_tabs.setCurrentWidget(self.training_workspace)
        self.training_tabs.setCurrentWidget(self.training_preview_tab)
        self._show_training_example(0)
        if provenance is not None:
            if (
                provenance.get("training_complete") is True
                and int(provenance.get("optimizer_steps", 0)) > 0
            ):
                self._trained_checkpoint = checkpoint
                self._remember_model(checkpoint)
                self.adaptive_status.setText(f"Completed training run: {run}")
            else:
                self.adaptive_status.setText(
                    f"Incomplete training run: {run}\n"
                    "Prepare a new run to train again. Existing files are preserved."
                )
        elif (
            training_model_directory(self._prepared_run).name != "model"
            or (training_model_directory(self._prepared_run) / "training.csv").exists()
        ):
            self.adaptive_status.setText(
                f"Incomplete training run: {run}\n"
                "Prepare a new run to train again. Existing files are preserved."
            )
        self._update_enabled()

    def _show_training_example(self, index):
        if index < 0 or not self._preview_pixmaps:
            return
        if index >= len(self._preview_pixmaps):
            raise ValueError("The selected training preview example is unavailable.")
        self.adaptive_preview.setPixmap(
            self._preview_pixmaps[index].scaled(
                max(320, self.training_tabs.width() - 40),
                max(240, self.training_tabs.height() - 80),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
        )

    def train_adaptation(self):
        if self._prepared_run is None:
            raise ValueError("Prepare or open training data first.")
        run = self._prepared_run
        manifest = json.loads((run / "prepared.json").read_text())
        pending = not manifest.get("dataset_ready", True)
        if pending:
            counts = manifest["source_counts"]
            if not self._confirm(
                "Prepare full dataset and train?",
                f"Add the reviewed matched noise to ALL {counts['data_train']} training/validation "
                f"and {counts['data_test']} test images, then train a new network from random weights? "
                "This step can take several minutes. Source GT files remain unchanged.",
            ):
                return
        gpu = str(self.gpu_spin.value())
        epochs, batch_size = self.epochs_spin.value(), self.batch_spin.value()
        learning_rate = self.lr_spin.value()
        patience = self.early_stop_spin.value()

        def operation(progress):
            return train_prepared(
                run,
                gpu,
                epochs,
                batch_size,
                learning_rate,
                progress,
                early_stop_patience=patience,
            )

        self.training_tabs.setCurrentWidget(self.training_log_view)
        self._start_job(
            "Preparing full data, then training FineLocNet from random weights"
            if pending
            else "Training a new FineLocNet from random weights",
            operation,
            self._adaptive_trained,
        )

    def _adaptive_trained(self, checkpoint):
        self._trained_checkpoint = Path(checkpoint)
        self.set_model(checkpoint)
        self.adaptive_status.setText(
            f"Training and test evaluation complete: {Path(checkpoint).parent.name}\n"
            "The best-loss model is selected. Switch to Inference to use it."
        )
        self.log(
            "Training and held-out test evaluation complete. The newly trained best-loss model "
            "is already selected. Switch to the Inference tab to run inference."
        )
        self._update_enabled()

    def _start_job(self, description, operation, success):
        if self._job is not None:
            raise RuntimeError("Wait for the current operation to finish.")
        if self._video_loading:
            raise RuntimeError("Wait for the selected video to finish loading.")
        self.log(description)
        job = JobThread(operation, self)
        self._job = job
        job.progress.connect(self.log)
        job.completed.connect(lambda result: self._invoke(success, result))
        job.failed.connect(self._show_error)
        job.finished.connect(self._job_finished)
        self.progress.show()
        self.sidebar.setEnabled(False)
        self.training_sidebar.setEnabled(False)
        self.adaptive_noise_group.setEnabled(False)
        self.folder_controls.setEnabled(False)
        self.mode_tabs.tabBar().setEnabled(False)
        self.video_widget.setEnabled(False)
        self.analysis_panel.setEnabled(False)
        self.bead_table.setEnabled(False)
        self.ensemble.setEnabled(False)
        self.workspace_tabs.tabBar().setEnabled(False)
        job.start()

    def _job_finished(self):
        job = self._job
        self._job = None
        self.progress.hide()
        self.sidebar.setEnabled(True)
        self.training_sidebar.setEnabled(True)
        self.folder_controls.setEnabled(True)
        self.mode_tabs.tabBar().setEnabled(True)
        self.video_widget.setEnabled(True)
        self.analysis_panel.setEnabled(True)
        self.ensemble.setEnabled(True)
        self.workspace_tabs.tabBar().setEnabled(True)
        if job is not None:
            job.deleteLater()
        self._update_enabled()
        if self.workspace_tabs.currentWidget() is self.ensemble:
            self.refresh_ensemble()

    def _refresh_after_job(self, _result):
        self.refresh_inputs()
        if self.cur_vr is not None:
            self._removed_points = []
            self._reload_current()
        self.log("Operation completed.")

    def _update_enabled(self):
        if not hasattr(self, "prepare_button"):
            return
        opened = self.project is not None
        selected_paths = self.selected_videos()
        selected = opened and bool(selected_paths)
        for widget in (
            self.processing_settings_button,
            self.dbscan_settings_button,
        ):
            widget.setEnabled(opened)
        self.model_group.setEnabled(True)
        self.refresh_folder_button.setEnabled(
            opened and self.project.data_folder is not None
        )
        self.setup_group.setEnabled(selected and not self._video_loading)
        def configured(path):
            settings = self.project.videos[path]
            return (
                settings.roles_confirmed
                and settings.pixel_size_nm is not None
                and settings.pixel_size_nm > 0
                and settings.frame_interval_s is not None
                and settings.frame_interval_s > 0
            )

        ready = selected and all(configured(path) for path in selected_paths)
        has_rois = ready and all(
            self.project.result(path).load_meta().get("rois")
            for path in selected_paths
        )
        self.detect_button.setEnabled(ready and not self._video_loading)
        self.localize_button.setEnabled(has_rois and not self._video_loading)
        preview_ready = (
            self.cur_vr is not None and not self._video_loading and self._job is None
        )
        cutoff_ready = preview_ready and configured(str(self.cur_vr.video_path))
        self.roi_cutoff_slider.setEnabled(cutoff_ready)
        self.roi_cutoff_reset_button.setEnabled(cutoff_ready)
        self.gamma_slider.setEnabled(preview_ready)
        self.gamma_reset_button.setEnabled(preview_ready)
        self.video_widget.roi_controls.setEnabled(not self._video_loading)
        self.video_widget.setEnabled(not self._video_loading and self._job is None)
        self.analysis_panel.setEnabled(not self._video_loading and self._job is None)
        direct = self.preset_combo.currentData() == "direct_gt"
        self.prepare_button.setEnabled(
            bool(self.source_data_edit.text().strip())
            and (direct or has_rois)
            and not self._video_loading
        )
        self.adaptive_noise_group.setEnabled(self._job is None)
        self.noise_snr_slider.setEnabled(self._detected_noise_snr is not None)
        self.match_detected_button.setEnabled(self._detected_noise_snr is not None)
        self.noise_preview_button.setEnabled(
            not direct and self.prepare_button.isEnabled() and self._job is None
        )
        self.train_button.setEnabled(
            self._prepared_run is not None
            and not self._video_loading
            and training_model_directory(self._prepared_run).name == "model"
            and not any(
                (training_model_directory(self._prepared_run) / name).exists()
                for name in (
                    "checkpoint.pt",
                    "ckpt_best_loss",
                    "ckpt_latest",
                    "training.csv",
                )
            )
        )
        available = (
            self.cur_vr is not None and not self._video_loading and not self.tracks.empty
        )
        has_cell = (
            self.cur_vr is not None
            and not self._video_loading
            and self.cur_vr.modality.has_cell_reference
        )
        self.video_widget.registration_settings_button.setEnabled(has_cell)
        self.video_widget.registration_run_button.setEnabled(
            available
            and has_cell
            and self.project.videos[str(self.cur_vr.video_path)].roles_confirmed
            and not self.cur_vr.load_meta().get("calibration_pending")
        )
        for widget in (
            self.bead_table,
            self.dna_panel,
            self.trajectory_widget,
            self.xyz_widget,
            self.msd_widget,
            self.relative_msd_widget,
        ):
            widget.setEnabled(available)
        self.export_video_button.setEnabled(
            available and not self.cur_vr.load_meta().get("calibration_pending")
        )
        self.retrack_current_button.setEnabled(
            available
            and self.project.videos[str(self.cur_vr.video_path)].roles_confirmed
            and self.cur_vr.is_processed()
        )

    def _confirm(self, title, text):
        return (
            QtWidgets.QMessageBox.question(
                self,
                title,
                text,
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            == QtWidgets.QMessageBox.Yes
        )

    def closeEvent(self, event):
        if self._job is not None:
            QtWidgets.QMessageBox.information(
                self,
                "Operation running",
                "Wait for the current operation to finish before closing FineLocNet Workbench.",
            )
            event.ignore()
            return
        self._closing = True
        self._video_loading = False
        self._pending_video = None
        self._video_timer.stop()
        self._video_generation += 1
        if self._video_worker is not None:
            self._video_worker.requestInterruption()
            self.setEnabled(False)
            self.statusBar().showMessage("Closing after the video reader finishes...")
            event.ignore()
            return
        self._video_reader = VideoReader()
        self.video_widget.release_resources()
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(description="FineLocNet Workbench")
    parser.add_argument(
        "data_folder", nargs="?", type=Path, help="Folder containing input TIFF videos"
    )
    parser.add_argument(
        "--diagnose", action="store_true", help="Print installation diagnostics"
    )
    arguments = parser.parse_args(argv)
    if arguments.diagnose:
        import torch
        from .runtime.runner import load_model

        configuration = CheckpointConfig.from_checkpoint()
        load_model(configuration, torch.device("cpu"))
        print(
            json.dumps(
                {
                    "workbench": __version__,
                    "python": sys.version.split()[0],
                    "pytorch": torch.__version__,
                    "cuda_build": torch.version.cuda,
                    "cuda_available": torch.cuda.is_available(),
                    "bundled_model": "verified",
                    "platform": sys.platform,
                    "application_root": str(Path(__file__).resolve().parent.parent),
                },
                indent=2,
            )
        )
        return 0
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
        sys.argv[:1]
    )
    application.setApplicationName("FineLocNet Workbench")
    application.setOrganizationName("FineLocNet")
    window = MainWindow(arguments.data_folder)
    window.show()
    return application.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
