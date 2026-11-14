"""One window and one shared dataset: preparation → PSF review → export."""

import getpass
from pathlib import Path

import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtGui, QtWidgets
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle

from . import pipeline
from .diagnostics import STAGES
from .export import export_dataset, export_gt, export_preview
from .images import FRAME_OFFSETS, TiffPageCache, center_thumbnail_crop, finite, natural_key, normalized_crop, true_value
from .images import DECISION_COLORS as COLORS
from .project import (
    Calibration, DatasetProject, filter_candidates, source_tiffs, workspace_destination,
)
from .ui_help import HELP

DECISION_NAMES = {"accept": "Accept", "reject": "Reject", "needs_review": "Needs review"}


class WorkspaceLabel(QtWidgets.QLabel):
    def __init__(self):
        super().__init__()
        self.path = "No workspace selected"
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setMinimumWidth(120)
        self.set_path(self.path)

    def set_path(self, path):
        self.path = str(path)
        self.setToolTip(self.path)
        self.setText(self.fontMetrics().elidedText(self.path, QtCore.Qt.ElideMiddle, self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.set_path(self.path)


class Worker(QtCore.QThread):
    progress = QtCore.pyqtSignal(str)
    succeeded = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, operation, parent=None):
        super().__init__(parent)
        self.operation = operation

    def run(self):
        try:
            result = self.operation(self.progress.emit, self.isInterruptionRequested)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")
        else:
            self.succeeded.emit(result)


class ReviewCanvas(FigureCanvasQTAgg):
    candidateSelected = QtCore.pyqtSignal(str, int)

    def __init__(self, cache, parent=None):
        self.figure = Figure(figsize=(7, 5), facecolor="#f5f7f8", layout="constrained")
        super().__init__(self.figure)
        self.setParent(parent)
        self.cache = cache
        self.picks = {}
        self.mpl_connect("pick_event", self._pick)
        self.clear_message("Choose TIFFs and prepare candidates, or open a workspace.")

    def clear_message(self, text):
        self.figure.clear()
        self.figure.set_layout_engine(None)
        self.picks = {}
        axis = self.figure.add_subplot()
        axis.text(.5, .5, text, ha="center", va="center", wrap=True, transform=axis.transAxes)
        axis.set_axis_off()
        self.draw_idle()

    def show_rows(self, rows, selected):
        if rows.empty:
            self.clear_message("No candidates match the filters.")
            return
        self.figure.clear()
        self.figure.set_layout_engine("constrained")
        self.picks = {}
        axis = self.figure.add_subplot()
        for row in rows.to_dict("records"):
            key = (str(row["base_name"]), int(row["candidate_id"]))
            index = int(np.clip(round(float(row["display_focus_index"])), 0, row["num_frames"] - 1))
            crop, x, y = normalized_crop(self.cache.frame(row["tif_path"], index), row)
            thumbnail = center_thumbnail_crop(crop, x, y)
            annotation = AnnotationBbox(
                OffsetImage(thumbnail, cmap="gray", zoom=.52),
                (row["field_x"], row["field_y"]), frameon=True, pad=.05,
                bboxprops={"edgecolor": "#e3a21a" if key == selected else COLORS[row["effective_decision"]],
                           "linewidth": 3 if key == selected else 1.4})
            annotation.set_picker(True)
            annotation.set_zorder(5 if key == selected else 3)
            axis.add_artist(annotation)
            self.picks[annotation] = key
        for fraction in (.25, .5, .75, 1):
            axis.add_patch(Circle((0, 0), fraction * np.sqrt(2), fill=False,
                                  linestyle=":", color="#bbc7cc", linewidth=.8))
        axis.axhline(0, color="#cad5da", linewidth=.6)
        axis.axvline(0, color="#cad5da", linewidth=.6)
        axis.set(xlim=(-1.08, 1.08), ylim=(1.08, -1.08), aspect="equal",
                 xlabel="Normalized x: left −1 → right +1", ylabel="Normalized y:\ntop −1 →\nbottom +1",
                 title=f"{rows.iloc[0]['base_name']} · saved focus crops · {len(rows)} candidates")
        self.draw_idle()

    def _pick(self, event):
        if event.artist in self.picks:
            self.candidateSelected.emit(*self.picks[event.artist])


class FrameStripCanvas(FigureCanvasQTAgg):
    def __init__(self, cache, parent=None):
        self.figure = Figure(figsize=(12, 2.3), facecolor="#f5f7f8")
        super().__init__(self.figure)
        self.setParent(parent)
        self.cache = cache
        self.setFixedHeight(175)

    def show_candidate(self, row, focus):
        self.figure.clear()
        count = self.cache.frame_count(row["tif_path"])
        for panel, offset in enumerate(FRAME_OFFSETS, 1):
            requested = round(focus + offset)
            frame = int(np.clip(requested, 0, count - 1))
            axis = self.figure.add_subplot(1, len(FRAME_OFFSETS), panel)
            crop, x, y = normalized_crop(self.cache.frame(row["tif_path"], frame), row)
            axis.imshow(crop, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.plot(x, y, "+", color="#e3a21a" if offset == 0 else "#408bb4", markersize=6)
            axis.set_title(f"{'MIDDLE' if offset == 0 else f'{offset:+d}'}\nf{frame + 1}"
                           + (" edge" if requested != frame else ""), fontsize=8)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(offset == 0)
                spine.set_color("#e3a21a")
                spine.set_linewidth(2)
        self.figure.subplots_adjust(left=.01, right=.99, bottom=.02, top=.78, wspace=.05)
        self.draw_idle()


class DatasetPreparationsWindow(QtWidgets.QMainWindow):
    def __init__(self, project=None, *, settings=None):
        super().__init__()
        self.project = None
        self.source_folder = None
        self._evidence_pixmap = None
        self.cache = TiffPageCache()
        self.worker = None
        self.current_key = None
        self.current_row = None
        self.filtered = pd.DataFrame()
        self.checked_keys = set()
        self._loading = False
        self.settings = settings if settings is not None else QtCore.QSettings(
            QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope,
            "GPP", "DatasetPreparations")
        self.setWindowTitle("GPP Dataset Preparations")
        self.resize(1440, 900)
        self._build_ui()
        self._refresh_recent()
        self.refresh_state()
        if project is not None:
            self.load_project(project)
        else:
            self._restore_selection()

    def _button(self, text, action, layout):
        button = QtWidgets.QPushButton(text.replace("&", "&&"))
        button.clicked.connect(lambda: self.guard(action))
        layout.addWidget(button)
        return button

    def _help_button(self, topic, layout):
        button = QtWidgets.QToolButton()
        button.setText("(i)")
        button.setToolTip(HELP[topic][0])
        button.setAccessibleName("Help: " + HELP[topic][0])
        button.clicked.connect(lambda: self.show_help(topic))
        layout.addWidget(button)
        return button

    def show_help(self, topic):
        title, text = HELP[topic]
        if topic == "evidence" and self.current_row is not None:
            text = self._evidence_text() + "\n\n" + text
        dialog = QtWidgets.QDialog(self)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        dialog.setWindowTitle(title)
        dialog.resize(580, 470)
        layout = QtWidgets.QVBoxLayout(dialog)
        browser = QtWidgets.QTextBrowser()
        browser.setPlainText(text)
        layout.addWidget(browser)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.close)
        layout.addWidget(buttons)
        dialog.show()

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        self.source_bar = QtWidgets.QWidget()
        source_row = QtWidgets.QHBoxLayout(self.source_bar)
        source_row.setContentsMargins(0, 0, 0, 0)
        source_row.addWidget(QtWidgets.QLabel("TIFF folder"))
        self._button("Choose folder...", self.add_tiffs, source_row)
        source_row.addWidget(QtWidgets.QLabel("Recent"))
        self.recent_sources = QtWidgets.QComboBox()
        self.recent_sources.setMaximumWidth(260)
        self.recent_sources.activated.connect(self._open_recent_source)
        source_row.addWidget(self.recent_sources)
        self.source_label = WorkspaceLabel()
        self.source_label.set_path("Choose the folder containing your source z-stack TIFFs")
        source_row.addWidget(self.source_label, 1)
        root.addWidget(self.source_bar)
        self.workspace_bar = QtWidgets.QWidget()
        header = QtWidgets.QHBoxLayout(self.workspace_bar)
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(QtWidgets.QLabel("Workspace"))
        self.workspace_button = QtWidgets.QToolButton()
        self.workspace_button.setText("Choose / open…")
        self.workspace_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(self.workspace_button)
        for text, action in (("New data workspace...", self.choose_data_workspace),
                             ("Open workspace…", self.open_workspace)):
            menu.addAction(text, lambda checked=False, operation=action: self.guard(operation))
        self.workspace_button.setMenu(menu)
        header.addWidget(self.workspace_button)
        header.addWidget(QtWidgets.QLabel("Recent"))
        self.recent_workspaces = QtWidgets.QComboBox()
        self.recent_workspaces.setMinimumWidth(170)
        self.recent_workspaces.setMaximumWidth(260)
        self.recent_workspaces.activated.connect(self._open_recent)
        header.addWidget(self.recent_workspaces)
        self.workspace_label = WorkspaceLabel()
        header.addWidget(self.workspace_label, 1)
        self._help_button("workflow", header)
        self._button("Full guide", self.show_guide, header)
        root.addWidget(self.workspace_bar)
        self.state_label = QtWidgets.QLabel()
        self.state_label.setWordWrap(True)
        self.state_label.setStyleSheet("background:#e7edf1; padding:6px; border-left:4px solid #52768b;")
        root.addWidget(self.state_label)
        self.tabs = QtWidgets.QTabWidget()
        root.addWidget(self.tabs, 1)
        self._build_prepare_tab()
        self._build_review_tab()
        self._build_export_tab()
        bottom = QtWidgets.QHBoxLayout()
        self.progress_label = QtWidgets.QLabel("Sources stay read-only · New folders only · No model training here")
        self.progress_label.setWordWrap(True)
        bottom.addWidget(self.progress_label, 1)
        self.cancel_button = QtWidgets.QPushButton("Cancel at safe checkpoint")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_operation)
        bottom.addWidget(self.cancel_button)
        root.addLayout(bottom)
        self.setStyleSheet("""
            QMainWindow { background:#f5f7f8; }
            QPushButton { min-height:27px; padding:4px 9px; }
            QToolButton { min-height:24px; padding:3px 7px; }
            QGroupBox { font-weight:600; margin-top:8px; }
            QTableWidget, QListWidget, QPlainTextEdit { background:white; }
        """)

    def _build_prepare_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        sources = QtWidgets.QGroupBox("1 · Source TIFFs in this data workspace")
        source_layout = QtWidgets.QVBoxLayout(sources)
        controls = QtWidgets.QHBoxLayout()
        self._help_button("sources", controls)
        controls.addStretch()
        self.tiff_count = QtWidgets.QLabel("No TIFFs chosen")
        controls.addWidget(self.tiff_count)
        source_layout.addLayout(controls)
        self.tiff_list = QtWidgets.QListWidget()
        self.tiff_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.tiff_list.currentRowChanged.connect(lambda: self.guard(self.show_source_preview))
        source_layout.addWidget(self.tiff_list, 1)
        preparation_splitter = QtWidgets.QSplitter()
        source_column = QtWidgets.QWidget()
        source_column_layout = QtWidgets.QVBoxLayout(source_column)
        source_column_layout.setContentsMargins(0, 0, 0, 0)
        source_column_layout.addWidget(sources, 1)
        preparation_splitter.addWidget(source_column)
        evidence = QtWidgets.QWidget()
        evidence_layout = QtWidgets.QVBoxLayout(evidence)
        evidence_layout.setContentsMargins(0, 0, 0, 0)
        evidence_layout.addWidget(QtWidgets.QLabel("Stage inputs and saved outputs"))
        self.evidence_stage = QtWidgets.QComboBox()
        for title, _ in STAGES:
            self.evidence_stage.addItem(title)
        self.evidence_stage.currentIndexChanged.connect(lambda: self.guard(self.refresh_evidence))
        evidence_layout.addWidget(self.evidence_stage)
        self.evidence_description = QtWidgets.QLabel()
        self.evidence_description.setWordWrap(True)
        evidence_layout.addWidget(self.evidence_description)
        self.evidence_files = QtWidgets.QComboBox()
        self.evidence_files.currentIndexChanged.connect(lambda: self.guard(self.show_saved_evidence))
        evidence_layout.addWidget(self.evidence_files)
        self.evidence_image = QtWidgets.QLabel("Select a TIFF to inspect its full FOV input.")
        self.evidence_image.setAlignment(QtCore.Qt.AlignCenter)
        self.evidence_image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.evidence_image.installEventFilter(self)
        preview_scroll = QtWidgets.QScrollArea()
        preview_scroll.setWidgetResizable(True)
        preview_scroll.setWidget(self.evidence_image)
        evidence_layout.addWidget(preview_scroll, 1)
        output_row = QtWidgets.QHBoxLayout()
        self.evidence_path = WorkspaceLabel()
        output_row.addWidget(self.evidence_path, 1)
        self.evidence_open_button = self._button("Open stage outputs", self.open_stage_outputs, output_row)
        evidence_layout.addLayout(output_row)
        next_row = QtWidgets.QHBoxLayout()
        self.adjust_stage_button = self._button("Review / adjust this step", self.adjust_evidence_stage, next_row)
        self.following_button = self._button("Continue following steps", self.continue_following_steps, next_row)
        evidence_layout.addLayout(next_row)
        preparation_splitter.addWidget(evidence)
        preparation_splitter.setStretchFactor(0, 0)
        preparation_splitter.setStretchFactor(1, 1)
        preparation_splitter.setSizes([350, 950])
        layout.addWidget(preparation_splitter, 1)
        calibration = QtWidgets.QGroupBox("Acquisition calibration · new preparation")
        form = QtWidgets.QFormLayout(calibration)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldsStayAtSizeHint)
        self.z_step = QtWidgets.QDoubleSpinBox()
        self.z_step.setDecimals(3)
        self.z_step.setRange(.001, 100000)
        self.z_step.setValue(50)
        self.z_step.setSuffix(" nm / frame")
        self.z_step.setFixedWidth(190)
        self.pixel_size = QtWidgets.QDoubleSpinBox()
        self.pixel_size.setDecimals(3)
        self.pixel_size.setRange(.001, 100000)
        self.pixel_size.setValue(76)
        self.pixel_size.setSuffix(" nm / pixel")
        self.pixel_size.setFixedWidth(190)
        form.addRow("Axial step", self.z_step)
        form.addRow("Lateral pixel size", self.pixel_size)
        self.test_percent = QtWidgets.QSpinBox()
        self.test_percent.setRange(1, 99)
        self.test_percent.setValue(10)
        self.test_percent.setSuffix("% fields")
        self.test_percent.setFixedWidth(190)
        self.test_percent.setToolTip(
            "Percentage of accepted whole fields reserved for testing, rounded up; "
            "at least one field per split. No TIFF's frames/crops cross splits.")
        form.addRow("Automatic test split", self.test_percent)
        calibration_note = QtWidgets.QLabel(
            "50 / 76 are historical defaults, not measurements. Prepared workspace calibration stays frozen.")
        calibration_note.setWordWrap(True)
        calibration_info = QtWidgets.QHBoxLayout()
        calibration_info.addWidget(calibration_note, 1)
        self._help_button("calibration", calibration_info)
        form.addRow(calibration_info)
        source_column_layout.addWidget(calibration)
        controls = QtWidgets.QHBoxLayout()
        self.full_pipeline_button = self._button("Run full pipeline", self.run_full_pipeline, controls)
        self.full_pipeline_button.setStyleSheet("font-weight:600; background:#dcefe5;")
        self.full_pipeline_button.setToolTip(
            "Prepare candidates, compute consensus/z correction, assign whole-field splits, "
            "export all accepted labels, then open the final spatial/PSF review.")
        self.prepare_button = self._button("2 · Prepare candidates…", self.prepare_tiffs, controls)
        self.continue_button = self._button("Continue from saved reviews", self.continue_pipeline, controls)
        self.review_button = self._button("Go to candidate review", lambda: self.tabs.setCurrentIndex(1), controls)
        controls.addStretch()
        layout.addLayout(controls)
        self.preparation_hint = QtWidgets.QLabel("Choose a TIFF folder and data workspace, then run preparation.")
        layout.addWidget(self.preparation_hint)
        self.log_toggle = QtWidgets.QToolButton()
        self.log_toggle.setText("Activity log ▸")
        self.log_toggle.setCheckable(True)
        layout.addWidget(self.log_toggle, 0, QtCore.Qt.AlignLeft)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Job progress and explicit errors appear here.")
        self.log.setMaximumHeight(140)
        layout.addWidget(self.log)
        self.log.hide()
        self.log_toggle.toggled.connect(self._toggle_log)
        self.tabs.addTab(page, "1–2 · Choose && prepare")

    def _build_review_tab(self):
        page = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(page)
        top = QtWidgets.QHBoxLayout()
        self.review_stage = QtWidgets.QComboBox()
        self.review_stage.addItem("3 · Initial candidate review", "stage3")
        self.review_stage.addItem("5 · Final label review", "final")
        self.review_stage.addItem("Final spatial / PSF overview", "spatial")
        self.review_stage.currentIndexChanged.connect(lambda: self.guard(self.refresh_review))
        top.addWidget(self.review_stage)
        self._help_button("review", top)
        self.calibrate_button = self._button("4 · Run reviewed consensus & z correction", self.run_calibration, top)
        self._help_button("consensus", top)
        self._button("Curves / z-fit", self.review_evidence, top)
        self.spatial_edit_button = self._button("Edit selected review", self.edit_spatial_candidate, top)
        top.addStretch()
        root.addLayout(top)
        self.review_hint = QtWidgets.QLabel("Save initial focus and decisions before correction; inspect final labels afterward.")
        self.review_hint.setWordWrap(True)
        root.addWidget(self.review_hint)
        filters = QtWidgets.QHBoxLayout()
        self.fov_filter = QtWidgets.QComboBox()
        self.fov_filter.addItem("All fields", "all")
        filters.addWidget(QtWidgets.QLabel("Field"))
        filters.addWidget(self.fov_filter)
        self.decision_filter = QtWidgets.QComboBox()
        self.decision_filter.addItem("All decisions", "all")
        for value, text in DECISION_NAMES.items():
            self.decision_filter.addItem(text, value)
        filters.addWidget(self.decision_filter)
        self.source_filter = QtWidgets.QComboBox()
        for text, value in (("All sources", "all"), ("Human", "human"), ("Automatic", "automatic")):
            self.source_filter.addItem(text, value)
        filters.addWidget(self.source_filter)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Find field or candidate, e.g. F01 B00")
        filters.addWidget(self.search, 1)
        self._button("Reset filters", self.reset_filters, filters)
        self._help_button("filters", filters)
        self.more_filters = QtWidgets.QToolButton()
        self.more_filters.setText("More filters ▸")
        self.more_filters.setCheckable(True)
        filters.addWidget(self.more_filters)
        root.addLayout(filters)
        self.advanced_filters = QtWidgets.QWidget()
        advanced = QtWidgets.QVBoxLayout(self.advanced_filters)
        advanced.setContentsMargins(0, 0, 0, 0)
        spatial_filters = QtWidgets.QHBoxLayout()
        spatial_filters.addWidget(QtWidgets.QLabel("Radius %"))
        self.radius_min, self.radius_max = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
        for box in (self.radius_min, self.radius_max):
            box.setRange(0, 100)
            box.setMaximumWidth(75)
            spatial_filters.addWidget(box)
            box.valueChanged.connect(lambda: self.guard(self.refresh_review))
        self.radius_max.setValue(100)
        spatial_filters.addWidget(QtWidgets.QLabel("Saturation ≤ %"))
        self.saturation = QtWidgets.QDoubleSpinBox()
        self.saturation.setRange(0, 100)
        self.saturation.setValue(100)
        self.saturation.setMaximumWidth(80)
        spatial_filters.addWidget(self.saturation)
        self.quality_filter = QtWidgets.QComboBox()
        for text, value in (("All quality", "all"), ("Pass", "AUTO_QUALITY_PASS"),
                            ("Warning", "AUTO_REVIEW_WARNING"), ("Insufficient track", "AUTO_INSUFFICIENT_TRACK")):
            self.quality_filter.addItem(text, value)
        self.lobe_filter = QtWidgets.QComboBox()
        for text, value in (("All lobes", "all"), ("Qualified", "qualified"), ("Unqualified", "unqualified")):
            self.lobe_filter.addItem(text, value)
        self.zfit_filter = QtWidgets.QComboBox()
        for text, value in (("All z fits", "all"), ("Clean", "clean"), ("Flagged", "flagged"),
                            ("Not evaluated", "not_evaluated")):
            self.zfit_filter.addItem(text, value)
        for label, box in (("Automatic quality", self.quality_filter), ("Lobes", self.lobe_filter),
                           ("Z-fit", self.zfit_filter)):
            spatial_filters.addWidget(QtWidgets.QLabel(label))
            spatial_filters.addWidget(box)
        spatial_filters.addStretch()
        advanced.addLayout(spatial_filters)
        root.addWidget(self.advanced_filters)
        self.advanced_filters.hide()
        self.more_filters.toggled.connect(self._toggle_filters)
        self.selection_bar = QtWidgets.QWidget()
        selection = QtWidgets.QHBoxLayout(self.selection_bar)
        selection.setContentsMargins(0, 0, 0, 0)
        self._button("Select visible crops", self.check_visible, selection)
        self._button("Clear crop selection", self.clear_checked, selection)
        self.selection_count = QtWidgets.QLabel("0 selected primary crops")
        selection.addWidget(self.selection_count)
        self._help_button("subset", selection)
        selection.addStretch()
        root.addWidget(self.selection_bar)
        for box in (self.fov_filter, self.decision_filter, self.source_filter, self.quality_filter,
                    self.lobe_filter, self.zfit_filter):
            box.currentIndexChanged.connect(lambda: self.guard(self.refresh_review))
        self.saturation.valueChanged.connect(lambda: self.guard(self.refresh_review))
        self.search.textChanged.connect(lambda: self.guard(self.refresh_review))
        splitter = QtWidgets.QSplitter()
        root.addWidget(splitter, 1)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Crop", "Field", "Candidate", "Decision", "Focus frame", "Source", "Split"])
        self.table.horizontalHeaderItem(0).setToolTip("Checked candidates become primary crops only in Selected primary crops export mode.")
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(lambda: self.guard(self.select_table_row))
        self.table.itemChanged.connect(self._check_changed)
        splitter.addWidget(self.table)
        spatial = QtWidgets.QWidget()
        spatial_layout = QtWidgets.QVBoxLayout(spatial)
        spatial_layout.setContentsMargins(0, 0, 0, 0)
        self.field_canvas = ReviewCanvas(self.cache)
        self.field_canvas.candidateSelected.connect(self.select_key)
        spatial_layout.addWidget(NavigationToolbar2QT(self.field_canvas, self))
        spatial_layout.addWidget(self.field_canvas, 1)
        splitter.addWidget(spatial)
        splitter.setSizes([530, 820])
        self.strip = FrameStripCanvas(self.cache)
        root.addWidget(self.strip)
        self.review_edit_bar = QtWidgets.QWidget()
        edit = QtWidgets.QHBoxLayout(self.review_edit_bar)
        edit.setContentsMargins(0, 0, 0, 0)
        self.candidate_label = QtWidgets.QLabel("Select a candidate.")
        edit.addWidget(self.candidate_label)
        edit.addWidget(QtWidgets.QLabel("Focus frame (1-based)"))
        self.focus = QtWidgets.QDoubleSpinBox()
        self.focus.setDecimals(2)
        self.focus.setSingleStep(.5)
        self.focus.setRange(1, 1)
        self.focus.valueChanged.connect(lambda: self.guard(self.preview_focus))
        edit.addWidget(self.focus)
        self.focus_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.focus_slider.setRange(1, 1)
        self.focus_slider.valueChanged.connect(self._slider_changed)
        edit.addWidget(self.focus_slider, 1)
        self.decision = QtWidgets.QComboBox()
        for value, text in DECISION_NAMES.items():
            self.decision.addItem(text, value)
        edit.addWidget(self.decision)
        self.save_button = self._button("Save review", self.save_review, edit)
        self.save_next_button = self._button("Save + next", self.save_next, edit)
        self.restore_button = self._button("Restore baseline", self.restore_initial, edit)
        self._help_button("review", edit)
        root.addWidget(self.review_edit_bar)
        self.review_detail_bar = QtWidgets.QWidget()
        detail = QtWidgets.QHBoxLayout(self.review_detail_bar)
        detail.setContentsMargins(0, 0, 0, 0)
        self.note = QtWidgets.QLineEdit()
        self.note.setPlaceholderText("Review note (saved with reviewer and immutable history)")
        detail.addWidget(self.note, 1)
        self.metrics = QtWidgets.QLabel("Focus and decision edits are previews until saved.")
        self.metrics.setWordWrap(True)
        detail.addWidget(self.metrics)
        self._help_button("evidence", detail)
        root.addWidget(self.review_detail_bar)
        self.decision.currentIndexChanged.connect(self._review_edit_changed)
        self.note.textChanged.connect(self._review_edit_changed)
        self.tabs.addTab(page, "3–5 · Review && correct")

    def _build_export_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        intro = QtWidgets.QLabel("6 · Assign whole fields, then export a labelled root for FineLocNet Training. No training runs here.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        fields = QtWidgets.QGroupBox("Whole-field train/test assignment")
        field_layout = QtWidgets.QVBoxLayout(fields)
        self.split_table = QtWidgets.QTableWidget(0, 4)
        self.split_table.setHorizontalHeaderLabels(["Field", "Candidates", "Accepted final labels", "Split"])
        self.split_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.split_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.split_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.split_table.verticalHeader().hide()
        self.split_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.split_table.setMinimumHeight(130)
        self.split_table.setMaximumHeight(220)
        self.split_table.itemSelectionChanged.connect(self._select_split_row)
        field_layout.addWidget(self.split_table)
        assign = QtWidgets.QHBoxLayout()
        assign.addWidget(QtWidgets.QLabel("Field"))
        self.split_field = QtWidgets.QComboBox()
        self.split_field.currentIndexChanged.connect(self._split_field_changed)
        assign.addWidget(self.split_field)
        self.split = QtWidgets.QComboBox()
        self.split.addItem("Train", "train")
        self.split.addItem("Test", "test")
        assign.addWidget(self.split)
        self.split_button = self._button("Apply to whole field", self.save_split, assign)
        self._help_button("split", assign)
        assign.addStretch()
        assign.addWidget(QtWidgets.QLabel("Both splits need accepted labels for dataset export."))
        field_layout.addLayout(assign)
        layout.addWidget(fields)
        subset = QtWidgets.QHBoxLayout()
        subset.addWidget(QtWidgets.QLabel("Export scope"))
        self.export_selection = QtWidgets.QComboBox()
        self.export_selection.addItems(["All accepted final labels", "Selected primary crops"])
        self.export_selection.currentIndexChanged.connect(lambda: self.guard(self.refresh_export_preview))
        subset.addWidget(self.export_selection)
        self._help_button("subset", subset)
        subset.addStretch()
        self._button("Choose crops in review", lambda: self.tabs.setCurrentIndex(1), subset)
        layout.addLayout(subset)
        self.export_summary = QtWidgets.QPlainTextEdit()
        self.export_summary.setReadOnly(True)
        layout.addWidget(self.export_summary, 1)
        controls = QtWidgets.QHBoxLayout()
        self._button("Refresh preview", self.refresh_export_preview, controls)
        self.export_dataset_button = self._button("Create GT dataset", self.export_dataset_action, controls)
        self.export_gt_button = self._button("Save review tables only", self.export_gt_action, controls)
        self._help_button("export", controls)
        controls.addStretch()
        layout.addLayout(controls)
        help_text = QtWidgets.QLabel("Handoff: select the exported root containing data_train/ and data_test/ in FineLocNet Training.\n"
                                    "Measured baseline: clean/noise crops are identical, not noisy/noise-free pairs. Accepted neighbors stay labelled.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        dataset_row = QtWidgets.QHBoxLayout()
        dataset_row.addWidget(QtWidgets.QLabel("FineLocNet GT folder"))
        self.dataset_path = QtWidgets.QLineEdit()
        self.dataset_path.setReadOnly(True)
        self.dataset_path.setPlaceholderText("Created automatically inside the data workspace")
        self.dataset_path.setToolTip(
            "Last completed dataset. Saved review/split changes require Continue from saved reviews "
            "or a new dataset export; earlier datasets remain unchanged.")
        dataset_row.addWidget(self.dataset_path, 1)
        self.copy_dataset_button = self._button("Copy path", self.copy_dataset_path, dataset_row)
        self.dataset_path.textChanged.connect(
            lambda text: self.copy_dataset_button.setEnabled(bool(text)))
        layout.addLayout(dataset_row)
        self.tabs.addTab(page, "6 · Split && export")
        self.tabs.currentChanged.connect(self._tab_changed)

    def guard(self, operation):
        try:
            operation()
        except Exception as error:
            self.progress_label.setText(f"Action not completed: {error}")
            QtWidgets.QMessageBox.warning(self, "GPP Dataset Preparations", f"{type(error).__name__}: {error}")

    def require_idle(self):
        if self.worker is not None:
            raise RuntimeError("A job is running. Wait for completion or cancel at a safe checkpoint.")

    def require_project(self):
        self.require_idle()
        if self.project is None:
            raise ValueError("Choose a TIFF folder and create a data workspace, or open a saved workspace first.")
        return self.project

    def _calibration(self):
        return Calibration(self.z_step.value(), self.pixel_size.value())

    def _refresh_recent(self):
        history = self.settings.value("recent_workspaces", [])
        if isinstance(history, str):
            history = [history]
        self.recent_workspaces.clear()
        self.recent_workspaces.addItem("Select recent…", None)
        for text in list(dict.fromkeys(str(p) for p in (history or []) if p))[:10]:
            path = Path(text)
            associations = self.settings.value("workspace_sources", {}) or {}
            if self.source_folder is not None and associations.get(text) not in (
                    None, str(self.source_folder)):
                continue
            self.recent_workspaces.addItem(f"{path.name} — {path.parent}", text)
            self.recent_workspaces.setItemData(self.recent_workspaces.count() - 1, text, QtCore.Qt.ToolTipRole)
        self.recent_workspaces.setEnabled(self.recent_workspaces.count() > 1)
        history = self.settings.value("recent_tiff_folders", []) or []
        if isinstance(history, str):
            history = [history]
        self.recent_sources.clear()
        self.recent_sources.addItem("Select recent TIFF folder...", None)
        for value in history:
            path = Path(value)
            self.recent_sources.addItem(path.name, str(path))
            self.recent_sources.setItemData(self.recent_sources.count() - 1, str(path), QtCore.Qt.ToolTipRole)
        self.recent_sources.setEnabled(self.recent_sources.count() > 1)

    def _remember_workspace(self):
        path = self.project.root
        if not (path / "project.json").is_file():
            return
        previous = self.settings.value("recent_workspaces", []) or []
        if isinstance(previous, str):
            previous = [previous]
        current = str(path.resolve())
        self.settings.setValue("recent_workspaces", [current] + [p for p in previous if p != current][:9])
        if self.source_folder is not None:
            associations = self.settings.value("workspace_sources", {}) or {}
            associations[current] = str(self.source_folder)
            self.settings.setValue("workspace_sources", associations)
            self.settings.setValue("last_workspace", current)
            self._remember_source()
        self.settings.sync()
        self._refresh_recent()

    def _remember_source(self):
        if self.source_folder is None:
            return
        previous = self.settings.value("recent_tiff_folders", []) or []
        if isinstance(previous, str):
            previous = [previous]
        current = str(self.source_folder)
        self.settings.setValue("recent_tiff_folders", [current] + [p for p in previous if p != current][:9])
        self.settings.setValue("last_tiff_folder", current)
        self.settings.sync()

    def _restore_selection(self):
        source = self.settings.value("last_tiff_folder")
        workspace = self.settings.value("last_workspace")
        if not source:
            return
        try:
            self.select_source_folder(source, choose_workspace=False)
            if workspace:
                self.open_workspace_path(workspace)
        except (OSError, ValueError, KeyError) as error:
            self._progress(f"Previous selection could not be restored: {error}. Choose a TIFF folder and workspace.")

    def _open_recent_source(self, index):
        path = self.recent_sources.itemData(index)
        if path:
            self.guard(lambda: self.select_source_folder(path))
        self.recent_sources.setCurrentIndex(0)

    def _clear_workspace(self):
        self.project = None
        self.cache.close()
        self.tiff_list.clear()
        self.current_key = self.current_row = None
        self.filtered = pd.DataFrame()
        self.checked_keys.clear()
        self._loading = True
        self.table.setRowCount(0)
        self.split_table.setRowCount(0)
        self.split_field.clear()
        self.fov_filter.clear()
        self.fov_filter.addItem("All fields", "all")
        self.review_stage.setCurrentIndex(0)
        self.note.clear()
        self.focus.setValue(1)
        self._loading = False
        self.reset_filters()
        self.field_canvas.clear_message("No workspace active. Choose or create a data workspace for this TIFF folder.")
        self.strip.figure.clear()
        self.strip.draw_idle()
        self.candidate_label.setText("No candidate selected.")
        self.metrics.setText("No saved review loaded.")
        self.export_summary.setPlainText("No workspace selected for this TIFF folder.")
        self.export_selection.setCurrentIndex(0)
        self.dataset_path.clear()
        self.test_percent.setValue(10)
        self.workspace_label.set_path("Choose or create a data workspace")
        self._evidence_pixmap = None
        self.evidence_image.clear()
        self.evidence_stage.setCurrentIndex(0)
        self.log.clear()
        self.progress_label.setText("TIFF source selected. Choose or create its data workspace.")
        self.tabs.setCurrentIndex(0)
        self.settings.remove("last_workspace")
        self.refresh_state()
        self.refresh_evidence()

    def select_source_folder(self, folder, *, choose_workspace=True):
        self.require_idle()
        folder = Path(folder).expanduser().resolve()
        paths = source_tiffs(folder)
        changed = folder != self.source_folder
        if changed:
            self.source_folder = folder
            self._clear_workspace()
        if changed or self.project is None:
            self._list_source_tiffs(paths)
        self.source_label.set_path(folder)
        self._remember_source()
        self._refresh_recent()
        self.refresh_state()
        if choose_workspace:
            self.choose_data_workspace()

    def _list_source_tiffs(self, paths):
        self.tiff_list.clear()
        for path in paths:
            item = QtWidgets.QListWidgetItem(Path(path).name, self.tiff_list)
            item.setData(QtCore.Qt.UserRole, str(path))
            item.setToolTip(str(path))
        self.tiff_list.setCurrentRow(0)

    def create_data_workspace(self, parent):
        self.require_idle()
        if self.source_folder is None:
            raise ValueError("Choose a TIFF folder first.")
        destination = workspace_destination(parent, self.source_folder)
        project = DatasetProject.create_workspace(
            self.source_folder, destination, Calibration(self.z_step.value(), self.pixel_size.value()))
        self.settings.setValue("workspace_parent", str(destination.parent))
        self.load_project(project)
        return project

    def choose_data_workspace(self):
        self.require_idle()
        if self.source_folder is None:
            raise ValueError("Choose the source TIFF folder first.")
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Choose the data workspace for this TIFF folder")
        dialog.resize(720, 230)
        layout = QtWidgets.QVBoxLayout(dialog)
        source = QtWidgets.QLabel(str(self.source_folder))
        source.setWordWrap(True)
        layout.addWidget(source)
        choice = QtWidgets.QComboBox()
        choice.addItem("Create a new preparation attempt", None)
        for index in range(1, self.recent_workspaces.count()):
            path = self.recent_workspaces.itemData(index)
            choice.addItem(f"Resume: {Path(path).name}", path)
            choice.setItemData(choice.count() - 1, path, QtCore.Qt.ToolTipRole)
        layout.addWidget(choice)
        row = QtWidgets.QHBoxLayout()
        parent = QtWidgets.QLineEdit(str(self.settings.value("workspace_parent", str(self.source_folder.parent))))
        row.addWidget(parent, 1)
        browse = QtWidgets.QPushButton("Choose parent folder...")
        def choose_parent():
            path = QtWidgets.QFileDialog.getExistingDirectory(dialog, "Parent for the new data workspace", parent.text())
            if path:
                parent.setText(path)
        browse.clicked.connect(choose_parent)
        row.addWidget(browse)
        layout.addLayout(row)
        layout.addWidget(QtWidgets.QLabel(f"New name: timestamp_preps_{self.source_folder.name}"))
        existing = QtWidgets.QPushButton("Browse another saved workspace...")
        def choose_existing():
            path = QtWidgets.QFileDialog.getExistingDirectory(dialog, "Open a workspace for this TIFF folder")
            if path:
                choice.addItem(f"Resume: {Path(path).name}", path)
                choice.setCurrentIndex(choice.count() - 1)
        existing.clicked.connect(choose_existing)
        layout.addWidget(existing)
        choice.currentIndexChanged.connect(lambda: (parent.setEnabled(choice.currentData() is None),
                                                    browse.setEnabled(choice.currentData() is None)))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        if choice.currentData():
            self.open_workspace_path(choice.currentData())
        else:
            self.create_data_workspace(parent.text())

    def _open_recent(self, index):
        path = self.recent_workspaces.itemData(index)
        if path:
            self.guard(lambda: self.open_workspace_path(path))
        self.recent_workspaces.setCurrentIndex(0)

    def _update_controls(self):
        has_project = self.project is not None
        has_candidate = has_project and self.current_row is not None
        final_current = has_project and self.project.final_is_current
        editable = has_candidate and (self.stage() == "stage3" or
                                      self.stage() == "final" and final_current)
        draft = has_project and self.project.stage3.empty
        self.prepare_button.setEnabled(draft and self.tiff_list.count() > 0)
        self.review_button.setEnabled(has_project and not draft)
        accepted_initial = has_project and not draft and self.project.rows("stage3")["effective_decision"].eq("accept").any()
        self.calibrate_button.setEnabled(bool(accepted_initial))
        self.calibrate_button.setToolTip("Uses saved accepted initial reviews only. Save previews first; rejected/pending candidates are excluded.")
        for widget in (self.focus, self.focus_slider, self.decision, self.note,
                       self.save_button, self.save_next_button, self.restore_button):
            widget.setEnabled(editable)
        self.split_button.setEnabled(has_project and self.split_field.count() > 0)
        gt_ready = dataset_ready = False
        if final_current:
            try:
                summary = export_preview(self.project, self._export_keys(), dataset=False)
                gt_ready = True
                dataset_ready = bool(summary["train"]["beads"] and summary["test"]["beads"])
            except (ValueError, KeyError):
                pass
        self.export_gt_button.setEnabled(gt_ready)
        self.export_dataset_button.setEnabled(dataset_ready)
        self.export_dataset_button.setToolTip("Needs current accepted final labels in both selected whole-field splits. See Refresh preview for details.")
        count = self.tiff_list.count()
        self.tiff_count.setText(f"{count} TIFF{'s' if count != 1 else ''}" if count else "No TIFFs chosen")
        self.tiff_count.setToolTip("All listed files will be prepared; highlighting only selects the input preview.")
        self.preparation_hint.setText(
            "Ready: run the full pipeline, or prepare candidates to review intermediate stages first."
            if draft and count
            else "Choose a TIFF folder and data workspace. Completed attempts stay preserved.")
        self.selection_count.setText(f"{len(self.checked_keys)} selected primary crops")
        self.copy_dataset_button.setEnabled(bool(self.dataset_path.text()))
        self.full_pipeline_button.setEnabled(
            has_project and self.tiff_list.count() > 0)
        self.full_pipeline_button.setText("Run full pipeline" if draft or not has_project else "Run full pipeline in new attempt")
        self.continue_button.setEnabled(has_project and not draft)
        self.spatial_edit_button.setEnabled(has_candidate and self.stage() == "spatial")
        self.following_button.setEnabled(has_project)
        self.adjust_stage_button.setEnabled(has_project)

    def _toggle_filters(self, visible):
        self.advanced_filters.setVisible(visible)
        self.more_filters.setText("More filters ▾" if visible else "More filters ▸")

    def _toggle_log(self, visible):
        self.log.setVisible(visible)
        self.log_toggle.setText("Activity log ▾" if visible else "Activity log ▸")

    def _scale_evidence(self):
        if self._evidence_pixmap is not None:
            self.evidence_image.setPixmap(self._evidence_pixmap.scaled(
                max(200, self.evidence_image.width() - 8),
                max(150, self.evidence_image.height() - 8),
                QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "evidence_image"):
            self._scale_evidence()

    def eventFilter(self, watched, event):
        if watched is self.evidence_image and event.type() == QtCore.QEvent.Resize:
            self._scale_evidence()
        return super().eventFilter(watched, event)

    def show_source_preview(self):
        if self._loading or self.tiff_list.currentItem() is None:
            return
        path = self.tiff_list.currentItem().data(QtCore.Qt.UserRole)
        frame = self.cache.frame_count(path) // 2
        image = np.asarray(self.cache.frame(path, frame), dtype=float)
        if not np.isfinite(image).all():
            raise ValueError("Source preview needs finite TIFF pixels.")
        low, high = np.percentile(image, (1, 99.5))
        gray = np.ascontiguousarray(
            np.clip((image - low) / max(high - low, 1e-9), 0, 1) * 255,
            dtype=np.uint8)
        preview = QtGui.QImage(gray.data, gray.shape[1], gray.shape[0],
                              gray.strides[0], QtGui.QImage.Format_Grayscale8).copy()
        self._evidence_pixmap = QtGui.QPixmap.fromImage(preview)
        self.evidence_description.setText(
            f"Raw FOV input: {Path(path).name}, plane {frame + 1}. Display contrast only; source pixels stay unchanged.")
        self._scale_evidence()

    def refresh_evidence(self):
        stage = self.evidence_stage.currentIndex() + 1
        self.evidence_description.setText(STAGES[stage - 1][1])
        selected = self.evidence_files.currentData()
        self.evidence_files.blockSignals(True)
        self.evidence_files.clear()
        manifest = getattr(self.project, "manifest", {}) if self.project is not None else {}
        entries = [*manifest.get("preparation_previews", []), *manifest.get("calibration_previews", [])]
        for entry in entries:
            if entry["stage"] == stage:
                self.evidence_files.addItem(entry["label"], entry["path"])
        if selected is not None:
            self.evidence_files.setCurrentIndex(max(0, self.evidence_files.findData(selected)))
        self.evidence_files.blockSignals(False)
        folders = ("01_roi_detection", "02_lobe_symmetry", "03_lobe_filter",
                   "04_consensus_psf", "05_psf_zfix", "06_final_labels")
        if self.project is not None:
            prefix = manifest.get("calibration_run", "") if stage >= 4 else ""
            path = (self.project.root / prefix / folders[stage - 1]).resolve()
            if not path.is_relative_to(self.project.root.resolve()):
                raise ValueError("Stage output path is outside the data workspace.")
            if stage == 6 and manifest.get("latest_gt_dataset"):
                path = (self.project.root / manifest["latest_gt_dataset"]).resolve()
                if not path.is_relative_to(self.project.root.resolve()):
                    raise ValueError("Dataset path is outside the data workspace.")
            self.evidence_path.set_path(path)
            self.evidence_open_button.setEnabled(path.is_dir())
            if stage >= 4 and prefix and not self.project.final_is_current:
                self.evidence_description.setText("Previous calibration (stale): " + STAGES[stage - 1][1])
        else:
            self.evidence_path.set_path("No workspace selected")
            self.evidence_open_button.setEnabled(False)
        self.show_saved_evidence()

    def show_saved_evidence(self):
        value = self.evidence_files.currentData()
        if value is None:
            self._evidence_pixmap = None
            self.evidence_image.clear()
            self.evidence_image.setText("This stage has not produced a saved preview yet.")
            if self.evidence_stage.currentIndex() == 0:
                self.show_source_preview()
            return
        if self.project is None:
            raise ValueError("No data workspace is active.")
        path = (self.project.root / value).resolve()
        if not path.is_relative_to(self.project.root.resolve()):
            raise ValueError("Preview path is outside the data workspace.")
        pixmap = QtGui.QPixmap(str(path))
        if pixmap.isNull():
            raise FileNotFoundError(f"Saved stage preview could not be opened: {path}")
        self._evidence_pixmap = pixmap
        self._scale_evidence()

    def open_stage_outputs(self):
        path = Path(self.evidence_path.path)
        if not path.is_dir():
            raise FileNotFoundError("This stage has not saved an output directory yet.")
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
            raise RuntimeError(f"Could not open the stage output folder: {path}")

    def review_evidence(self):
        key = self.current_key
        self.evidence_stage.setCurrentIndex(2 if self._candidate_stage() == "stage3" else 4)
        self.refresh_evidence()
        if key is not None:
            label = f"{key[0]} B{key[1]:02d}"
            for index in range(self.evidence_files.count()):
                if self.evidence_files.itemText(index).startswith(label + " |"):
                    self.evidence_files.setCurrentIndex(index)
                    break
        self.tabs.setCurrentIndex(0)

    def adjust_evidence_stage(self):
        stage = self.evidence_stage.currentIndex() + 1
        if stage <= 2:
            self._progress("Source/calibration changes require a new preparation attempt. "
                           "Inspect paired-lobe outputs; edit focus/acceptance in Initial candidate review.")
        elif stage <= 4:
            self.review_stage.setCurrentIndex(self.review_stage.findData("stage3"))
            self.tabs.setCurrentIndex(1)
        elif stage == 5:
            self.review_stage.setCurrentIndex(self.review_stage.findData("final"))
            self.tabs.setCurrentIndex(1)
        else:
            self.tabs.setCurrentIndex(2)

    def continue_following_steps(self):
        stage = self.evidence_stage.currentIndex() + 1
        if stage <= 2:
            return self.run_full_pipeline()
        project = self.require_project()
        if self._review_is_dirty():
            raise ValueError("Save the current review preview before continuing downstream.")
        if stage >= 5 and not project.final_is_current:
            raise ValueError("The correction is missing or stale. Continue from step 3 or 4 first.")
        if stage <= 4 and project.final_is_current:
            answer = QtWidgets.QMessageBox.question(
                self, "Recompute correction from saved initial reviews?",
                "A new consensus/z-correction run will be created. Previous final review overrides "
                "remain in history but are not applied to new fits. Continue through dataset export?")
            if answer != QtWidgets.QMessageBox.Yes:
                return
        percent = self.test_percent.value()
        self.log_toggle.setChecked(True)
        self.start_operation(
            lambda progress, cancel: pipeline.run_to_dataset(
                project, test_percent=percent,
                automatic_split=not project.manifest.get("split_configured", False),
                recalibrate=stage <= 4, progress=progress, cancelled=cancel),
            self._pipeline_finished)

    def reset_filters(self):
        self._loading = True
        for box in (self.fov_filter, self.decision_filter, self.source_filter,
                    self.quality_filter, self.lobe_filter, self.zfit_filter):
            box.setCurrentIndex(0)
        self.radius_min.setValue(0)
        self.radius_max.setValue(100)
        self.saturation.setValue(100)
        self.search.clear()
        self._loading = False
        self.refresh_review()

    def _new_folder(self, title):
        parent = QtWidgets.QFileDialog.getExistingDirectory(self, title + " — choose parent folder")
        if not parent:
            return None
        name, ok = QtWidgets.QInputDialog.getText(self, title, "Name of a NEW output folder:")
        if not ok:
            return None
        name = name.strip()
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Enter a single, non-empty folder name.")
        path = Path(parent) / name
        if path.exists():
            raise FileExistsError("That folder already exists. Choose a new name; nothing will be overwritten.")
        return path

    def add_tiffs(self):
        self.require_idle()
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose the source TIFF folder", str(self.source_folder or ""))
        if folder:
            self.select_source_folder(folder)

    def remove_tiffs(self):
        raise ValueError("A data workspace uses its saved TIFF folder selection. Create a new workspace for another acquisition set.")

    def prepare_tiffs(self):
        self.require_idle()
        paths = [self.tiff_list.item(i).data(QtCore.Qt.UserRole) for i in range(self.tiff_list.count())]
        if not paths:
            raise ValueError("Choose one or more multipage TIFFs first.")
        calibration = self._calibration()
        project = self.require_project()
        if not project.stage3.empty:
            raise FileExistsError("This workspace is already prepared. Create a new attempt.")
        self.start_operation(lambda progress, cancel: pipeline.prepare(
            paths, project.root, calibration, progress, cancel), self.load_project)

    def open_workspace(self):
        self.require_idle()
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Open GPP preparation workspace")
        if folder:
            self.open_workspace_path(folder)

    def open_workspace_path(self, folder):
        self.require_idle()
        folder = Path(folder).expanduser().resolve()
        if not (folder / "project.json").is_file():
            raise FileNotFoundError(f"Workspace not found: {folder}. Choose an existing folder containing project.json.")
        try:
            project = DatasetProject.open(folder)
        except FileNotFoundError as error:
            answer = QtWidgets.QMessageBox.question(
                self, "Source TIFFs moved?",
                f"{error}\n\nRelocate TIFF references into a NEW workspace, preserving this workspace?")
            if answer != QtWidgets.QMessageBox.Yes:
                return
            tiff_root = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose relocated TIFF folder")
            if not tiff_root:
                return
            destination = self._new_folder("Relocate into a new workspace")
            if destination:
                self.start_operation(lambda progress, cancel: DatasetProject.import_workspace(
                    folder, destination, tiff_root), self.load_project)
            return
        if self.source_folder is not None and project.source_folder != self.source_folder:
            raise ValueError("This workspace belongs to a different TIFF folder. Choose its source TIFF folder first.")
        self.load_project(project)

    def start_operation(self, operation, success):
        if self.worker is not None:
            raise RuntimeError("A preparation / export operation is already running.")
        worker = Worker(operation, self)
        self.worker = worker
        self.cancel_button.setEnabled(True)
        self.tabs.setEnabled(False)
        self.workspace_bar.setEnabled(False)
        self.source_bar.setEnabled(False)
        worker.progress.connect(self._progress)
        worker.succeeded.connect(lambda result: self.guard(lambda: success(result)))
        worker.failed.connect(self._operation_failed)
        worker.finished.connect(self._operation_finished)
        self._progress("Working… cancellation is cooperative at safe checkpoints.")
        worker.start()

    def _progress(self, text):
        text = text.replace("Stage 3", "Initial candidate review").replace("z-fix", "z correction")
        self.progress_label.setText(text)
        self.log.appendPlainText(text)

    def _operation_failed(self, text):
        if self.project is not None and (self.project.root / "project.json").is_file():
            try:
                self.load_project(DatasetProject.open(self.project.root))
                if not self.project.stage3.empty:
                    self.review_stage.setCurrentIndex(self.review_stage.findData("spatial"))
            except (OSError, ValueError, KeyError) as error:
                self._progress(f"Could not reload preserved workspace: {error}")
        self._progress(f"Operation did not complete: {text}")
        QtWidgets.QMessageBox.warning(self, "Operation did not complete", text)

    def cancel_operation(self):
        if self.worker:
            self.worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self._progress("Cancellation requested; waiting for the current numerical step to finish.")

    def _operation_finished(self):
        self.tabs.setEnabled(True)
        self.workspace_bar.setEnabled(True)
        self.source_bar.setEnabled(True)
        self.cancel_button.setEnabled(False)
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        self.refresh_state()
        self.refresh_evidence()

    def load_project(self, project):
        self.project = project
        self.cache.close()
        source = getattr(project, "source_folder", None)
        if source is not None:
            self.source_folder = source
            self.source_label.set_path(source)
            self._list_source_tiffs(project.source_paths)
        self.current_key = None
        self.current_row = None
        self.checked_keys.clear()
        self.z_step.setValue(project.calibration.z_step_nm)
        self.pixel_size.setValue(project.calibration.pixel_size_nm)
        self.test_percent.setValue(round(getattr(project, "manifest", {}).get(
            "requested_test_percent", getattr(project, "manifest", {}).get("automatic_test_percent", 10))))
        self._loading = True
        self.fov_filter.clear()
        self.fov_filter.addItem("All fields", "all")
        for field in sorted(project.stage3["base_name"].unique(), key=natural_key) if not project.stage3.empty else []:
            self.fov_filter.addItem(field, field)
        self.review_stage.setCurrentIndex(1 if project.final_is_current else 0)
        self._loading = False
        self.reset_filters()
        self.refresh_state()
        self.tabs.setCurrentIndex(0 if project.stage3.empty else 1)
        self.workspace_label.set_path(project.root)
        manifest = getattr(project, "manifest", {})
        self.dataset_path.setText(str(project.root / manifest["latest_gt_dataset"])
                                  if manifest.get("latest_gt_dataset") else "")
        self._remember_workspace()
        self.refresh_evidence()

    def refresh_state(self):
        if self.project is None:
            self.state_label.setText("Start here: choose a TIFF folder → choose/create its data workspace → Run full pipeline.")
        elif self.project.stage3.empty:
            self.state_label.setText("Data workspace selected. Set acquisition calibration as needed, then Run full pipeline. Intermediate review remains optional.")
        else:
            current = self.project.final_is_current
            status = ("Correction current · Inspect the final spatial/PSF review; saved edits can continue through a new dataset export."
                      if current else "Correction missing or stale · Next: save initial reviews, then run reviewed consensus & z correction.")
            self.state_label.setText(
                f"{len(self.project.stage3)} candidates · {self.project.stage3['base_name'].nunique()} fields · "
                f"z step {self.project.calibration.z_step_nm:g} nm/frame · "
                f"pixel size {self.project.calibration.pixel_size_nm:g} nm/pixel\n{status}")
            self._refresh_split_table()
        self._update_controls()

    def stage(self):
        return self.review_stage.currentData()

    def _candidate_stage(self):
        if self.stage() == "spatial":
            return "final" if self.current_row is not None and true_value(
                self.current_row.get("has_final_review", False)) else "stage3"
        return self.stage()

    def edit_spatial_candidate(self):
        if self.current_key is None:
            raise ValueError("Select an object in the final spatial overview first.")
        key, stage = self.current_key, self._candidate_stage()
        self.review_stage.setCurrentIndex(self.review_stage.findData(stage))
        self.select_key(*key)

    def _refresh_split_table(self):
        rows = self.project.rows("stage3")
        if rows.empty:
            self.split_table.setRowCount(0)
            self.split_field.clear()
            return
        final = self.project.rows("final") if self.project.final_is_current else pd.DataFrame()
        selected = self.split_field.currentText()
        self._loading_split = True
        self.split_field.clear()
        fields = sorted(rows["base_name"].unique(), key=natural_key)
        self.split_field.addItems(fields)
        self.split_table.setRowCount(len(fields))
        for index, field in enumerate(fields):
            subset = rows[rows["base_name"] == field]
            accepted = "—"
            if not final.empty:
                eligible = final.get("gt_eligible", pd.Series(False, index=final.index)).map(true_value)
                accepted = str(int((eligible & (final["base_name"] == field)).sum()))
            values = (field, str(len(subset)), accepted, subset.iloc[0]["dataset_split"].title())
            for column, value in enumerate(values):
                self.split_table.setItem(index, column, QtWidgets.QTableWidgetItem(value))
        self.split_field.setCurrentIndex(max(0, self.split_field.findText(selected)))
        self._loading_split = False
        self._split_field_changed()

    def _split_field_changed(self):
        if getattr(self, "_loading_split", False) or self.project is None:
            return
        field = self.split_field.currentText()
        rows = self.project.rows("stage3")
        subset = rows[rows["base_name"] == field]
        if subset.empty:
            return
        self.split.setCurrentIndex(self.split.findData(subset.iloc[0]["dataset_split"]))
        self._loading_split = True
        self.split_table.selectRow(self.split_field.currentIndex())
        self._loading_split = False

    def _select_split_row(self):
        if getattr(self, "_loading_split", False):
            return
        index = self.split_table.currentRow()
        if index >= 0:
            self.split_field.setCurrentText(self.split_table.item(index, 0).text())

    def refresh_review(self):
        if self._loading or self.project is None:
            return
        overview = self.stage() == "spatial"
        for bar in (self.selection_bar, self.review_edit_bar, self.review_detail_bar):
            bar.setVisible(not overview)
        rows = self.project.rows(self.stage())
        if rows.empty:
            self.table.setRowCount(0)
            self.filtered = pd.DataFrame()
            self.current_key = None
            self.current_row = None
            self.candidate_label.setText("No final candidate selected.")
            self.field_canvas.clear_message("Final labels are not available.\nSave initial reviews, then run reviewed consensus & z correction.")
            self.strip.figure.clear()
            self.strip.draw_idle()
            self.review_hint.setText("5 · Final review is not available yet. Return to Initial candidate review and run step 4.")
            self._update_controls()
            return
        decision, source = self.decision_filter.currentData(), self.source_filter.currentData()
        self.filtered = filter_candidates(
            rows, decisions=("accept", "reject", "needs_review") if decision == "all" else (decision,),
            sources=("human", "automatic") if source == "all" else (source,),
            fov=self.fov_filter.currentData(), radius_min=self.radius_min.value(),
            radius_max=self.radius_max.value(), saturation_max=self.saturation.value(),
            search=self.search.text(), auto_quality=self.quality_filter.currentData(),
            lobe_mode=self.lobe_filter.currentData(), zfit_mode=self.zfit_filter.currentData())
        current = self.project.final_is_current
        self.review_hint.setText(
            ("3 · Inspect focus, choose a decision and save. Only accepted candidates continue to step 4."
             if self.stage() == "stage3" else
             "Final spatial / PSF overview: all candidates, including objects excluded before correction. Use Edit selected review to adjust."
             if self.stage() == "spatial" else
             "5 · Inspect corrected focus and warnings, save final decisions, then go to Split & export."
             if current else
             "Final correction is stale: inspect only. Return to Initial candidate review and rerun step 4.")
            + f"  Showing {len(self.filtered)} of {len(rows)} candidates.")
        self._loading = True
        self.table.setRowCount(len(self.filtered))
        target = 0
        for index, row in enumerate(self.filtered.to_dict("records")):
            key = (row["base_name"], int(row["candidate_id"]))
            if key == self.current_key:
                target = index
            item = QtWidgets.QTableWidgetItem()
            item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsUserCheckable)
            item.setData(QtCore.Qt.UserRole, key)
            item.setCheckState(QtCore.Qt.Checked if key in self.checked_keys else QtCore.Qt.Unchecked)
            self.table.setItem(index, 0, item)
            values = [key[0], f"B{key[1]:02d}", DECISION_NAMES[row["effective_decision"]],
                      f"{row['display_focus_index'] + 1:.2f}", row["decision_source"].title(), row["dataset_split"].title()]
            for column, value in enumerate(values, 1):
                cell = QtWidgets.QTableWidgetItem(str(value))
                if column == 3:
                    cell.setForeground(QtGui.QColor(COLORS[row["effective_decision"]]))
                self.table.setItem(index, column, cell)
        self._loading = False
        if len(self.filtered):
            self.table.selectRow(target)
            self.select_table_row()
        else:
            self.current_key = None
            self.current_row = None
            self.field_canvas.clear_message("No candidates match the current filters.")
            self.candidate_label.setText("No candidate selected.")
            self.strip.figure.clear()
            self.strip.draw_idle()
        self._update_controls()

    def select_table_row(self):
        if self._loading or self.table.currentRow() < 0 or self.filtered.empty:
            return
        row = self.filtered.iloc[self.table.currentRow()].to_dict()
        self.current_row = row
        self.current_key = (row["base_name"], int(row["candidate_id"]))
        self._loading = True
        self.focus.setRange(1, int(row["num_frames"]))
        self.focus.setValue(row["display_focus_index"] + 1)
        self.focus_slider.setRange(1, int(row["num_frames"]))
        self.focus_slider.setValue(int(round(row["display_focus_index"] + 1)))
        self.decision.setCurrentIndex(self.decision.findData(row["effective_decision"]))
        prefix = "stage3" if self._candidate_stage() == "stage3" else "human"
        note = row.get(prefix + "_note", "")
        self.note.setText("" if pd.isna(note) else str(note))
        self._loading = False
        self.candidate_label.setText(f"{row['base_name']} B{row['candidate_id']:02d}")
        subset = self.filtered[self.filtered["base_name"] == row["base_name"]]
        self.field_canvas.show_rows(subset, self.current_key)
        self.preview_focus()
        self._review_edit_changed()
        self._update_controls()

    def _evidence_text(self):
        row = self.current_row
        def number(name, digits=3):
            return f"{float(row[name]):.{digits}f}" if finite(row.get(name)) else "n/a"
        reasons = row.get("zfit_failure_reasons", "")
        reasons = "none" if pd.isna(reasons) or not str(reasons).strip() else str(reasons).strip()
        return (
            f"{row['base_name']} B{int(row['candidate_id']):02d}\n"
            f"Automatic evidence: {row.get('auto_quality_status', 'n/a')} · {row.get('lobe_status', 'n/a')} · "
            f"track points {row.get('track_points', 'n/a')} · lobe balance {number('median_lobe_balance')} · "
            f"midpoint p90 {number('midpoint_residual_p90_px', 2)} px\n"
            f"Local z-fit: corr {number('zfit_local_median_corr')} · median / p90 "
            f"{number('zfit_local_median_abs_error_nm', 0)} / {number('zfit_local_p90_abs_error_nm', 0)} nm · "
            f"applied shift {number('zfit_applied_shift_nm', 0)} nm · "
            f"reasons {reasons}")

    def _review_is_dirty(self):
        if self.current_row is None:
            return False
        prefix = "stage3" if self._candidate_stage() == "stage3" else "human"
        original_note = self.current_row.get(prefix + "_note", "")
        original_note = "" if pd.isna(original_note) else str(original_note)
        return (abs(self.focus.value() - 1 - self.current_row["display_focus_index"]) > 1e-8
                or self.decision.currentData() != self.current_row["effective_decision"]
                or self.note.text() != original_note)

    def _review_edit_changed(self):
        if self._loading or self.current_row is None:
            return
        self.metrics.setText("Unsaved preview — Save review or Save + next."
                             if self._review_is_dirty() else "Saved focus/decision · Automatic evidence (i)")

    def select_key(self, fov, candidate_id):
        for index in range(self.table.rowCount()):
            if self.table.item(index, 0).data(QtCore.Qt.UserRole) == (fov, candidate_id):
                self.table.selectRow(index)
                return

    def _slider_changed(self, value):
        if not self._loading:
            self.focus.setValue(value)

    def preview_focus(self):
        if self._loading or self.current_row is None:
            return
        self._loading = True
        self.focus_slider.setValue(round(self.focus.value()))
        self._loading = False
        self.strip.show_candidate(self.current_row, self.focus.value() - 1)
        self._review_edit_changed()

    def save_review(self):
        project = self.require_project()
        if self.stage() == "spatial":
            raise ValueError("Choose Edit selected review before changing a spatial-overview decision.")
        if self.current_row is None:
            raise ValueError("Select a candidate to review.")
        project.save_review(self.current_key, self.stage(), self.decision.currentData(),
                            self.focus.value() - 1, self.note.text(), getpass.getuser())
        self.refresh_state()
        self.refresh_review()
        self.statusBar().showMessage("Review saved with immutable history. Initial focus/decision edits invalidate final correction.", 7000)

    def save_next(self):
        old_index = self.table.currentRow()
        following = [self.table.item(index, 0).data(QtCore.Qt.UserRole)
                     for index in range(old_index + 1, self.table.rowCount())]
        self.save_review()
        visible = {self.table.item(index, 0).data(QtCore.Qt.UserRole): index
                   for index in range(self.table.rowCount())}
        for key in following:
            if key in visible:
                self.table.selectRow(visible[key])
                return

    def restore_initial(self):
        project = self.require_project()
        if self.current_row is None:
            raise ValueError("Select a candidate first.")
        project.restore_initial_review(self.current_key, self.stage(), getpass.getuser())
        self.refresh_state()
        self.refresh_review()
        self.statusBar().showMessage(
            "Restored this run's original review (or the imported baseline). All edits remain in history.", 7000)

    def save_split(self):
        project = self.require_project()
        field = self.split_field.currentText()
        if not field:
            raise ValueError("Select a field in Split & export first.")
        project.set_split(field, self.split.currentData())
        self.refresh_state()
        self.refresh_review()
        self.refresh_export_preview()
        self.statusBar().showMessage(f"{field}: all candidates assigned to {self.split.currentText()}.", 7000)

    def _check_changed(self, item):
        if self._loading or item.column() != 0:
            return
        key = item.data(QtCore.Qt.UserRole)
        if item.checkState() == QtCore.Qt.Checked:
            self.checked_keys.add(key)
        else:
            self.checked_keys.discard(key)
        self._update_controls()

    def check_visible(self):
        if self.filtered.empty:
            return
        self.checked_keys.update(zip(self.filtered["base_name"], self.filtered["candidate_id"].astype(int)))
        self.refresh_review()

    def clear_checked(self):
        self.checked_keys.clear()
        self.refresh_review()

    def run_calibration(self):
        project = self.require_project()
        if self._review_is_dirty():
            raise ValueError("Save the current review preview before running z correction.")
        answer = QtWidgets.QMessageBox.question(
            self, "Run reviewed consensus & z correction?",
            "Build a NEW run from saved accepted initial-review candidates.\n"
            "Rejected and pending candidates will not contribute.\n"
            "Previous final review stays in history, but final overrides must be reviewed again after recomputation.")
        if answer == QtWidgets.QMessageBox.Yes:
            self.start_operation(lambda progress, cancel: pipeline.calibrate(project, progress, cancel),
                                 self._calibration_finished)

    def _calibration_finished(self, project):
        self.load_project(project)
        self.review_stage.setCurrentIndex(1)
        self._progress("Z correction finished. Inspect Final label review and save any human corrections.")

    def run_full_pipeline(self):
        project = self.require_project()
        calibration = self._calibration()
        percent = self.test_percent.value()
        if not project.stage3.empty:
            answer = QtWidgets.QMessageBox.question(
                self, "Start a new full preparation attempt?",
                "A new timestamped data workspace will be created beside this one. "
                "Existing outputs and reviews stay unchanged. Start again from the source TIFF folder?")
            if answer != QtWidgets.QMessageBox.Yes:
                return
            project = self.create_data_workspace(project.root.parent)
        project.manifest["requested_test_percent"] = percent
        project._write_manifest()
        self.log_toggle.setChecked(True)
        self.start_operation(
            lambda progress, cancel: pipeline.run_full_pipeline(
                project, calibration, test_percent=percent, progress=progress, cancelled=cancel),
            self._pipeline_finished)

    def continue_pipeline(self):
        project = self.require_project()
        if self._review_is_dirty():
            raise ValueError("Save the current review preview before continuing downstream.")
        if project.stage3.empty:
            raise ValueError("Run the full pipeline or prepare candidates first.")
        self.log_toggle.setChecked(True)
        percent = self.test_percent.value()
        self.start_operation(
            lambda progress, cancel: pipeline.run_to_dataset(
                project, test_percent=percent,
                automatic_split=not project.manifest.get("split_configured", False),
                progress=progress, cancelled=cancel), self._pipeline_finished)

    def _pipeline_finished(self, result):
        self.load_project(result["project"])
        self.review_stage.setCurrentIndex(self.review_stage.findData("spatial"))
        self.tabs.setCurrentIndex(1)
        self.export_summary.setPlainText(
            f"GT dataset ready: {result['export']['root']}\n"
            f"Train: {result['export']['train_samples']} samples; "
            f"test: {result['export']['test_samples']} samples.\n"
            "Inspect the final spatial map and PSF strip. To change a decision, "
            "choose Edit selected review, save, then Continue from saved reviews.")
        self._progress(f"Pipeline complete. Final spatial / PSF review is open. "
                       f"FineLocNet GT folder: {result['export']['root']}")

    def _export_keys(self):
        return self.checked_keys.copy() if self.export_selection.currentIndex() == 1 else None

    def refresh_export_preview(self):
        if self.project is None:
            self.export_summary.setPlainText("No workspace open. Choose TIFFs and prepare candidates, or choose/open a saved workspace.")
            return
        try:
            summary = export_preview(self.project, self._export_keys(), dataset=False)
            text = f"Export scope: {self.export_selection.currentText()}\n\n"
            for split in ("train", "test"):
                counts = summary[split]
                text += (f"{split.title()}: {counts['fields']} field{'s' if counts['fields'] != 1 else ''} · "
                         f"{counts['beads']} primary candidate{'s' if counts['beads'] != 1 else ''} · "
                         f"{counts['samples']} labelled frame crops\n")
            text += (f"\nAccepted primary candidates: {summary['accepted_beads']}\n"
                     f"Accepted label contributor pool (selected fields): {summary['label_contributor_beads']}\n"
                     "Neighbor labels are retained where they fall inside each crop.\n"
                     f"Checked primary candidates: {len(self.checked_keys)}\n\n")
            if self.project.rows("final")["decision_source"].eq("automatic").any():
                text += "Automatic decisions remain: inspect final warnings; acceptance is not proof of a human review.\n"
            if not summary["train"]["beads"] or not summary["test"]["beads"]:
                text += "Not ready for dataset export: assign selected accepted labels to BOTH whole-field splits.\nTables-only export is available."
            else:
                text += "Ready to export saved labels into a NEW dataset folder."
            if self._review_is_dirty():
                text += "\nUnsaved review preview is not included. Return to Review & correct and save it first."
            latest = next((record for record in reversed(self.project.manifest.get("exports", []))
                           if record["kind"] == "gt_dataset"), None)
            if latest is not None and latest["revision"] != self.project.manifest["revision"]:
                text += "\nThe last dataset predates saved changes. Continue from saved reviews or create a new GT dataset."
            self.export_summary.setPlainText(text)
            self.export_dataset_button.setEnabled(bool(summary["train"]["beads"] and summary["test"]["beads"]))
            self.export_gt_button.setEnabled(True)
        except Exception as error:
            text = (f"Candidate table is missing export column {error}."
                    if isinstance(error, KeyError) else
                    str(error).replace("Final GT", "Final labels").replace("z-fix", "z correction"))
            self.export_summary.setPlainText(f"Not ready to export: {text}\n\n"
                                            "Save initial reviews, run reviewed consensus & z correction, then inspect final labels.\n"
                                            "For a subset, select accepted primary crops in Review & correct.")
            self.export_dataset_button.setEnabled(False)
            self.export_gt_button.setEnabled(False)

    def _tab_changed(self, index):
        if index == 2:
            if self.project is not None:
                self._refresh_split_table()
            self.refresh_export_preview()

    def export_gt_action(self):
        project = self.require_project()
        if self._review_is_dirty():
            raise ValueError("Save the current review preview before exporting saved labels.")
        keys = self._export_keys()
        export_preview(project, keys, dataset=False)
        destination = project.output_directory("reviewed_gt")
        self.start_operation(lambda progress, cancel: export_gt(project, destination, keys), self._export_finished)

    def export_dataset_action(self):
        project = self.require_project()
        if self._review_is_dirty():
            raise ValueError("Save the current review preview before exporting saved labels.")
        keys = self._export_keys()
        summary = export_preview(project, keys)
        answer = QtWidgets.QMessageBox.question(
            self, "Export labelled dataset for FineLocNet Training?",
            f"Write {summary['train']['samples']} train and {summary['test']['samples']} test samples.\n"
            "clean/I0 and noise/g will be IDENTICAL measured z-score crops, as in the original GT exporter.\n"
            "No simulated noise or clean target is inferred. Continue?")
        if answer != QtWidgets.QMessageBox.Yes:
            return
        destination = project.output_directory("gt_dataset")
        self.start_operation(lambda progress, cancel: export_dataset(
            project, destination, keys, progress, cancel), self._export_finished)

    def _export_finished(self, result):
        self.project.record_export(result)
        if "train_samples" in result:
            self.dataset_path.setText(result["root"])
        self.refresh_evidence()
        self._progress(f"Export complete: {result['root']}")
        dataset = "train_samples" in result
        text = f"Saved to:\n{result['root']}"
        if dataset:
            text += (f"\n\nTrain: {result['train_samples']} samples · Test: {result['test_samples']} samples\n"
                     "Next: select this root (data_train/ + data_test/) in FineLocNet Training.")
        else:
            text += "\n\nReview tables only; no MAT training dataset was created."
        self.export_summary.setPlainText(text)
        QtWidgets.QMessageBox.information(self, "Export complete", text)

    def copy_dataset_path(self):
        if not self.dataset_path.text():
            raise ValueError("Create a GT dataset before copying its folder.")
        QtWidgets.QApplication.clipboard().setText(self.dataset_path.text())
        self.statusBar().showMessage("GT folder path copied for FineLocNet Training.", 5000)

    def show_guide(self):
        path = Path(__file__).resolve().parent / "README.md"
        if not path.is_file():
            self.show_help("workflow")
            self.statusBar().showMessage("Full guide file is missing; the built-in workflow help is available.", 7000)
        elif not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
            QtWidgets.QMessageBox.information(self, "Guide", f"Open the app guide:\n{path}")

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.cancel_operation()
            self.statusBar().showMessage("Wait for cancellation at a safe checkpoint, then close.")
            event.ignore()
            return
        self.cache.close()
        super().closeEvent(event)


def main(argv=None):
    from .launcher import main as launch
    return launch(argv)
