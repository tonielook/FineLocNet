"""Eight-stage desktop workflow with deferred, cancellable data loading."""

import getpass
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtGui, QtWidgets
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, Rectangle

from . import diagnostics, stages
from .app import COLORS, DECISION_NAMES, DatasetPreparationsWindow, Worker
from .calibration import PSF_AGGREGATION_LABELS, psf_method_label
from .export import export_preview
from .images import true_value
from .project import DatasetProject
from .view_data import ViewReader, snapshot

PANEL_TITLES = (
    ("Full FOV", "Detected ROIs"), ("Source ROI", "Lobes and focus"),
    ("FOV and initial ROIs", "Initial decisions"), ("All PSF candidates", "Empirical PSF and agreement"),
    ("FOV and initial ROIs", "Z-fit overview / FOV reports"),
    ("FOV and corrected ROIs", "Final decisions"),
    ("All-FOV overlay", "DNA list and frames"),
    ("Train/test allocation", "Complete MAT dataset"),
)


class PlotCanvas(FigureCanvasQTAgg):
    candidateSelected = QtCore.pyqtSignal(str, int)

    def __init__(self):
        self.figure = Figure(figsize=(6, 5), facecolor="#f5f7f8")
        super().__init__(self.figure)
        self.setMinimumSize(150, 140)
        self.picks = {}
        self.mpl_connect("pick_event", self._pick)

    def _pick(self, event):
        key = self.picks.get(event.artist)
        if key:
            self.candidateSelected.emit(*key)

    def message(self, text):
        self.figure.clear()
        self.picks = {}
        self.figure.text(.5, .5, text, ha="center", va="center", wrap=True)
        self.draw_idle()

    clear_message = message

    def fov(self, image, rows, key, title, *, boxes=True):
        if image is None:
            self.message("No saved input available. Run the preceding stage first.")
            return
        self.figure.clear()
        self.picks = {}
        axis = self.figure.add_subplot()
        low, high = np.percentile(image, (1, 99.5))
        axis.imshow(image, cmap="gray", vmin=low, vmax=high)
        if boxes:
            for row in rows.to_dict("records"):
                identity = (str(row["base_name"]), int(row["candidate_id"]))
                color = "#d9a019" if identity == key else COLORS.get(
                    row.get("effective_decision", row.get("stage3_decision", "accept")), "#52768b")
                if not true_value(row.get("stage1_passed", True)):
                    color = COLORS["reject"]
                patch = Rectangle((row["x"] - 30, row["y"] - 30), 60, 60,
                                  fill=False, edgecolor=color, picker=True)
                axis.add_patch(patch)
                self.picks[patch] = identity
                axis.text(row["x"] + 31, row["y"], f"B{identity[1]:02d}", color=color, fontsize=8)
        axis.set(title=title, xlabel="x (source pixels)", ylabel="y (source pixels)")
        self.figure.subplots_adjust(left=.14, right=.97, bottom=.14, top=.91)
        self.draw_idle()

    def panels(self, panels):
        self.figure.clear()
        self.picks = {}
        if not panels:
            self.message("Select a DNA to inspect its frames.")
            return
        for index, (image, title, middle, x, y) in enumerate(panels, 1):
            axis = self.figure.add_subplot(1, len(panels), index)
            axis.imshow(image, cmap="gray", vmin=0, vmax=1)
            axis.plot(x, y, "+", color="#6eb6df", markersize=5)
            axis.set_title("MIDDLE\n" + title.split("\n")[-1] if middle else title, fontsize=8)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("#e3a21a" if middle else "#f5f7f8")
                spine.set_linewidth(2 if middle else .5)
        self.figure.subplots_adjust(left=.01, right=.99, bottom=.03, top=.79, wspace=.06)
        self.draw_idle()

    def psf(self, consensus, kind, *, agreement=None, selected=None, depth_nm=0.):
        self.figure.clear()
        self.figure.set_layout_engine(None)
        if kind == "agreement":
            diagnostics.depth_agreement_axis(
                self.figure.add_subplot(), agreement if agreement is not None else pd.DataFrame(),
                (consensus or {}).get("validation", {}).get("per_depth_correlation_minimum", .75),
                selected, depth_nm)
            self.figure.set_layout_engine("tight", pad=.7)
            self.draw_idle()
            return
        if not consensus or not consensus.get("spline"):
            self.message("Combined PSF reference unavailable. Inspect the validation below.")
            return
        spline = consensus["spline"]
        z, usable, limits = diagnostics.psf_display_interval(spline)
        if not usable.size:
            self.message("No supported reference planes within ±2000 nm.")
            return
        if kind == "support":
            axis = self.figure.add_subplot()
            axis.plot(z[usable], np.asarray(spline["support_counts"])[usable], ".-")
            title = (f"{psf_method_label(spline['aggregation'])} · same reference inputs at every depth"
                     if "aggregation" in spline else "Shared depth coverage, not brightness")
            axis.set(xlim=limits, ylim=(0, None), xlabel="Depth from aligned middle (nm)",
                     ylabel="Contributing ROIs (count)", title=title)
            axis.axvline(depth_nm, color="#0072B2", linewidth=.7)
            self.figure.set_layout_engine("tight", pad=.6)
        else:
            volume = spline["psf_volume"]
            indices = usable[np.rint(np.linspace(0, len(usable) - 1, 5)).astype(int)]
            current = usable[np.argmin(np.abs(z[usable] - depth_nm))]
            indices[np.argmin(np.abs(z[indices] - depth_nm))] = current
            indices.sort()
            for panel, index in enumerate(indices, 1):
                axis = self.figure.add_subplot(1, 5, panel)
                axis.imshow(volume[index], cmap="gray", vmin=0, vmax=float(volume.max()))
                axis.set_title(f"{z[index]:g} nm", fontsize=9,
                               color="#0072B2" if index == current else "black")
                axis.set_axis_off()
            self.figure.subplots_adjust(left=.02, right=.98, bottom=.02, top=.9, wspace=.1)
            method = psf_method_label(spline.get("aggregation", "historical median"))
            self.figure.suptitle(
                f"Empirical PSF · {method} · {limits[0]:g} to {limits[1]:g} nm", fontsize=10)
        self.draw_idle()

    def overlay(self, entries, key):
        self.figure.clear()
        self.picks = {}
        axis = self.figure.add_subplot()
        if not entries:
            axis.text(.5, .5, "No DNA match this filter.", ha="center", transform=axis.transAxes)
        for row, thumbnail in entries:
            identity = (str(row["base_name"]), int(row["candidate_id"]))
            decision = row["effective_decision"]
            if decision == "accept" and not true_value(row.get("has_final_review")):
                decision = "needs_review"
            artist = AnnotationBbox(
                OffsetImage(thumbnail, cmap="gray", zoom=.5),
                (row["field_x"], row["field_y"]), frameon=True, pad=.04,
                bboxprops={"edgecolor": "#e3a21a" if identity == key else COLORS[decision],
                           "linewidth": 2 if identity == key else 1})
            artist.set_picker(True)
            artist.set_in_layout(False)
            axis.add_artist(artist)
            self.picks[artist] = identity
        for fraction in (.25, .5, .75, 1):
            axis.add_patch(Circle((0, 0), fraction * np.sqrt(2), fill=False,
                                  linestyle=":", linewidth=.6, color="#bdc7cc"))
        axis.axhline(0, color="#bdc7cc", linewidth=.6)
        axis.axvline(0, color="#bdc7cc", linewidth=.6)
        axis.set(xlim=(-1.08, 1.08), ylim=(1.08, -1.08), aspect="equal",
                 xlabel="Normalized field x (−1 to +1)", ylabel="Normalized field y (−1 to +1)",
                 title=f"Middle-frame PSF overlay · {len(entries)} DNA")
        self.figure.subplots_adjust(left=.14, right=.98, bottom=.13, top=.9)
        self.draw_idle()


class ThumbnailGallery(QtWidgets.QListWidget):
    candidateSelected = QtCore.pyqtSignal(str, int)

    def __init__(self):
        super().__init__()
        self.setViewMode(QtWidgets.QListView.IconMode)
        self.setResizeMode(QtWidgets.QListView.Adjust)
        self.setMovement(QtWidgets.QListView.Static)
        self.setIconSize(QtCore.QSize(96, 96))
        self.setGridSize(QtCore.QSize(150, 174))
        self.setWordWrap(True)
        self.itemClicked.connect(lambda item: self.candidateSelected.emit(*item.data(QtCore.Qt.UserRole)))

    def display(self, entries, metadata=None, selected=None):
        self.clear()
        for image, text, key in entries:
            if image is None:
                icon = self.style().standardIcon(QtWidgets.QStyle.SP_MessageBoxWarning)
            else:
                pixels = np.ascontiguousarray(np.clip(image * 255, 0, 255).astype(np.uint8))
                height, width = pixels.shape
                qimage = QtGui.QImage(pixels.data, width, height, pixels.strides[0],
                                     QtGui.QImage.Format_Grayscale8).copy()
                pixmap = QtGui.QPixmap.fromImage(qimage).scaled(
                    self.iconSize(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
                icon = QtGui.QIcon(pixmap)
            item = QtWidgets.QListWidgetItem(icon, text)
            item.setData(QtCore.Qt.UserRole, key)
            info = (metadata or {}).get(key, {})
            item.setToolTip(text + "\n" + info.get("reason", ""))
            colors = {"inlier": "#238866", "outlier": "#b34c43", "ineligible": "#777777", "pending": "#8a6c28"}
            if info.get("state") in colors:
                item.setForeground(QtGui.QColor(colors[info["state"]]))
            font = item.font()
            font.setPointSize(9)
            if true_value(info.get("consensus_medoid")):
                font.setBold(True)
            item.setFont(font)
            self.addItem(item)
            if key == selected:
                self.setCurrentItem(item)


class ReportImage(QtWidgets.QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setMinimumSize(150, 140)
        self.image = QtWidgets.QLabel()
        self.image.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignHCenter)
        self.image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.setWidget(self.image)
        self.original = QtGui.QPixmap()

    def display(self, data):
        image = QtGui.QPixmap()
        if not image.loadFromData(data):
            raise ValueError("The z-fit overview or FOV report could not be decoded.")
        self.original = image
        self._scale()
        self.verticalScrollBar().setValue(0)

    def clear(self):
        self.original = QtGui.QPixmap()
        self.image.clear()
        self.image.setFixedHeight(0)

    def _scale(self):
        if not self.original.isNull():
            image = self.original.scaledToWidth(max(1, self.viewport().width() - 2),
                                                QtCore.Qt.SmoothTransformation)
            self.image.setPixmap(image)
            self.image.setFixedHeight(image.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "original"):
            self._scale()


class StageWindow(DatasetPreparationsWindow):
    def __init__(self, project=None, settings=None, *, restore=True):
        self._stage_ready = False
        self._restore_enabled = False
        self._view_worker = None
        self._view_generation = 0
        self._pending_view = None
        self._view_results = OrderedDict()
        self._view_reader = ViewReader()
        self._statuses = {stage: "Not run" for stage in range(1, 9)}
        self._preview_project = None
        self._preview_stage = None
        self._preview_directories = []
        self._parameter_drafts = set()
        self._closing = False
        self._last_payload = None
        self._edit_identity = None
        self._display_stage = None
        super().__init__(None, settings=settings)
        self._restore_enabled = True
        if project is not None:
            self.load_project(project)
        elif restore:
            QtCore.QTimer.singleShot(0, self._restore_selection)

    def _restore_selection(self):
        if self._restore_enabled:
            super()._restore_selection()

    def _build_ui(self):
        super()._build_ui()
        root = self.centralWidget().layout()
        while root.count() > 3:
            item = root.takeAt(3)
            if item.widget() is not None:
                item.widget().hide()
            elif item.layout() is not None:
                for index in range(item.layout().count()):
                    widget = item.layout().itemAt(index).widget()
                    if widget is not None:
                        widget.hide()
        self.tabs.hide()
        self.body = QtWidgets.QSplitter()
        root.addWidget(self.body, 1)
        sidebar = QtWidgets.QWidget()
        sidebar.setMinimumWidth(180)
        sidebar.setMaximumWidth(240)
        left = QtWidgets.QVBoxLayout(sidebar)
        left.setContentsMargins(0, 0, 5, 0)
        self.selection_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        tiff_panel = QtWidgets.QWidget()
        tiff_layout = QtWidgets.QVBoxLayout(tiff_panel)
        tiff_layout.setContentsMargins(0, 0, 0, 0)
        tiff_layout.addWidget(QtWidgets.QLabel("Shared TIFF / FOV"))
        tiff_layout.addWidget(self.tiff_count)
        self.tiff_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.tiff_list.currentRowChanged.disconnect()
        self.tiff_list.currentRowChanged.connect(lambda: self.guard(self._field_changed))
        self.tiff_list.itemClicked.connect(lambda: self.guard(self._open_correction_field))
        tiff_layout.addWidget(self.tiff_list, 1)
        self.selection_splitter.addWidget(tiff_panel)
        dna_panel = QtWidgets.QWidget()
        dna_layout = QtWidgets.QVBoxLayout(dna_panel)
        dna_layout.setContentsMargins(0, 0, 0, 0)
        dna_layout.addWidget(QtWidgets.QLabel("DNA in selected FOV"))
        self.roi_choice = QtWidgets.QListWidget()
        self.roi_choice.setMinimumHeight(60)
        self.roi_choice.setUniformItemSizes(True)
        self.roi_choice.currentRowChanged.connect(lambda: self.guard(self._roi_changed))
        dna_layout.addWidget(self.roi_choice, 1)
        self.selection_splitter.addWidget(dna_panel)
        self.selection_splitter.setStretchFactor(0, 3)
        self.selection_splitter.setStretchFactor(1, 1)
        self.selection_splitter.setSizes([450, 150])
        left.addWidget(self.selection_splitter, 1)
        self.all_fovs = QtWidgets.QCheckBox("Overlay all FOVs")
        self.all_fovs.toggled.connect(lambda: self.show_source_preview())
        left.addWidget(self.all_fovs)
        self.spatial_filter = QtWidgets.QComboBox()
        for label, value in (("All DNA", "all"), ("Accepted DNA", "accept"), ("Rejected DNA", "reject")):
            self.spatial_filter.addItem(label, value)
        self.spatial_filter.setToolTip("Filter the spatial overlay, DNA lists and selected frame strip together.")
        self.spatial_filter.currentIndexChanged.connect(lambda: self.show_source_preview())
        left.addWidget(self.spatial_filter)
        self.acquisition_group = QtWidgets.QGroupBox("Acquisition calibration")
        calibration = QtWidgets.QFormLayout(self.acquisition_group)
        for name, widget in (("z step (nm)", self.z_step), ("Pixel (nm)", self.pixel_size)):
            widget.setMaximumWidth(100)
            calibration.addRow(name, widget)
        left.addWidget(self.acquisition_group)
        self.body.addWidget(sidebar)
        self.stage_tabs = QtWidgets.QTabWidget()
        self.stage_tabs.setUsesScrollButtons(True)
        self.pages, self.inputs, self.images, self.details = {}, {}, {}, {}
        self.parameters, self.parameter_help, self.preview_choices = {}, {}, {}
        self.input_layouts, self.output_layouts = {}, {}
        for stage, title in enumerate(stages.TITLES, 1):
            page = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(page)
            layout.setContentsMargins(4, 4, 4, 4)
            layout.setSpacing(4)
            description = QtWidgets.QLabel(stages.DESCRIPTIONS[stage - 1][2])
            description.setWordWrap(True)
            layout.addWidget(description)
            settings_layout = QtWidgets.QGridLayout()
            self.parameters[stage] = {}
            for index, spec in enumerate(stages.PARAMETERS[stage]):
                parameter = QtWidgets.QHBoxLayout()
                label = QtWidgets.QLabel(spec.label)
                if isinstance(spec.default, str):
                    box = QtWidgets.QComboBox()
                    for choice in spec.choices:
                        box.addItem(PSF_AGGREGATION_LABELS[choice] if spec.key == "aggregation" else choice.capitalize(), choice)
                    box.setCurrentIndex(box.findData(spec.default))
                    box.currentIndexChanged.connect(lambda value, n=stage: self._settings_changed(n))
                else:
                    if spec.minimum is None or spec.maximum is None:
                        raise ValueError(f"{spec.label} requires numeric bounds.")
                    box = QtWidgets.QSpinBox() if isinstance(spec.default, int) else QtWidgets.QDoubleSpinBox()
                    box.setRange(spec.minimum, spec.maximum)
                    box.setValue(spec.default)
                    box.setMaximumWidth(70 if stage in (1, 4) else 90)
                    if isinstance(box, QtWidgets.QDoubleSpinBox):
                        box.setDecimals(2)
                        box.setSingleStep(.05 if spec.maximum <= 1 else 1)
                    box.valueChanged.connect(lambda value, n=stage: self._settings_changed(n))
                parameter.addWidget(label)
                parameter.addWidget(box)
                info = QtWidgets.QToolButton()
                info.setText("(i)")
                text = stages.PARAMETER_HELP[spec.key]
                info.setToolTip(text)
                info.setAccessibleName("Help: " + spec.label)
                info.clicked.connect(lambda checked=False, s=spec: QtWidgets.QMessageBox.information(
                    self, s.label, stages.PARAMETER_HELP[s.key]))
                parameter.addWidget(info)
                parameter.addStretch()
                columns = 3 if stage in (1, 4) else 2
                settings_layout.addLayout(parameter, index // columns, index % columns)
                self.parameters[stage][spec.key] = box
                self.parameter_help[stage, spec.key] = info
            layout.addLayout(settings_layout)
            splitter = QtWidgets.QSplitter()
            for side, name in enumerate(stages.DESCRIPTIONS[stage - 1][:2]):
                group = QtWidgets.QGroupBox(("Input · " if side == 0 else "Output · ") + PANEL_TITLES[stage - 1][side])
                group.setToolTip(name)
                group_layout = QtWidgets.QVBoxLayout(group)
                group_layout.setContentsMargins(5, group.fontMetrics().height() + 6, 5, 5)
                if side == 0:
                    canvas = PlotCanvas()
                    canvas.candidateSelected.connect(self._select_view_key)
                    group_layout.addWidget(NavigationToolbar2QT(canvas, self))
                    group_layout.addWidget(canvas, 1)
                    self.inputs[stage] = canvas
                    self.input_layouts[stage] = group_layout
                else:
                    choices = QtWidgets.QComboBox()
                    choices.currentIndexChanged.connect(lambda value, n=stage: self._diagnostic_changed(n))
                    choices.hide()
                    group_layout.addWidget(choices)
                    image = QtWidgets.QLabel("No saved output yet.")
                    image.setAlignment(QtCore.Qt.AlignCenter)
                    image.setMinimumSize(100, 100)
                    image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
                    group_layout.addWidget(image, 1)
                    self.images[stage] = image
                    self.preview_choices[stage] = choices
                    self.output_layouts[stage] = group_layout
                splitter.addWidget(group)
            splitter.setSizes([500, 600])
            layout.addWidget(splitter, 1)
            detail = QtWidgets.QPlainTextEdit()
            detail.setReadOnly(True)
            detail.setMinimumHeight(60)
            detail.setMaximumHeight(95)
            layout.addWidget(detail)
            self.details[stage] = detail
            self.pages[stage] = page
            self.stage_tabs.addTab(page, title.replace("&", "&&"))
        self.body.addWidget(self.stage_tabs)
        self.body.setStretchFactor(1, 1)
        self.body.setSizes([210, 1220])
        self.actions = QtWidgets.QWidget()
        actions = QtWidgets.QHBoxLayout(self.actions)
        actions.setContentsMargins(0, 0, 0, 0)
        self.preview_button = self._button("Preview parameters", self.preview_parameters, actions)
        self.preview_button.setToolTip("Compute this stage with the shown parameters without replacing saved results.")
        self.saved_button = self._button("Show saved results", self.show_saved, actions)
        self.run_next_button = self._button("Run & Next", lambda: self.run_selected(False), actions)
        self.remaining_button = self._button("Run following steps", lambda: self.run_selected(True), actions)
        self.remaining_button.setToolTip("Run the current and following processing stages through stage-8 dataset output.")
        actions.addStretch()
        self.loading_label = QtWidgets.QLabel("Ready")
        self.loading_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.loading_bar = QtWidgets.QProgressBar()
        self.loading_bar.setMaximumWidth(160)
        self.loading_bar.setRange(0, 1)
        loading = QtWidgets.QHBoxLayout()
        loading.addWidget(self.loading_label, 1)
        loading.addWidget(self.loading_bar)
        root.addLayout(loading)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self.full_pipeline_button)
        self.full_pipeline_button.show()
        self.open_output_button = self._button("Open outputs", self.open_current_outputs, bottom)
        bottom.addStretch()
        bottom.addWidget(self.log_toggle)
        self.log_toggle.show()
        bottom.addWidget(self.cancel_button)
        self.cancel_button.show()
        self.cancel_button.setText("Cancel")
        root.addLayout(bottom)
        self.log_dock = QtWidgets.QDockWidget("Activity log", self)
        self.log_dock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.log.setMaximumHeight(16777215)
        self.log_dock.setWidget(self.log)
        self.log_dock.setMinimumWidth(240)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.log_dock)
        self.log_dock.hide()
        self.log_dock.visibilityChanged.connect(self.log_toggle.setChecked)
        self._build_review_panel()
        self.gallery4 = ThumbnailGallery()
        self._hide_layout_widgets(self.input_layouts[4])
        self.psf_filter = QtWidgets.QComboBox()
        for label, value in (("All inputs", "all"), ("Inliers", "inlier"),
                             ("Outliers", "outlier"), ("Excluded (coverage / crop)", "ineligible")):
            self.psf_filter.addItem(label, value)
        self.psf_filter.currentIndexChanged.connect(self._psf_view_changed)
        self.input_layouts[4].addWidget(self.psf_filter)
        depth_controls = QtWidgets.QHBoxLayout()
        self.psf_depth = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.psf_depth.setRange(-40, 40)
        self.psf_depth.setValue(0)
        self.psf_depth.setToolTip("Show every ROI at the same depth relative to its saved initial middle. Missing support is never replaced by an end frame.")
        self.psf_depth.valueChanged.connect(self._psf_view_changed)
        depth_controls.addWidget(self.psf_depth, 1)
        self.psf_depth_label = QtWidgets.QLabel("+0 f / +0 nm")
        depth_controls.addWidget(self.psf_depth_label)
        middle = QtWidgets.QPushButton("Middle")
        middle.clicked.connect(lambda: self.psf_depth.setValue(0))
        depth_controls.addWidget(middle)
        self.input_layouts[4].addLayout(depth_controls)
        self.input_layouts[4].addWidget(self.gallery4, 1)
        self.gallery4.candidateSelected.connect(self._select_view_key)
        self.inputs[5].parentWidget().hide()
        self._hide_layout_widgets(self.output_layouts[5])
        self.correction_scope = QtWidgets.QComboBox()
        self.correction_scope.addItem("All FOVs · before/after z-fit overview", "overview")
        self.correction_scope.addItem("Selected FOV · image report", "field")
        self.correction_scope.setToolTip(
            "Start with all saved DNA fits, then click any TIFF for its detailed image report.")
        self.correction_scope.currentIndexChanged.connect(lambda: self._correction_scope_changed())
        self.output_layouts[5].addWidget(self.correction_scope)
        self.correction_report = ReportImage()
        self.output_layouts[5].addWidget(self.correction_report, 1)
        self.psf_canvas = PlotCanvas()
        self._hide_layout_widgets(self.output_layouts[4])
        self.output_layouts[4].addWidget(self.preview_choices[4])
        self.preview_choices[4].addItem("Combined PSF depth slices · ±2000 nm", "slices")
        self.preview_choices[4].addItem("Contributing ROIs per depth · ±2000 nm", "support")
        self.preview_choices[4].addItem("Shape agreement at every depth", "agreement")
        self.preview_choices[4].show()
        self.psf_explanation = QtWidgets.QLabel()
        self.psf_explanation.setWordWrap(True)
        self.output_layouts[4].addWidget(self.psf_explanation)
        self.output_layouts[4].addWidget(self.psf_canvas, 1)
        self._build_dataset_panel()
        self.field_canvas = self.inputs[7]
        self._hide_layout_widgets(self.output_layouts[7])
        self.stage_tabs.currentChanged.connect(lambda: self.guard(self._stage_changed))
        self._stage_ready = True
        self._stage_changed()

    @staticmethod
    def _hide_layout_widgets(layout):
        for index in range(layout.count()):
            widget = layout.itemAt(index).widget()
            if widget is not None:
                widget.hide()

    def _build_review_panel(self):
        self.review_page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.review_page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.table.setParent(self.review_page)
        self.table.itemChanged.disconnect()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["FOV", "DNA", "Status", "Middle", "Source", "Split"])
        self.table.setMinimumHeight(140)
        self.table.setMaximumHeight(16777215)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        layout.addWidget(self.table, 1)
        self.strip = PlotCanvas()
        self.strip.setMinimumHeight(130)
        self.strip.setMaximumHeight(160)
        layout.addWidget(self.strip)
        self.review_edit_bar = QtWidgets.QWidget()
        editor = QtWidgets.QVBoxLayout(self.review_edit_bar)
        editor.setContentsMargins(0, 0, 0, 0)
        frames = QtWidgets.QHBoxLayout()
        frames.addWidget(self.candidate_label)
        self.focus.setMaximumWidth(85)
        frames.addWidget(self.focus)
        self.nudge_buttons = {}
        for delta in (-5, -1, 1, 5):
            button = self._button(f"{delta:+d}", lambda n=delta: self.focus.setValue(self.focus.value() + n), frames)
            button.setMaximumWidth(45)
            self.nudge_buttons[delta] = button
        frames.addWidget(self.focus_slider, 1)
        editor.addLayout(frames)
        decisions = QtWidgets.QHBoxLayout()
        self.decision_buttons = {}
        for value in ("accept", "reject"):
            button = QtWidgets.QPushButton(DECISION_NAMES[value])
            button.setCheckable(True)
            button.setStyleSheet(f"QPushButton:checked {{ background:{COLORS[value]}; color:white; }}")
            button.clicked.connect(lambda checked=False, decision=value: self._choose_decision(decision))
            decisions.addWidget(button)
            self.decision_buttons[value] = button
        decisions.addWidget(self.save_button)
        self.save_button.setText("Save")
        decisions.addWidget(self.save_next_button)
        self.save_next_button.setText("Save + next")
        decisions.addWidget(self.restore_button)
        self.restore_button.setText("Restore")
        editor.addLayout(decisions)
        layout.addWidget(self.review_edit_bar)
        self.review_detail_bar = QtWidgets.QWidget()
        detail = QtWidgets.QHBoxLayout(self.review_detail_bar)
        detail.setContentsMargins(0, 0, 0, 0)
        detail.addWidget(self.metrics)
        layout.addWidget(self.review_detail_bar)
        self.spatial_edit_button.setText("Edit selected DNA in stage 6")
        self.spatial_edit_button.clicked.disconnect()
        self.spatial_edit_button.clicked.connect(lambda: self.guard(self.edit_spatial_candidate))
        self.spatial_actions = QtWidgets.QWidget()
        quick = QtWidgets.QHBoxLayout(self.spatial_actions)
        quick.setContentsMargins(0, 0, 0, 0)
        self.spatial_decision_buttons = {}
        for decision in ("accept", "reject"):
            button = self._button(DECISION_NAMES[decision], lambda value=decision: self.quick_spatial_decision(value), quick)
            button.setStyleSheet(f"QPushButton {{ background:{COLORS[decision]}; color:white; }}")
            button.setToolTip("Save this decision immediately without changing the saved middle frame.")
            self.spatial_decision_buttons[decision] = button
        self.next_dataset_button = self._button("Next: dataset output", lambda: self.stage_tabs.setCurrentIndex(7), quick)
        layout.addWidget(self.spatial_actions)
        layout.addWidget(self.spatial_edit_button)
        self.note.hide()
        self.decision.hide()

    def _build_dataset_panel(self):
        self._hide_layout_widgets(self.input_layouts[8])
        self._hide_layout_widgets(self.output_layouts[8])
        self.split_table.setColumnCount(5)
        self.split_table.setHorizontalHeaderLabels(["FOV", "DNA", "Accepted", "Train", "Test"])
        self.split_table.setMinimumHeight(150)
        self.split_table.setMaximumHeight(16777215)
        self.split_table.itemSelectionChanged.disconnect()
        self.split_table.itemChanged.connect(lambda item: self.guard(lambda: self._split_checked(item)))
        self.input_layouts[8].addWidget(self.split_table, 1)
        self.export_summary.setMinimumHeight(120)
        self.output_layouts[8].addWidget(self.export_summary, 1)
        self.dataset_path.setPlaceholderText("Exported dataset root")
        self.output_layouts[8].addWidget(QtWidgets.QLabel("FineLocNet GT dataset folder"))
        self.output_layouts[8].addWidget(self.dataset_path)
        self.output_layouts[8].addWidget(self.copy_dataset_button)
        self.copy_dataset_button.show()
        self.dataset_path.show()
        self.export_summary.show()
        self.split_table.show()

    def current_stage(self):
        return self.stage_tabs.currentIndex() + 1

    def stage(self):
        return "stage3" if self.current_stage() == 3 else "spatial" if self.current_stage() == 7 else "final"

    def _stage_changed(self):
        if not self._stage_ready:
            return
        stage = self.current_stage()
        entering = stage != self._display_stage
        self._display_stage = stage
        if entering and stage == 7:
            self.all_fovs.blockSignals(True)
            self.all_fovs.setChecked(True)
            self.all_fovs.blockSignals(False)
        if entering and stage == 5:
            self.correction_scope.blockSignals(True)
            self.correction_scope.setCurrentIndex(0)
            self.correction_scope.blockSignals(False)
            self.correction_report.clear()
        if self._preview_project is not None and stage != self._preview_stage:
            self._preview_project = None
            self._invalidate_views()
        self.pages[stage].layout().insertWidget(2, self.actions)
        self.actions.setVisible(stage != 7)
        self.acquisition_group.setVisible(stage == 1)
        self.all_fovs.setVisible(stage == 7)
        self.spatial_filter.setVisible(stage == 7)
        self.roi_choice.setEnabled(stage not in (4, 5, 8))
        self.review_page.hide()
        if stage in (3, 6, 7):
            self.review_edit_bar.setVisible(stage != 7)
            self.spatial_edit_button.setVisible(stage == 7)
            self.spatial_actions.setVisible(stage == 7)
            self.output_layouts[stage].addWidget(self.review_page, 1)
            self._hide_layout_widgets(self.output_layouts[stage])
            self.review_page.show()
            self.current_row = None
        else:
            self.current_row = None
        self.refresh_state()
        self.show_source_preview()

    def _settings_changed(self, stage):
        if self._loading or not self._stage_ready:
            return
        was_preview = self._preview_project is not None
        self._preview_project = None
        self._parameter_drafts.add(stage)
        self.details[stage].setPlainText(
            "Parameters changed, not applied. Preview to inspect the effect; Run to save and invalidate following stages.")
        self.refresh_state()
        if was_preview:
            self._invalidate_views()
            self.show_source_preview()

    def _source(self):
        item = self.tiff_list.currentItem()
        return Path(item.data(QtCore.Qt.UserRole)) if item is not None else None

    def _field_changed(self):
        if self._loading or not self._stage_ready:
            return
        if self.current_stage() == 7:
            self.all_fovs.blockSignals(True)
            self.all_fovs.setChecked(False)
            self.all_fovs.blockSignals(False)
        if self.current_stage() == 5:
            self.correction_scope.blockSignals(True)
            self.correction_scope.setCurrentIndex(1)
            self.correction_scope.blockSignals(False)
            self.correction_report.clear()
        self.current_key = self.current_row = None
        self.show_source_preview()

    def _open_correction_field(self):
        if not self._loading and self.current_stage() == 5:
            self.correction_scope.setCurrentIndex(1)

    def _correction_scope_changed(self):
        if not self._loading and self.current_stage() == 5:
            self.correction_report.clear()
            self.show_source_preview()

    def _psf_view_changed(self):
        if self._stage_ready and not self._loading and self.current_stage() == 4:
            self.gallery4.clear()
            self.show_source_preview()

    def _roi_index(self, key):
        return next((index for index in range(self.roi_choice.count())
                     if self.roi_choice.item(index).data(QtCore.Qt.UserRole) == key), -1)

    def _roi_key(self):
        item = self.roi_choice.currentItem()
        return item.data(QtCore.Qt.UserRole) if item is not None else None

    def _roi_changed(self):
        if not self._loading and self._stage_ready:
            self.current_key = self._roi_key()
            self.current_row = None
            self.show_source_preview()

    def _select_view_key(self, field, candidate):
        if self.project is None:
            return
        path = self.project.stage3.loc[self.project.stage3["base_name"] == field, "tif_path"] if not self.project.stage3.empty else []
        if not len(path) and not self.project.final.empty:
            path = self.project.final.loc[self.project.final["base_name"] == field, "tif_path"]
        self._loading = True
        if len(path):
            target = Path(path.iloc[0]).resolve()
            for index in range(self.tiff_list.count()):
                if Path(self.tiff_list.item(index).data(QtCore.Qt.UserRole)).resolve() == target:
                    self.tiff_list.setCurrentRow(index)
                    break
        self.current_key = (field, candidate)
        self.current_row = None
        self._loading = False
        self.show_source_preview()

    def _loading_state(self, message=None):
        active = self.worker is not None or self._view_worker is not None or self._pending_view is not None
        self.loading_bar.setRange(0, 0 if active else 1)
        if not active:
            self.loading_bar.setValue(1)
        self.loading_label.setText(message or ("Loading data…" if active else "Ready"))

    def show_source_preview(self, *, focus=None):
        if not self._stage_ready or self._loading or self._closing:
            return
        self._view_generation += 1
        generation = self._view_generation
        project = self._preview_project or self.project
        stage = self.current_stage()
        if project is None:
            self.inputs[stage].message("Choose a TIFF folder and data workspace.")
            self._pending_view = None
            self._loading_state()
            return
        if stage == 8:
            self._refresh_split_table()
            self.refresh_export_preview()
            self._show_details(stage, [])
        source = self._source()
        key = self.current_key or self._roi_key()
        if stage == 4:
            focus = self.psf_depth.value()
        request = (snapshot(project), stage, source, key, self.all_fovs.isChecked(), focus)
        decision = self.spatial_filter.currentData() if stage == 7 else "all"
        if stage == 7:
            self.current_row = None
        correction_scope = self.correction_scope.currentData() if stage == 5 else "field"
        psf_filter = self.psf_filter.currentData() if stage == 4 else "all"
        self._pending_view = (generation, request, decision, correction_scope, psf_filter)
        self._loading_state(f"Loading stage {stage} data…")
        if self._view_worker is not None:
            self._view_worker.requestInterruption()
        QtCore.QTimer.singleShot(0, self._start_view)
        self.refresh_state()

    def _start_view(self):
        if self._view_worker is not None or self._pending_view is None or self._closing:
            return
        generation, request, decision, correction_scope, psf_filter = self._pending_view
        self._pending_view = None
        project, stage, source, selected, all_fields, focus = request
        cache_key = (str(project.root), project.manifest["revision"], stage,
                     str(source), selected, all_fields, focus, decision, correction_scope, psf_filter)
        if cache_key in self._view_results:
            self._view_results.move_to_end(cache_key)
            self._apply_view(generation, self._view_results[cache_key])
            self._loading_state()
            return
        reader = self._view_reader
        status_project = snapshot(self.project)
        def operation(progress, cancelled):
            result = reader.read(*request, progress, cancelled, decision=decision,
                                 correction_scope=correction_scope, psf_filter=psf_filter)
            if "statuses" not in result or project.root != status_project.root:
                result["statuses"] = stages.statuses(status_project)
            return result
        worker = Worker(operation, self)
        self._view_worker = worker
        worker.progress.connect(lambda text: self._loading_state(text) if generation == self._view_generation else None)
        worker.succeeded.connect(lambda result: self._view_loaded(generation, cache_key, result))
        worker.failed.connect(lambda text: self._view_failed(generation, text))
        worker.finished.connect(self._view_finished)
        worker.start()

    def _view_loaded(self, generation, cache_key, result):
        if generation != self._view_generation or self._closing:
            return
        self._view_results[cache_key] = result
        while len(self._view_results) > 10:
            self._view_results.popitem(last=False)
        self._apply_view(generation, result)

    def _view_failed(self, generation, text):
        if generation == self._view_generation and not self._closing:
            self._progress("Could not load stage data: " + text)
            self.details[self.current_stage()].setPlainText("Loading failed: " + text)
            self.inputs[self.current_stage()].message("Loading failed. See the status below.")

    def _view_finished(self):
        worker = self._view_worker
        self._view_worker = None
        if worker is not None:
            worker.deleteLater()
        self._loading_state()
        self.refresh_state()
        if self._pending_view:
            QtCore.QTimer.singleShot(0, self._start_view)

    def _apply_view(self, generation, data):
        if generation != self._view_generation:
            return
        stage = self.current_stage()
        self._last_payload = data
        self._statuses = data["statuses"]
        if stage == 8:
            self._refresh_split_table()
            self.refresh_export_preview()
            self._show_details(stage, [])
            self.refresh_state()
            return
        self._loading = True
        if stage in (4, 7) and data["row"]:
            for index in range(self.tiff_list.count()):
                if Path(self.tiff_list.item(index).data(QtCore.Qt.UserRole)).resolve() == Path(data["row"]["tif_path"]).resolve():
                    self.tiff_list.setCurrentRow(index)
                    break
        self.roi_choice.clear()
        for row in data["subset"].to_dict("records"):
            identity = (str(row["base_name"]), int(row["candidate_id"]))
            item = QtWidgets.QListWidgetItem(f"{identity[0]} B{identity[1]:02d}")
            item.setData(QtCore.Qt.UserRole, identity)
            self.roi_choice.addItem(item)
        self.current_key = data["key"]
        self.roi_choice.setCurrentRow(self._roi_index(self.current_key))
        self.current_row = data["row"] if stage in (3, 6, 7) else None
        if stage in (3, 6, 7):
            self.filtered = data["visible"] if stage == 7 else data["subset"]
            self._populate_review()
        self._loading = False
        if stage in (1, 3, 6):
            self.inputs[stage].fov(data["image"], data["subset"], data["key"],
                                   data.get("image_title", ""), boxes=stage != 1)
        elif stage == 2:
            self.inputs[stage].panels(data["strip"])
        elif stage == 4:
            self.psf_depth.blockSignals(True)
            self.psf_depth.setRange(-data["depth_half_window"], data["depth_half_window"])
            self.psf_depth.setValue(data["depth_offset"])
            self.psf_depth.blockSignals(False)
            self.psf_depth_label.setText(
                f"{data['depth_offset']:+d} f / {data['depth_offset'] * self.project.calibration.z_step_nm:+g} nm")
            self.gallery4.display(data["gallery"], data["gallery_info"], data["key"])
            self._diagnostic_changed(4)
        elif stage == 7:
            self.field_canvas.overlay(data["overlay"], data["key"])
        if stage == 5:
            self.correction_report.display(data["correction_png"])
        if stage in (3, 6, 7):
            self.strip.panels(data["strip"])
        if stage in (1, 2):
            choices = self.preview_choices[stage]
            old = choices.currentData()
            choices.blockSignals(True)
            choices.clear()
            for entry in data["entries"]:
                choices.addItem(entry.get("role", entry["label"]), entry["absolute"])
            choices.setCurrentIndex(max(0, choices.findData(old)))
            choices.blockSignals(False)
            choices.setVisible(len(data["entries"]) > 1)
            self._diagnostic_changed(stage)
        lines = list(data["details"])
        if stage == 4 and data["psf"]:
            lines.extend(f"{name}: {value}" for name, value in data["psf"]["validation"].items())
        if data["row"]:
            lines.append(self._row_evidence(data["row"]))
        self._show_details(stage, lines)
        self.refresh_state()

    @staticmethod
    def _row_evidence(row):
        return " · ".join(f"{key.replace('_', ' ')}: {row[key]}" for key in (
            "lobe_status", "track_points", "median_lobe_balance", "stage5_status",
            "zfit_failure_reasons", "auto_quality_status") if key in row and pd.notna(row[key]))

    def _show_details(self, stage, lines):
        project = self._preview_project or self.project
        label = "PREVIEW ONLY — no saved labels or datasets changed" if self._preview_project else self._statuses[stage]
        saved = stages.record(project, 6 if stage == 7 else stage) if project else None
        if saved:
            lines.append(f"Artifacts: {project.root / saved['path']}")
        if stage in self._parameter_drafts and self._preview_project is None:
            lines.insert(0, "Draft parameters not applied: displayed images are saved results. Preview or Run to use the new values.")
        self.details[stage].setPlainText("\n".join([label, *lines]))

    def _diagnostic_changed(self, stage):
        if not self._stage_ready or self.current_stage() != stage:
            return
        if stage == 4:
            psf = (self._last_payload or {}).get("psf") or {}
            spline = psf.get("spline") or {}
            if "aggregation" in spline:
                method = psf_method_label(spline["aggregation"])
                half = spline["half_window_frames"]
                text = (f"Saved reference: {method}, ±{half} frames. "
                        + ("One whole measured ROI supplies every depth; the compatible group chooses it."
                           if spline["aggregation"] == "medoid" else
                           "All compatible inliers contribute at every depth."))
                text += " The count should be constant."
                sources = spline.get("reference_sources", [])
                if spline["aggregation"] == "medoid" and len(sources):
                    text += " Source: " + str(sources[0]) + "."
            elif spline:
                text = ("Historical plane-wise median with variable depth coverage. "
                        "Rerun stage 4 to use a fixed complete cohort and the selected aggregation.")
            else:
                text = "Choose Mean, Median or Typical and the depth interval; inspect all inputs and depth agreement."
            self.psf_explanation.setText(text)
            self.preview_choices[4].setItemText(0, "Combined PSF depth slices")
            self.preview_choices[4].setItemText(1, "Contributing ROIs per depth")
            if self._last_payload and self._last_payload.get("stage") == 4:
                self.psf_canvas.psf(
                    self._last_payload.get("psf"), self.preview_choices[4].currentData(),
                    agreement=self._last_payload["agreement"], selected=self.current_key,
                    depth_nm=self._last_payload["depth_offset"] * self.project.calibration.z_step_nm)
            return
        path = self.preview_choices[stage].currentData()
        if not path:
            self.images[stage].setText("No saved output yet. Run this stage first.")
            return
        entry = next((entry for entry in (self._last_payload or {}).get("entries", [])
                      if entry["absolute"] == path), None)
        image = QtGui.QPixmap()
        if entry:
            image.loadFromData(entry["image_bytes"])
        if image.isNull():
            self._progress(f"Cannot load saved preview: {path}")
            self.images[stage].setText("Preview could not be loaded. See Activity log.")
            return
        self.images[stage].setPixmap(image.scaled(self.images[stage].size(),
            QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def _populate_review(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.filtered))
        target = 0
        for index, row in enumerate(self.filtered.to_dict("records")):
            key = (str(row["base_name"]), int(row["candidate_id"]))
            if key == self.current_key:
                target = index
            initial_only = self.current_stage() == 7 and not true_value(row.get("has_final_review"))
            decision_name = DECISION_NAMES[row["effective_decision"]]
            if initial_only:
                decision_name = f"Initial {decision_name.lower()}"
            values = (key[0], f"B{key[1]:02d}", decision_name,
                      f"{row['display_focus_index'] + 1:.2f}", row["decision_source"], row["dataset_split"])
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(value))
                item.setData(QtCore.Qt.UserRole, key)
                if column == 2:
                    color = "needs_review" if initial_only and row["effective_decision"] == "accept" else row["effective_decision"]
                    item.setForeground(QtGui.QColor(COLORS[color]))
                self.table.setItem(index, column, item)
        if len(self.filtered):
            self.table.selectRow(target)
        self.table.blockSignals(False)
        row = self.current_row
        if row:
            self.focus.setRange(1, int(row["num_frames"]))
            # Keep an in-progress focus preview when only the frame payload changes.
            same_edit = self._edit_identity == (self.current_stage(), self.current_key)
            if not same_edit:
                self.focus.setValue(row["display_focus_index"] + 1)
            self.focus_slider.setRange(1, int(row["num_frames"]))
            self.focus_slider.setValue(round(self.focus.value()))
            if not same_edit:
                self.decision.setCurrentIndex(self.decision.findData(row["effective_decision"]))
            self.candidate_label.setText(f"{row['base_name']} B{int(row['candidate_id']):02d}")
            self.note.setText("" if pd.isna(row.get("stage3_note", "")) else str(row.get("stage3_note", "")))
            self._edit_identity = (self.current_stage(), self.current_key)
        self._focus_preview = False
        self._update_decision_buttons()
        self._review_edit_changed()
        if self.current_stage() == 7:
            self.metrics.setText(
                "Initial decision only · rerun stages 4–6 before final acceptance/export."
                if row and not true_value(row.get("has_final_review")) else
                "Saved middle frames · green accept / red reject / amber needs review")

    def select_table_row(self):
        if self._loading or self.table.currentRow() < 0 or self.filtered.empty:
            return
        row = self.filtered.iloc[self.table.currentRow()]
        self._select_view_key(str(row["base_name"]), int(row["candidate_id"]))

    def refresh_review(self):
        if self._stage_ready:
            self.show_source_preview()

    def preview_focus(self):
        if not self._stage_ready or self._loading or self.current_row is None:
            return
        self._loading = True
        self.focus_slider.setValue(round(self.focus.value()))
        self._loading = False
        self._focus_preview = True
        self._review_edit_changed()
        self.show_source_preview(focus=self.focus.value() - 1)

    def _choose_decision(self, decision):
        self.decision.setCurrentIndex(self.decision.findData(decision))
        self._update_decision_buttons()
        self._review_edit_changed()

    def _update_decision_buttons(self):
        for value, button in self.decision_buttons.items():
            button.setChecked(self.decision.currentData() == value)

    def _review_is_dirty(self):
        if self.current_stage() not in (3, 6) or self.current_row is None:
            return False
        return (abs(self.focus.value() - 1 - self.current_row["display_focus_index"]) > 1e-8
                or self.decision.currentData() != self.current_row["effective_decision"])

    def save_review(self):
        project = self.require_project()
        if self.current_row is None or self.current_stage() not in (3, 6):
            raise ValueError("Select a DNA in stage 3 or 6 before saving.")
        prefix = "stage3_note" if self.stage() == "stage3" else "human_note"
        note = self.current_row.get(prefix, "")
        project.save_review(self.current_key, self.stage(), self.decision.currentData(),
                            self.focus.value() - 1, "" if pd.isna(note) else str(note), getpass.getuser())
        self._invalidate_views()
        self.show_source_preview()
        self.statusBar().showMessage("Focus and decision saved.", 5000)

    def quick_spatial_decision(self, decision):
        project = self.require_project()
        self.require_idle()
        row = self.current_row
        if self.current_stage() != 7 or row is None:
            raise ValueError("Select a DNA and wait for its spatial preview to load.")
        final = true_value(row.get("has_final_review"))
        phase = "final" if final else "stage3"
        required = 6 if final else 3
        if self._statuses[required] != "Complete":
            raise ValueError(f"Rerun stage {required} before saving this decision.")
        key = (str(row["base_name"]), int(row["candidate_id"]))
        focus = float(row["display_focus_index"])
        note = row.get("human_note" if final else "stage3_note", "")
        project.save_review(key, phase, decision, focus, "" if pd.isna(note) else str(note), getpass.getuser())
        self.current_key = key
        self._invalidate_views()
        self.show_source_preview()
        self._progress(f"{key[0]} B{key[1]:02d}: {DECISION_NAMES[decision]} saved; middle frame unchanged at f{focus + 1:.2f}."
                       + ("" if final else " Initial decision only: rerun stages 4–6 before exporting."))

    def save_next(self):
        index = self.table.currentRow()
        next_key = self.table.item(index + 1, 0).data(QtCore.Qt.UserRole) if index + 1 < self.table.rowCount() else None
        self.save_review()
        if next_key:
            self._select_view_key(*next_key)

    def restore_initial(self):
        project = self.require_project()
        if self.current_row is None:
            raise ValueError("Select a DNA first.")
        project.restore_initial_review(self.current_key, self.stage(), getpass.getuser())
        self._invalidate_views()
        self.show_source_preview()

    def _refresh_split_table(self):
        if self.project is None or not self._stage_ready:
            return
        project = self._preview_project or self.project
        rows = project.rows("final") if not project.final.empty else project.rows("stage3")
        self.split_table.blockSignals(True)
        groups = list(rows.groupby("base_name", sort=False)) if not rows.empty else []
        self.split_table.setRowCount(len(groups))
        for index, (field, subset) in enumerate(groups):
            accepted = int((subset["effective_decision"].eq("accept") &
                            subset["has_final_review"].map(true_value)).sum())
            for column, value in enumerate((field, len(subset), accepted)):
                self.split_table.setItem(index, column, QtWidgets.QTableWidgetItem(str(value)))
            for column, split in ((3, "train"), (4, "test")):
                item = QtWidgets.QTableWidgetItem(split.title())
                item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
                item.setData(QtCore.Qt.UserRole, (str(field), split))
                item.setCheckState(QtCore.Qt.Checked if project.manifest["splits"].get(field) == split else QtCore.Qt.Unchecked)
                self.split_table.setItem(index, column, item)
        self.split_table.blockSignals(False)

    def _split_checked(self, item):
        if item.column() not in (3, 4) or self.project is None:
            return
        self.require_idle()
        field, split = item.data(QtCore.Qt.UserRole)
        if self._preview_project is not None:
            self._preview_project = None
        if item.checkState() == QtCore.Qt.Checked:
            self.project.set_split(field, split)
            self._invalidate_views()
        self.show_source_preview()

    def refresh_export_preview(self):
        if not self._stage_ready or self.project is None:
            return
        project = self._preview_project or self.project
        try:
            summary = export_preview(project)
        except ValueError as error:
            self.export_summary.setPlainText(f"Dataset not ready: {error}\nRun the preceding stages and assign at least one accepted field to each split.")
            return
        self.export_summary.setPlainText(
            "Output: all accepted final labels, split by whole TIFF field.\n\n"
            + "\n".join(f"{split.title()}: {summary[split]['fields']} FOVs · {summary[split]['beads']} DNA · {summary[split]['samples']} frame crops"
                         for split in ("train", "test"))
            + "\n\nMAT crops + label.txt + provenance.\nSelect this dataset root as the FineLocNet GT folder.\n"
            "Clean/noise crops contain the same measured images, not simulated pairs.")

    def _invalidate_views(self):
        self._view_generation += 1
        self._pending_view = None
        self._view_results.clear()
        self._view_reader = ViewReader()
        self._last_payload = None
        self._edit_identity = None
        self._statuses = {stage: "Loading" for stage in range(1, 9)}

    def load_project(self, project):
        self._invalidate_views()
        self._preview_project = None
        self._loading = True
        self.project = project
        self._parameter_drafts.clear()
        self.source_folder = project.source_folder
        if self.source_folder is not None:
            self.source_label.set_path(self.source_folder)
        self._list_source_tiffs(project.source_paths)
        self.current_key = self.current_row = None
        self.z_step.setValue(project.calibration.z_step_nm)
        self.pixel_size.setValue(project.calibration.pixel_size_nm)
        for stage, controls in self.parameters.items():
            for key, value in stages.options(project, stage).items():
                control = controls[key]
                if isinstance(control, QtWidgets.QComboBox):
                    control.setCurrentIndex(control.findData(value))
                else:
                    control.setValue(value)
        self.workspace_label.set_path(project.root)
        dataset = project.manifest.get("latest_gt_dataset")
        self.dataset_path.setText(str(project.root / dataset) if dataset else "")
        self._remember_workspace()
        target = 8 if dataset else 7 if not project.final.empty else 3 if not project.stage3.empty else 1
        self.stage_tabs.setCurrentIndex(target - 1)
        self.all_fovs.setChecked(target == 7)
        self._loading = False
        self._stage_changed()

    def open_workspace_path(self, folder):
        self.require_idle()
        folder = Path(folder).expanduser().resolve()
        if not (folder / "project.json").is_file():
            raise FileNotFoundError(f"Workspace not found: {folder}")
        def opened(project):
            if self.source_folder is not None and project.source_folder != self.source_folder:
                raise ValueError("This workspace belongs to a different TIFF folder.")
            self.load_project(project)
        self._operation_stage = None
        self.start_operation(lambda progress, cancel: DatasetProject.open(folder), opened)
        self._progress("Loading saved workspace tables and TIFF references…")

    def _clear_workspace(self):
        self._invalidate_views()
        self.project = self._preview_project = None
        self._parameter_drafts.clear()
        self.current_key = self.current_row = None
        self._loading = True
        self.tiff_list.clear()
        self.roi_choice.clear()
        self.table.setRowCount(0)
        self.split_table.setRowCount(0)
        self.dataset_path.clear()
        self.all_fovs.setChecked(False)
        self.gallery4.clear()
        self.psf_depth.setValue(0)
        self.psf_filter.setCurrentIndex(0)
        self.correction_report.clear()
        self.spatial_filter.blockSignals(True)
        self.spatial_filter.setCurrentIndex(0)
        self.spatial_filter.blockSignals(False)
        for stage in range(1, 9):
            self.details[stage].clear()
            self.inputs[stage].message("Choose a TIFF folder and data workspace.")
            self.images[stage].clear()
        self.stage_tabs.setCurrentIndex(0)
        self._loading = False
        self._statuses = {stage: "Not run" for stage in range(1, 9)}
        self.refresh_state()

    def refresh_state(self):
        if not self._stage_ready:
            return
        stage = self.current_stage()
        ready = self.project is not None and self.worker is None
        prior = ready and (stage == 1 or self._statuses.get(stages.previous_stage(stage)) == "Complete")
        for n, title in enumerate(stages.TITLES, 1):
            state = self._statuses[n]
            if self.project and self.project.manifest.get("running_stage") == n:
                state = "Running" if self.worker else "Interrupted · needs rerun"
            if self.project and self.project.manifest.get("stage_error", {}).get("stage") == n:
                state = "Failed · needs rerun"
            marker = " ✓" if state == "Complete" else " !" if state == "Needs rerun" else ""
            self.stage_tabs.setTabText(n - 1, title.replace("&", "&&") + marker)
            self.stage_tabs.setTabToolTip(n - 1, state)
        self.run_next_button.setEnabled(bool(prior and stage in stages.RUNNABLE_STAGES))
        self.run_next_button.setText("Export all train/test" if stage == 8 else "Run && Next")
        self.preview_button.setEnabled(bool(prior and stage in stages.RUNNABLE_STAGES))
        self.remaining_button.setEnabled(bool(prior and stage in stages.RUNNABLE_STAGES))
        self.saved_button.setVisible(self._preview_project is not None)
        self.split_table.setEnabled(bool(ready and self._preview_project is None))
        self.split_table.setToolTip(
            "Preview allocation is read-only. Choose Show saved results to edit Train/Test assignments."
            if self._preview_project else "Tick Train or Test to assign the entire FOV.")
        self.full_pipeline_button.setEnabled(ready)
        self.open_output_button.setEnabled(bool(ready and (
            stages.record(self.project, 6 if stage == 7 else stage)
            or self.project.manifest.get("stage_attempt", {}).get("stage") == stage)))
        editable = bool(ready and self.current_row is not None and stage in (3, 6)
                        and self._preview_project is None and (stage == 3 or self._statuses[6] == "Complete"))
        for widget in (self.focus, self.focus_slider, self.save_button, self.save_next_button, self.restore_button,
                       *self.nudge_buttons.values(), *self.decision_buttons.values()):
            widget.setEnabled(editable)
        self.copy_dataset_button.setEnabled(bool(self.dataset_path.text()))
        loaded = self._view_worker is None and self._pending_view is None
        self.spatial_edit_button.setEnabled(bool(ready and loaded and self.current_row is not None))
        required = 6 if self.current_row is None or true_value(self.current_row.get("has_final_review")) else 3
        self.spatial_edit_button.setText(f"Edit selected DNA in stage {required}")
        for button in self.spatial_decision_buttons.values():
            button.setEnabled(bool(ready and loaded and self.current_row is not None
                                   and self._statuses[required] == "Complete"))
        self.next_dataset_button.setEnabled(ready)
        acquisition_editable = ready and stages.record(self.project, 1) is None
        self.z_step.setEnabled(bool(acquisition_editable))
        self.pixel_size.setEnabled(bool(acquisition_editable))
        self.tiff_count.setText(f"{self.tiff_list.count()} TIFFs")
        self.state_label.setText(
            f"{stages.TITLES[stage - 1]} · {self._statuses[stage]}" if self.project
            else "Choose TIFF folder → data workspace → Run full pipeline")

    _update_controls = refresh_state
    refresh_evidence = refresh_state

    def _values(self, stage):
        return {key: box.currentData() if isinstance(box, QtWidgets.QComboBox) else box.value()
                for key, box in self.parameters[stage].items()}

    def preview_parameters(self):
        project = self.require_project()
        if self._review_is_dirty():
            raise ValueError("Save the current focus/decision before previewing parameters.")
        stage = self.current_stage()
        values = self._values(stage)
        temporary = TemporaryDirectory(prefix="gpp_parameter_preview_")
        self._preview_directories.append(temporary)
        def done(result):
            self._preview_project = result["project"]
            self._preview_stage = stage
            self._invalidate_views()
            self.show_source_preview()
        self._operation_stage = None
        self.start_operation(lambda progress, cancel: stages.preview_stage(
            project, stage, values, temporary.name, progress, cancel), done)
        self._progress("Parameter preview only: saved labels, stage versions and datasets will not be replaced.")

    def show_saved(self):
        self._preview_project = None
        self._invalidate_views()
        self.show_source_preview()

    def run_selected(self, remaining):
        project = self.require_project()
        if self._review_is_dirty():
            raise ValueError("Save the current focus/decision preview before running.")
        stage = self.current_stage()
        self._preview_project = None
        for n in ([n for n in stages.RUNNABLE_STAGES if n >= stage] if remaining else (stage,)):
            stages.set_options(project, n, self._values(n))
        if stage == 1:
            calibration = self._calibration()
            if calibration != project.calibration:
                project.calibration = calibration
                project.manifest["calibration"] = asdict(calibration)
                stages.invalidate(project, 1)
                project._write_manifest()
        function = stages.run_remaining if remaining else stages.run_stage
        self._operation_stage = stage
        self.start_operation(lambda progress, cancel: function(project, stage, progress, cancel),
                             lambda result: self._stages_finished(result, remaining))

    def run_full_pipeline(self):
        self.require_project()
        if self._review_is_dirty():
            raise ValueError("Save the current focus/decision before running.")
        self.stage_tabs.setCurrentIndex(0)
        self.run_selected(True)

    def _stages_finished(self, result, remaining):
        self.load_project(result["project"])
        target = 8 if result.get("export") else min(8, result["stage"] + 1)
        self.stage_tabs.setCurrentIndex(target - 1)
        self.all_fovs.setChecked(target == 7)
        self._stage_changed()
        if result.get("export"):
            self._progress("Dataset ready in stage 8. Copy its dataset root for FineLocNet; stage 7 has spatial review and quick decisions.")

    def start_operation(self, operation, success):
        self.require_idle()
        worker = Worker(operation, self)
        self.worker = worker
        self.body.setEnabled(False)
        self.workspace_bar.setEnabled(False)
        self.source_bar.setEnabled(False)
        self.cancel_button.setEnabled(True)
        worker.progress.connect(self._progress)
        worker.succeeded.connect(lambda result: self.guard(lambda: success(result)))
        worker.failed.connect(self._operation_failed)
        worker.finished.connect(self._operation_finished)
        self.refresh_state()
        self._loading_state("Working…")
        worker.start()

    def _progress(self, text):
        self.log.appendPlainText(text)
        self.loading_label.setText(text)
        self.loading_label.setToolTip(text)
        self.statusBar().showMessage(text)
        if text.startswith("Step "):
            self.refresh_state()

    def _operation_failed(self, text):
        if self.project is not None and getattr(self, "_operation_stage", None) is not None:
            stage = self.project.manifest.pop("running_stage", self._operation_stage)
            self.project.manifest["stage_error"] = {"stage": stage, "message": text}
            self.project._write_manifest()
            self._invalidate_views()
            self.stage_tabs.setCurrentIndex(stage - 1)
            self.show_source_preview()
        self._progress("Operation did not complete: " + text)
        QtWidgets.QMessageBox.warning(self, "Operation did not complete", text)

    def _operation_finished(self):
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        self.body.setEnabled(True)
        self.workspace_bar.setEnabled(True)
        self.source_bar.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._loading_state()
        self.refresh_state()

    def _toggle_log(self, visible):
        if hasattr(self, "log_dock"):
            self.log_dock.setVisible(visible)
            self.log.setVisible(visible)
            self.log_toggle.setText("Activity log ◂" if visible else "Activity log ▸")

    def edit_spatial_candidate(self):
        row = self.current_row
        if row is None:
            raise ValueError("Select a DNA and wait for its preview to load.")
        target = 6 if true_value(row.get("has_final_review")) else 3
        path = Path(row["tif_path"]).resolve()
        index = next((index for index in range(self.tiff_list.count())
                      if Path(self.tiff_list.item(index).data(QtCore.Qt.UserRole)).resolve() == path), None)
        if index is None:
            raise ValueError("The selected DNA's source TIFF is not available in this workspace.")
        self._invalidate_views()
        self._loading = True
        try:
            self.stage_tabs.setCurrentIndex(target - 1)
            self.tiff_list.setCurrentRow(index)
            self.current_key = (str(row["base_name"]), int(row["candidate_id"]))
            self.current_row = None
        finally:
            self._loading = False
        self.show_source_preview(focus=float(row["display_focus_index"]))

    def open_current_outputs(self):
        project = self.require_project()
        stage = 6 if self.current_stage() == 7 else self.current_stage()
        saved = stages.record(project, stage)
        attempt = project.manifest.get("stage_attempt", {})
        if project.manifest.get("stage_error", {}).get("stage") == stage == attempt.get("stage"):
            saved = attempt
        if not saved:
            raise ValueError("This stage has no saved outputs yet.")
        folder = project.root / saved["path"]
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder))):
            raise OSError(f"Could not open outputs: {folder}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._stage_ready and self.current_stage() in (1, 2):
            self._diagnostic_changed(self.current_stage())

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.cancel_operation()
            event.ignore()
            return
        self._closing = True
        self._pending_view = None
        if self._view_worker is not None:
            self._view_worker.requestInterruption()
            self._view_worker.wait()
        for temporary in self._preview_directories:
            temporary.cleanup()
        super().closeEvent(event)
