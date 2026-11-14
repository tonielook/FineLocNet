"""Video, coordinate, trajectory, and MSD presentation components."""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtGui import QColor
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from .storage import DEFAULT_PIXEL_SIZE_NM


def bead_color(bead_id: int):
    """Stable color for a bead id (1-based) using the tab10 palette."""
    return cm.tab10((int(bead_id) - 1) % 10)


class DualVideoWidget(QtWidgets.QWidget):
    """Raw video + inference-overlay video playing together.

    Emits ``frameChanged(int)`` (0-based frame) whenever the displayed frame
    changes (slider, playback, or programmatic ``set_current_frame``).
    """

    frameChanged = QtCore.pyqtSignal(int)
    zoomChanged = QtCore.pyqtSignal(object, object)
    roisEdited = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stack: Optional[np.ndarray] = None
        self.detections: Optional[pd.DataFrame] = None
        self.tracks: Optional[pd.DataFrame] = None
        self.rois: list = []
        self.det_beads: list = []
        self.n_frames = 0
        self.cur_frame = 0
        self._vmin = 0.0
        self._vmax = 1.0
        self._pixel_size_nm = DEFAULT_PIXEL_SIZE_NM
        self.selected_beads: Optional[set] = None
        self._drag_roi = None
        self._drag_roi_offset = (0.0, 0.0)
        self._zoom_xlim: Optional[tuple] = None
        self._zoom_ylim: Optional[tuple] = None
        self.fig = Figure(figsize=(9, 4.6))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumSize(80, 80)
        self.ax_raw = self.fig.add_subplot(1, 2, 1)
        self.ax_ovl = self.fig.add_subplot(1, 2, 2)
        for ax in (self.ax_raw, self.ax_ovl):
            ax.set_xticks([])
            ax.set_yticks([])
        self.play_btn = QtWidgets.QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_play)
        self.prev_btn = QtWidgets.QPushButton("◀ Prev")
        self.prev_btn.clicked.connect(self.prev_frame)
        self.next_btn = QtWidgets.QPushButton("Next ▶")
        self.next_btn.clicked.connect(self.step_next_frame)
        self.reset_zoom_btn = QtWidgets.QPushButton("Reset zoom")
        self.reset_zoom_btn.clicked.connect(self.reset_zoom)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self.on_slider)
        self.frame_label = QtWidgets.QLabel("0 / 0")
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(self.play_btn)
        controls.addWidget(self.prev_btn)
        controls.addWidget(self.next_btn)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.frame_label)
        controls.addWidget(self.reset_zoom_btn)
        hint = QtWidgets.QLabel(
            "Scroll to zoom; drag ROI boxes in preview to adjust crops before Process."
        )
        hint.setStyleSheet("color: gray; font-size: 10px;")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(controls)
        layout.addWidget(hint)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(120)
        self.timer.timeout.connect(self.next_frame)

    def set_pixel_size(self, px_nm: float):
        self._pixel_size_nm = px_nm

    def set_data(self, stack, detections, tracks, rois):
        self.stack = stack
        self.detections = detections
        self.tracks = tracks
        self.rois = rois or []
        self.det_beads = []
        self.n_frames = int(stack.shape[0]) if stack is not None else 0
        self.cur_frame = 0
        self._zoom_xlim = None
        self._zoom_ylim = None
        if stack is not None and self.n_frames:
            sample = stack.astype(np.float32)
            self._vmin = float(np.percentile(sample, 1))
            self._vmax = float(np.percentile(sample, 99.9))
            if self._vmax <= self._vmin:
                self._vmax = self._vmin + 1.0
        self.slider.blockSignals(True)
        self.slider.setMinimum(0)
        self.slider.setMaximum(max(0, self.n_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.frame_label.setText(f"1 / {self.n_frames}")
        self.draw_frame()

    def set_tracks(self, tracks):
        self.tracks = tracks
        self.draw_frame()

    def set_rois_preview(self, rois, beads):
        """Show an ROI-detection preview: ROI boxes + detected bead markers.

        ``beads`` is a list of ``(x, y, intensity)`` in full-frame px. Used by
        the "Detect ROIs only" button so the plan can be reviewed before the
        slow inference pass. Clears any track/detection overlay.
        """
        self.rois = rois or []
        self.det_beads = [(float(b[0]), float(b[1])) for b in beads or []]
        self.tracks = None
        self.detections = None
        self.draw_frame()

    def set_selected_beads(self, ids):
        self.selected_beads = None if ids is None else set((int(i) for i in ids))
        self.draw_frame()

    def set_current_frame(self, frame0: int, emit: bool = False):
        if not self.n_frames:
            return
        frame0 = int(max(0, min(self.n_frames - 1, frame0)))
        self.cur_frame = frame0
        self.slider.blockSignals(True)
        self.slider.setValue(frame0)
        self.slider.blockSignals(False)
        self.draw_frame()
        if emit:
            self.frameChanged.emit(self.cur_frame)

    def toggle_play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText("Play")
        elif self.n_frames:
            self.timer.start()
            self.play_btn.setText("Pause")

    def next_frame(self):
        if not self.n_frames:
            return
        self.cur_frame = (self.cur_frame + 1) % self.n_frames
        self.slider.blockSignals(True)
        self.slider.setValue(self.cur_frame)
        self.slider.blockSignals(False)
        self.draw_frame()
        self.frameChanged.emit(self.cur_frame)

    def step_next_frame(self):
        if not self.n_frames:
            return
        if self.timer.isActive():
            self.toggle_play()
        self.set_current_frame(min(self.cur_frame + 1, self.n_frames - 1), emit=True)

    def prev_frame(self):
        if not self.n_frames:
            return
        if self.timer.isActive():
            self.toggle_play()
        self.set_current_frame(max(self.cur_frame - 1, 0), emit=True)

    def on_slider(self, value):
        self.cur_frame = int(value)
        self.draw_frame()
        self.frameChanged.emit(self.cur_frame)

    def _on_scroll(self, event):
        """Scroll to zoom both image axes together, centred on the cursor."""
        if event.inaxes not in (self.ax_raw, self.ax_ovl):
            return
        if event.xdata is None or event.ydata is None:
            return
        scale = 0.83 if event.button == "up" else 1.0 / 0.83
        xlim = event.inaxes.get_xlim()
        ylim = event.inaxes.get_ylim()
        (cx, cy) = (event.xdata, event.ydata)
        new_xlim = (cx + (xlim[0] - cx) * scale, cx + (xlim[1] - cx) * scale)
        new_ylim = (cy + (ylim[0] - cy) * scale, cy + (ylim[1] - cy) * scale)
        self._zoom_xlim = new_xlim
        self._zoom_ylim = new_ylim
        self._apply_zoom()
        self.canvas.draw_idle()
        self.zoomChanged.emit(self._zoom_xlim, self._zoom_ylim)

    def _apply_zoom(self):
        if self._zoom_xlim is None or self._zoom_ylim is None:
            return
        for ax in (self.ax_raw, self.ax_ovl):
            ax.set_xlim(self._zoom_xlim)
            ax.set_ylim(self._zoom_ylim)

    def reset_zoom(self):
        self._zoom_xlim = None
        self._zoom_ylim = None
        self.draw_frame()
        self.zoomChanged.emit(None, None)

    def _clamp_roi_origin(self, roi, x0: float, y0: float):
        if self.stack is None:
            return (int(round(x0)), int(round(y0)))
        (h, w) = (self.stack.shape[1], self.stack.shape[2])
        size = int(getattr(roi, "size", 176))
        x0 = int(round(max(0, min(float(x0), max(0, w - size)))))
        y0 = int(round(max(0, min(float(y0), max(0, h - size)))))
        return (x0, y0)

    def _on_mouse_press(self, event):
        if event.inaxes is not self.ax_ovl or event.button != 1:
            return
        if event.xdata is None or event.ydata is None or (not self.rois):
            return
        (x, y) = (float(event.xdata), float(event.ydata))
        for roi in reversed(self.rois):
            if roi.x0 <= x <= roi.x1 and roi.y0 <= y <= roi.y1:
                self._drag_roi = roi
                self._drag_roi_offset = (x - float(roi.x0), y - float(roi.y0))
                if self.timer.isActive():
                    self.toggle_play()
                return

    def _on_mouse_move(self, event):
        if self._drag_roi is None or event.inaxes is not self.ax_ovl:
            return
        if event.xdata is None or event.ydata is None:
            return
        (dx, dy) = self._drag_roi_offset
        (x0, y0) = self._clamp_roi_origin(
            self._drag_roi, float(event.xdata) - dx, float(event.ydata) - dy
        )
        self._drag_roi.x0 = x0
        self._drag_roi.y0 = y0
        self.draw_frame()

    def _on_mouse_release(self, event):
        if self._drag_roi is None:
            return
        self._drag_roi = None
        self.roisEdited.emit(self.rois)

    def _bead_visible(self, bead_id: int) -> bool:
        return self.selected_beads is None or int(bead_id) in self.selected_beads

    def draw_frame(self):
        self.ax_raw.clear()
        self.ax_ovl.clear()
        for ax in (self.ax_raw, self.ax_ovl):
            ax.set_xticks([])
            ax.set_yticks([])
        if self.stack is None or not self.n_frames:
            self.canvas.draw_idle()
            return
        frame = self.stack[self.cur_frame].astype(np.float32)
        self.frame_label.setText(f"{self.cur_frame + 1} / {self.n_frames}")
        self.ax_raw.imshow(frame, cmap="gray", vmin=self._vmin, vmax=self._vmax)
        self.ax_raw.set_title(
            f"Raw  (frame {self.cur_frame + 1}/{self.n_frames})", fontsize=9
        )
        self.ax_ovl.imshow(frame, cmap="gray", vmin=self._vmin, vmax=self._vmax)
        self.ax_ovl.set_title("Inference overlay", fontsize=9)
        for roi in self.rois:
            rect = mpatches.Rectangle(
                (roi.x0, roi.y0),
                roi.size,
                roi.size,
                fill=False,
                edgecolor="#22aaff",
                linewidth=1.0,
                linestyle="--",
            )
            self.ax_ovl.add_patch(rect)
            self.ax_ovl.text(
                roi.x0 + 2, roi.y0 + 12, f"R{roi.index}", color="#22aaff", fontsize=7
            )
        if self.det_beads:
            bx = [b[0] for b in self.det_beads]
            by = [b[1] for b in self.det_beads]
            self.ax_ovl.scatter(
                bx, by, s=60, marker="+", color="#33ff66", linewidths=1.2
            )
        px = float(self._pixel_size_nm)
        if self.tracks is not None and (not self.tracks.empty):
            for bead_id, traj in self.tracks.groupby("id"):
                if not self._bead_visible(bead_id):
                    continue
                traj = traj.sort_values("frame")
                upto = traj[traj["frame"] <= self.cur_frame + 1]
                if upto.empty:
                    continue
                col = bead_color(bead_id)
                self.ax_ovl.plot(
                    upto["x"] / px,
                    upto["y"] / px,
                    "-",
                    color=col,
                    linewidth=1.2,
                    alpha=0.9,
                )
                last = upto.iloc[-1]
                self.ax_ovl.plot(
                    [last["x"] / px],
                    [last["y"] / px],
                    marker=".",
                    color=col,
                    markersize=5,
                )
                self.ax_ovl.text(
                    last["x"] / px + 3,
                    last["y"] / px - 3,
                    f"{int(bead_id)}",
                    color=col,
                    fontsize=8,
                    fontweight="bold",
                )
        elif self.detections is not None and (not self.detections.empty):
            cur = self.detections[self.detections["frame"] == self.cur_frame]
            if not cur.empty:
                self.ax_ovl.scatter(
                    cur["x"],
                    cur["y"],
                    s=40,
                    facecolors="none",
                    edgecolors="#ff4444",
                    linewidths=1.2,
                )
        self._apply_zoom()
        self.canvas.draw_idle()


class MSDWidget(QtWidgets.QWidget):
    """MSD curves per bead + video average; lines are pickable to select a bead."""

    beadPicked = QtCore.pyqtSignal(int)
    alphaChanged = QtCore.pyqtSignal(float)
    alphaSettingsChanged = QtCore.pyqtSignal(str, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(6, 4.5))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumSize(80, 160)
        layout = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("D fit lag frames:"))
        self.fit_start_spin = QtWidgets.QSpinBox()
        self.fit_start_spin.setRange(1, 1)
        self.fit_start_spin.setValue(1)
        self.fit_start_spin.setToolTip("First lag frame used for the MSD model fit.")
        self.fit_end_spin = QtWidgets.QSpinBox()
        self.fit_end_spin.setRange(1, 1)
        self.fit_end_spin.setValue(1)
        self.fit_end_spin.setToolTip(
            "Last lag frame used for MSD fit. Default is first 25% of lags."
        )
        self.fit_default_btn = QtWidgets.QPushButton("First 25%")
        self.fit_default_btn.setToolTip(
            "Reset fit window to lag 1 through first 25% of lags."
        )
        self.fit_default_btn.clicked.connect(self._reset_fit_window)
        bar.addWidget(self.fit_start_spin)
        bar.addWidget(QtWidgets.QLabel("to"))
        bar.addWidget(self.fit_end_spin)
        bar.addWidget(self.fit_default_btn)
        bar.addWidget(QtWidgets.QLabel("Alpha:"))
        self.alpha_mode_combo = QtWidgets.QComboBox()
        self.alpha_mode_combo.addItem("Fixed", "fixed")
        self.alpha_mode_combo.addItem("Auto fit", "auto")
        self.alpha_mode_combo.setToolTip(
            "Fixed holds alpha at the entered value. Auto fit estimates one shared alpha from x/y/z over the selected lag window. The setting is saved for the currently displayed video."
        )
        bar.addWidget(self.alpha_mode_combo)
        self.alpha_spin = QtWidgets.QDoubleSpinBox()
        self.alpha_spin.setRange(0.05, 2.0)
        self.alpha_spin.setDecimals(3)
        self.alpha_spin.setSingleStep(0.05)
        self.alpha_spin.setValue(1.0)
        self.alpha_spin.setToolTip(
            "Diffusion exponent used in Fixed mode. Use 1.0 for Brownian motion in a homogeneous fluid."
        )
        bar.addWidget(self.alpha_spin)
        bar.addStretch(1)
        self.info_btn = QtWidgets.QPushButton("ℹ formula")
        self.info_btn.setToolTip("Show the MSD definition used for these curves.")
        self.info_btn.clicked.connect(self._show_formula)
        bar.addWidget(self.info_btn)
        layout.addLayout(bar)
        self.msd_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.msd_splitter.setChildrenCollapsible(False)
        self.msd_splitter.setHandleWidth(8)
        self.msd_splitter.setStyleSheet(
            "QSplitter::handle:vertical { background: #3a7bd5; height: 7px; margin: 2px 6px; border-radius: 3px; } QSplitter::handle:vertical:hover { background: #2456a0; }"
        )
        self.msd_splitter.addWidget(self.canvas)
        self.fit_table = QtWidgets.QTableWidget(0, 7)
        self.fit_table.setHorizontalHeaderLabels(
            [
                "Object",
                "axis",
                "alpha mode",
                "alpha",
                "D* (nm^2/s^a)",
                "fit lags",
                "R^2",
            ]
        )
        self.fit_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch
        )
        row_h = self.fit_table.verticalHeader().defaultSectionSize()
        header_h = self.fit_table.horizontalHeader().height() or 24
        self.fit_table.setMinimumHeight(header_h + row_h + 18)
        self.fit_table.setMaximumHeight(10000)
        self.msd_splitter.addWidget(self.fit_table)
        self.msd_splitter.setStretchFactor(0, 5)
        self.msd_splitter.setStretchFactor(1, 0)
        self.msd_splitter.setSizes([520, header_h + 2 * row_h + 22])
        layout.addWidget(self.msd_splitter, 1)
        self._line_to_bead = {}
        self._msd_dict: Dict[int, pd.DataFrame] = {}
        self._avg_msd: Optional[pd.DataFrame] = None
        self._tracks: Optional[pd.DataFrame] = None
        self._selected: Optional[set] = None
        self._max_lag = 1
        self._updating_fit_spins = False
        self._drag_fit_x0 = None
        self.canvas.mpl_connect("pick_event", self._on_pick)
        self.canvas.mpl_connect("button_press_event", self._on_fit_drag_press)
        self.canvas.mpl_connect("button_release_event", self._on_fit_drag_release)
        self.fit_start_spin.valueChanged.connect(self._on_fit_window_changed)
        self.fit_end_spin.valueChanged.connect(self._on_fit_window_changed)
        self.alpha_mode_combo.currentIndexChanged.connect(self._on_alpha_mode_changed)
        self.alpha_spin.valueChanged.connect(self._on_alpha_changed)

    def _show_formula(self):
        html = "<h3>Mean squared displacement (MSD)</h3><p>Positions <b>r</b>(t) = (x, y, z) are in nanometres; the lag &tau; is a multiple of the frame interval &Delta;t.</p><p><b>Per bead</b> (time-averaged over all frame pairs separated by &tau;):</p><p style='margin-left:14px;'>MSD(&tau;) = &lang; |&thinsp;<b>r</b>(t+&tau;) &minus; <b>r</b>(t)|&sup2; &rang;<sub>t</sub><br>&nbsp;&nbsp;&nbsp;&nbsp;= mean<sub>t</sub> [ (x(t+&tau;)&minus;x(t))&sup2; + (y(t+&tau;)&minus;y(t))&sup2; + (z(t+&tau;)&minus;z(t))&sup2; ]</p><p>For a track of N frames, &tau; runs 1&hellip;N&minus;1; each MSD(&tau;) averages the N&minus;&tau; available pairs. Units: nm&sup2;; lag time on the x-axis is &tau;&middot;&Delta;t seconds.</p><hr><h4>Anomalous diffusion fit</h4><p>The app fits x/y/z together over the selected lag-frame window:</p><p style='margin-left:14px;'>MSD<sub>i</sub>(&tau;) &approx; 2D<sub>i</sub>^*&tau;^&alpha;, i &isin; {x,y,z}</p><p>In <b>Fixed</b> mode, &alpha; is held at the value shown above the plot (use 1.0 for Brownian motion in a homogeneous fluid). In <b>Auto fit</b> mode, one shared &alpha; is estimated from x/y/z. D* remains axis-specific. Localization error is currently assumed zero: &sigma;<sub>i</sub>=0. The 3D row is derived from the coupled axis fit, with D* equal to the mean of D*<sub>x</sub>, D*<sub>y</sub>, and D*<sub>z</sub>. By default the window is lag 1 through the first 25% of available lag frames. You can edit the lag-frame start/end boxes or drag across the MSD plot to choose a new fit window.</p><hr><h4>Video average (black curve)</h4><p>At each lag &tau; it is the mean of the per-bead MSD values of every bead that <i>has</i> that lag:</p><p style='margin-left:14px;'>MSD&#773;(&tau;) = (1/K<sub>&tau;</sub>) &sum;<sub>k</sub> MSD<sub>k</sub>(&tau;)</p><p>where K<sub>&tau;</sub> is the number of beads whose track is long enough to reach lag &tau;. A bead that was tracked for only part of the video therefore contributes only to the <b>small</b> lags it can reach, and drops out of the average at larger &tau;. So at large &tau; fewer beads are averaged (K<sub>&tau;</sub> decreases &ndash; stored as <code>n_tracks</code> in <code>msd_average.csv</code>), making the tail noisier and biased toward the longest-lived beads.</p><p><b>Tip:</b> to make every bead span the whole video (so the average is over a constant K), enable <i>Fill gaps</i> + <i>Extend to all frames</i> in the Tracking panel, or remove spurious short tracks.</p>"
        dlg = QtWidgets.QMessageBox(self)
        dlg.setWindowTitle("MSD formula")
        dlg.setTextFormat(QtCore.Qt.RichText)
        dlg.setText(html)
        dlg.setIcon(QtWidgets.QMessageBox.Information)
        dlg.exec_()

    def _on_alpha_changed(self, value: float):
        self.alphaChanged.emit(float(value))
        self.alphaSettingsChanged.emit(self.alpha_mode(), float(value))
        self._redraw()

    def _on_alpha_mode_changed(self, _index: int):
        self.alpha_spin.setEnabled(self.alpha_mode() == "fixed")
        self.alphaSettingsChanged.emit(
            self.alpha_mode(), float(self.alpha_spin.value())
        )
        self._redraw()

    def alpha_mode(self) -> str:
        mode = self.alpha_mode_combo.currentData()
        return "auto" if str(mode) == "auto" else "fixed"

    def set_alpha_settings(self, mode: str, value: float):
        mode = "auto" if str(mode).lower() == "auto" else "fixed"
        index = self.alpha_mode_combo.findData(mode)
        self.alpha_mode_combo.blockSignals(True)
        self.alpha_spin.blockSignals(True)
        try:
            if index >= 0:
                self.alpha_mode_combo.setCurrentIndex(index)
            self.alpha_spin.setValue(float(value))
            self.alpha_spin.setEnabled(mode == "fixed")
        finally:
            self.alpha_mode_combo.blockSignals(False)
            self.alpha_spin.blockSignals(False)
        self._redraw()

    def set_alpha(self, value: float):
        self.set_alpha_settings(self.alpha_mode(), float(value))

    def _on_pick(self, event):
        bead = self._line_to_bead.get(event.artist)
        if bead is not None:
            self.beadPicked.emit(int(bead))

    def _reset_fit_window(self):
        self._updating_fit_spins = True
        try:
            self.fit_start_spin.setValue(1)
            self.fit_end_spin.setValue(max(1, int(np.ceil(self._max_lag * 0.25))))
        finally:
            self._updating_fit_spins = False
        self._redraw()

    def _on_fit_window_changed(self, *_args):
        if self._updating_fit_spins:
            return
        if self.fit_start_spin.value() > self.fit_end_spin.value():
            self._updating_fit_spins = True
            try:
                if self.sender() is self.fit_start_spin:
                    self.fit_end_spin.setValue(self.fit_start_spin.value())
                else:
                    self.fit_start_spin.setValue(self.fit_end_spin.value())
            finally:
                self._updating_fit_spins = False
        self._redraw()

    def _time_to_lag_frame(self, x_value: float) -> int:
        if not self._msd_dict:
            return 1
        first_df = next(iter(self._msd_dict.values()))
        if first_df is None or first_df.empty:
            return 1
        times = first_df.reset_index(drop=True)["time"].to_numpy(dtype=float)
        if times.size == 0:
            return 1
        idx = int(np.argmin(np.abs(times - float(x_value))))
        return max(1, min(idx + 1, self._max_lag))

    def _on_fit_drag_press(self, event):
        if event.inaxes is None or event.xdata is None or event.button != 1:
            return
        self._drag_fit_x0 = float(event.xdata)

    def _on_fit_drag_release(self, event):
        if self._drag_fit_x0 is None or event.inaxes is None or event.xdata is None:
            self._drag_fit_x0 = None
            return
        (x0, x1) = (float(self._drag_fit_x0), float(event.xdata))
        self._drag_fit_x0 = None
        if abs(x1 - x0) <= 1e-12:
            return
        lag0 = self._time_to_lag_frame(min(x0, x1))
        lag1 = self._time_to_lag_frame(max(x0, x1))
        self._updating_fit_spins = True
        try:
            self.fit_start_spin.setValue(min(lag0, lag1))
            self.fit_end_spin.setValue(max(lag0, lag1))
        finally:
            self._updating_fit_spins = False
        self._redraw()

    @staticmethod
    def _fit_anomalous(
        df: pd.DataFrame, start_lag: int, end_lag: int, dimension: int
    ) -> Optional[dict]:
        if df is None or df.empty or len(df) < 2:
            return None
        tmp = df.reset_index(drop=True).copy()
        tmp["lag_frame"] = np.arange(1, len(tmp) + 1, dtype=int)
        sel = tmp[
            (tmp["lag_frame"] >= int(start_lag)) & (tmp["lag_frame"] <= int(end_lag))
        ]
        sel = sel[np.isfinite(sel["time"]) & np.isfinite(sel["MSD"])]
        if len(sel) < 2:
            return None
        x = sel["time"].to_numpy(dtype=float)
        y = sel["MSD"].to_numpy(dtype=float)
        good = (x > 0) & (y > 0)
        (x, y) = (x[good], y[good])
        if len(x) < 2 or np.ptp(x) <= 1e-12:
            return None
        logx = np.log(x)
        logy = np.log(y)
        (alpha, log_a) = np.polyfit(logx, logy, 1)
        pred_log = alpha * logx + log_a
        ss_res = float(np.sum((logy - pred_log) ** 2))
        ss_tot = float(np.sum((logy - np.mean(logy)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        a = float(np.exp(log_a))
        divisor = 2.0 * float(dimension)
        dstar_nm = a / divisor
        return {
            "alpha": float(alpha),
            "A": a,
            "r2": float(r2),
            "Dstar_nm": float(dstar_nm),
            "x0": float(x[0]),
            "x1": float(x[-1]),
            "y0": float(a * x[0] ** alpha),
            "y1": float(a * x[-1] ** alpha),
            "n": int(len(x)),
        }

    @staticmethod
    def _fit_simple_diffusion(
        df: pd.DataFrame, start_lag: int, end_lag: int, dimension: int
    ) -> Optional[dict]:
        """Linear Brownian reference fit: MSD = 2*d*D*t + intercept."""
        if df is None or df.empty or len(df) < 2:
            return None
        tmp = df.reset_index(drop=True).copy()
        tmp["lag_frame"] = np.arange(1, len(tmp) + 1, dtype=int)
        sel = tmp[
            (tmp["lag_frame"] >= int(start_lag)) & (tmp["lag_frame"] <= int(end_lag))
        ]
        sel = sel[np.isfinite(sel["time"]) & np.isfinite(sel["MSD"])]
        if len(sel) < 2:
            return None
        x = sel["time"].to_numpy(dtype=float)
        y = sel["MSD"].to_numpy(dtype=float)
        if np.ptp(x) <= 1e-12:
            return None
        (slope, intercept) = np.polyfit(x, y, 1)
        pred = slope * x + intercept
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        d_nm = float(slope / (2.0 * float(dimension)))
        return {
            "D_nm": d_nm,
            "simple_slope": float(slope),
            "simple_intercept": float(intercept),
            "simple_r2": float(r2),
        }

    @staticmethod
    def _component_msd(values: np.ndarray, times: np.ndarray) -> pd.DataFrame:
        vals = np.asarray(values, dtype=float)
        times = np.asarray(times, dtype=float)
        n = len(vals)
        rows = []
        if n < 2:
            return pd.DataFrame(columns=["time", "tau", "MSD"])
        dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0
        for lag in range(1, n):
            disp = vals[lag:] - vals[:-lag]
            rows.append(
                {"time": lag * dt, "tau": lag * dt, "MSD": float(np.mean(disp**2))}
            )
        return pd.DataFrame(rows)

    def _axis_msd_for_bead(self, bead_id: int, axis: str) -> Optional[pd.DataFrame]:
        if self._tracks is None or self._tracks.empty:
            return None
        tr = self._tracks[self._tracks["id"] == int(bead_id)].sort_values("frame")
        if tr.empty or axis not in tr.columns:
            return None
        if bead_id in self._msd_dict and (not self._msd_dict[bead_id].empty):
            dt = float(self._msd_dict[bead_id]["time"].iloc[0])
        else:
            dt = 1.0
        times = tr["frame"].to_numpy(dtype=float) * dt
        return self._component_msd(tr[axis].to_numpy(dtype=float), times)

    @staticmethod
    def _select_msd_window(
        df: pd.DataFrame, start_lag: int, end_lag: int
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["time", "MSD", "lag_frame"])
        tmp = df.reset_index(drop=True).copy()
        tmp["lag_frame"] = np.arange(1, len(tmp) + 1, dtype=int)
        sel = tmp[
            (tmp["lag_frame"] >= int(start_lag)) & (tmp["lag_frame"] <= int(end_lag))
        ]
        sel = sel[np.isfinite(sel["time"]) & np.isfinite(sel["MSD"])]
        sel = sel[(sel["time"] > 0) & (sel["MSD"] > 0)]
        return sel

    @staticmethod
    def _log_r2(y: np.ndarray, pred: np.ndarray) -> float:
        y = np.asarray(y, dtype=float)
        pred = np.asarray(pred, dtype=float)
        good = (y > 0) & (pred > 0) & np.isfinite(y) & np.isfinite(pred)
        if int(good.sum()) < 2:
            return np.nan
        ly = np.log(y[good])
        lp = np.log(pred[good])
        ss_res = float(np.sum((ly - lp) ** 2))
        ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    def _fit_coupled_xyz(
        self, bead_id: int, start_lag: int, end_lag: int
    ) -> Dict[str, dict]:
        """Fit axis-specific D values with one shared fixed or fitted alpha.

        Model per axis: MSD_i(t) = 2 * D_i * t^alpha, with sigma_i fixed to 0.
        Fixed mode supplies alpha from the UI. Auto mode estimates a shared
        log-space slope across x/y/z, with an independent intercept (D_i) for
        each axis. Exposure time is assumed equal to frame interval here;
        dynamic blur correction is not separately parameterized yet.
        """
        axis_data = {}
        for axis in ("x", "y", "z"):
            df = self._axis_msd_for_bead(int(bead_id), axis)
            sel = self._select_msd_window(df, start_lag, end_lag)
            if len(sel) >= 2:
                axis_data[axis] = (
                    sel["time"].to_numpy(dtype=float),
                    sel["MSD"].to_numpy(dtype=float),
                )
        if len(axis_data) < 1:
            return {}
        axis_index = {"x": 0, "y": 1, "z": 2}
        alpha_mode = self.alpha_mode()
        alpha = float(self.alpha_spin.value())
        if alpha_mode == "auto":
            numerator = 0.0
            denominator = 0.0
            for t, y in axis_data.values():
                log_t = np.log(np.maximum(t, 1e-12))
                log_y = np.log(np.maximum(y, 1e-12))
                centered_t = log_t - float(np.mean(log_t))
                centered_y = log_y - float(np.mean(log_y))
                numerator += float(np.dot(centered_t, centered_y))
                denominator += float(np.dot(centered_t, centered_t))
            if denominator > 1e-12:
                alpha = float(np.clip(numerator / denominator, 0.05, 2.0))
        ds = np.zeros(3, dtype=float)
        for ax_name, (t, y) in axis_data.items():
            log_amplitude = float(
                np.mean(
                    np.log(np.maximum(y, 1e-12)) - alpha * np.log(np.maximum(t, 1e-12))
                )
            )
            ds[axis_index[ax_name]] = max(0.0, float(np.exp(log_amplitude)) / 2.0)
        fit_model = (
            "coupled_xyz_auto_alpha"
            if alpha_mode == "auto"
            else "coupled_xyz_fixed_alpha"
        )
        rows: Dict[str, dict] = {}
        for ax_name in ("x", "y", "z"):
            if ax_name not in axis_data:
                continue
            idx = axis_index[ax_name]
            (t, y) = axis_data[ax_name]
            pred = 2.0 * ds[idx] * t**alpha
            rows[ax_name] = {
                "alpha": alpha,
                "Dstar_nm": float(ds[idx]),
                "sigma2_nm2": 0.0,
                "sigma_nm": 0.0,
                "static_error_term_2sigma2_nm2": 0.0,
                "sigma_model": "fixed_zero",
                "r2": self._log_r2(y, pred),
                "x0": float(t[0]),
                "x1": float(t[-1]),
                "y0": float(pred[0]),
                "y1": float(pred[-1]),
                "n": int(len(t)),
                "alpha_mode": alpha_mode,
                "fit_model": fit_model,
            }
        if all((ax in axis_data for ax in ("x", "y", "z"))):
            t = axis_data["x"][0]
            time_arrays = [axis_data[axis][0] for axis in ("x", "y", "z")]
            same_lags = (
                time_arrays[0].shape == time_arrays[1].shape == time_arrays[2].shape
                and np.allclose(time_arrays[0], time_arrays[1])
                and np.allclose(time_arrays[0], time_arrays[2])
            )
            if same_lags:
                y3 = axis_data["x"][1] + axis_data["y"][1] + axis_data["z"][1]
                pred3 = 2.0 * float(np.sum(ds)) * t**alpha
                rows["3D"] = {
                    "alpha": alpha,
                    "Dstar_nm": float(np.mean(ds)),
                    "sigma2_nm2": 0.0,
                    "sigma_nm": 0.0,
                    "static_error_term_2sigma2_nm2": 0.0,
                    "sigma_model": "fixed_zero",
                    "r2": self._log_r2(y3, pred3),
                    "x0": float(t[0]),
                    "x1": float(t[-1]),
                    "y0": float(pred3[0]),
                    "y1": float(pred3[-1]),
                    "n": int(len(t)),
                    "alpha_mode": alpha_mode,
                    "fit_model": fit_model,
                }
        return rows

    def _populate_fit_table(self, fit_rows: List[dict]):
        self.fit_table.setRowCount(len(fit_rows))
        for row, item in enumerate(fit_rows):
            bead_id = int(item["bead"])
            values = [
                str(bead_id),
                str(item["axis"]),
                str(item.get("alpha_mode", "fixed")),
                "{0:.4g}".format(item["alpha"]),
                "{0:.4g}".format(item["Dstar_nm"]),
                "{0}-{1}".format(int(item["start_lag"]), int(item["end_lag"])),
                "{0:.3f}".format(item["r2"]),
            ]
            for col, value in enumerate(values):
                cell = QtWidgets.QTableWidgetItem(value)
                if col == 0:
                    cell.setForeground(QColor.fromRgbF(*bead_color(bead_id)[:3]))
                self.fit_table.setItem(row, col, cell)

    def _redraw(self):
        self.show_msd(
            self._msd_dict,
            self._avg_msd,
            self._selected,
            preserve_fit_window=True,
            tracks=self._tracks,
        )

    def show_msd(
        self,
        msd_dict: Dict[int, pd.DataFrame],
        avg: pd.DataFrame,
        selected: Optional[set] = None,
        preserve_fit_window: bool = False,
        tracks: Optional[pd.DataFrame] = None,
    ):
        self._msd_dict = msd_dict or {}
        self._avg_msd = avg
        self._selected = selected
        if tracks is not None:
            self._tracks = tracks
        max_lag = max([len(df) for df in self._msd_dict.values()] + [1])
        self._max_lag = max(1, int(max_lag))
        self._updating_fit_spins = True
        try:
            self.fit_start_spin.setRange(1, self._max_lag)
            self.fit_end_spin.setRange(1, self._max_lag)
            if not preserve_fit_window:
                self.fit_start_spin.setValue(1)
                self.fit_end_spin.setValue(max(1, int(np.ceil(self._max_lag * 0.25))))
            else:
                self.fit_start_spin.setValue(
                    min(self.fit_start_spin.value(), self._max_lag)
                )
                self.fit_end_spin.setValue(
                    min(
                        max(self.fit_end_spin.value(), self.fit_start_spin.value()),
                        self._max_lag,
                    )
                )
        finally:
            self._updating_fit_spins = False
        start_lag = int(self.fit_start_spin.value())
        end_lag = int(self.fit_end_spin.value())
        self.fig.clear()
        self._line_to_bead = {}
        ax = self.fig.add_subplot(1, 1, 1)
        fit_rows = []
        for bead_id, df in sorted(msd_dict.items()):
            is_sel = selected is None or bead_id in selected
            col = bead_color(bead_id)
            (line,) = ax.plot(
                df["time"],
                df["MSD"],
                color=col,
                alpha=0.95 if is_sel else 0.15,
                linewidth=2.2 if is_sel else 1.0,
                marker="o" if is_sel else None,
                markersize=3,
                label=f"Object {bead_id}",
                picker=True,
            )
            self._line_to_bead[line] = bead_id
            coupled = self._fit_coupled_xyz(int(bead_id), start_lag, end_lag)
            for axis in ("3D", "x", "y", "z"):
                fit = coupled.get(axis)
                if fit is not None:
                    fit_rows.append(
                        {
                            "bead": int(bead_id),
                            "axis": axis,
                            "start_lag": start_lag,
                            "end_lag": end_lag,
                            **fit,
                        }
                    )
            fit3 = coupled.get("3D")
            if fit3 is not None and is_sel:
                ax.plot(
                    [fit3["x0"], fit3["x1"]],
                    [fit3["y0"], fit3["y1"]],
                    linestyle="--",
                    color=col,
                    alpha=0.9,
                    linewidth=1.6,
                )
        if avg is not None and (not avg.empty):
            ax.plot(avg["time"], avg["MSD"], "k-", linewidth=2.5, label="video average")
        if fit_rows:
            first_df = next(iter(msd_dict.values()))
            tmp = first_df.reset_index(drop=True)
            lo_idx = max(0, min(start_lag - 1, len(tmp) - 1))
            hi_idx = max(0, min(end_lag - 1, len(tmp) - 1))
            ax.axvspan(
                float(tmp["time"].iloc[lo_idx]),
                float(tmp["time"].iloc[hi_idx]),
                color="0.85",
                alpha=0.35,
                label="D fit window",
            )
        ax.set_xlabel("lag time (s)")
        ax.set_ylabel("MSD (nm$^2$)")
        mode_text = "auto-alpha" if self.alpha_mode() == "auto" else "fixed-alpha"
        ax.set_title(
            "3D MSD + {0} fit\n(table reports 3D, x, y, z)".format(mode_text),
            fontsize=10,
        )
        if msd_dict:
            ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.25)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self._populate_fit_table(fit_rows)


class EnsembleMSDWidget(QtWidgets.QWidget):
    """Shared component-MSD estimators and ensemble presentation."""

    GROUPS = ("absolute", "relative")
    AXES = ("x", "y", "z")
    AXIS_COLORS = {"x": "#2478b4", "y": "#2f8f46", "z": "#c94b45"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self._videos: List[str] = []
        self._curves: Dict[tuple, pd.DataFrame] = {}
        self._fit_rows: List[dict] = []
        layout = QtWidgets.QVBoxLayout(self)
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Alpha:"))
        self.alpha_source_label = QtWidgets.QLabel(
            "per-video Fixed / Auto fit settings"
        )
        self.alpha_source_label.setToolTip(
            "Configure alpha in the MSD tab for each video. A group is fixed only when all its videos use the same fixed value; otherwise one shared alpha is fitted from the group's average MSDx/y/z curves."
        )
        controls.addWidget(self.alpha_source_label)
        controls.addWidget(QtWidgets.QLabel("Fit first:"))
        self.fit_fraction_spin = QtWidgets.QSpinBox()
        self.fit_fraction_spin.setRange(5, 100)
        self.fit_fraction_spin.setValue(25)
        self.fit_fraction_spin.setSuffix(" % of lags")
        self.fit_fraction_spin.setToolTip(
            "Fraction of ensemble-average lag points used for fitting, plotting, and CSV export. The remaining lags are excluded from this analysis."
        )
        controls.addWidget(self.fit_fraction_spin)
        self.refresh_btn = QtWidgets.QPushButton("Refresh groups")
        self.refresh_btn.setToolTip(
            "Reload all tracked red/green videos in the input folder."
        )
        controls.addWidget(self.refresh_btn)
        controls.addStretch(1)
        self.status_label = QtWidgets.QLabel("")
        controls.addWidget(self.status_label)
        layout.addLayout(controls)
        self.fig = Figure(figsize=(12, 10))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumSize(160, 160)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        splitter.addWidget(self.canvas)
        self.fit_table = QtWidgets.QTableWidget(0, 9)
        self.fit_table.setHorizontalHeaderLabels(
            [
                "group",
                "axis",
                "alpha mode",
                "alpha",
                "D* (nm^2/s^a)",
                "R^2",
                "fit tau (s)",
                "beads",
                "videos",
            ]
        )
        self.fit_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch
        )
        self.fit_table.setMinimumHeight(120)
        splitter.addWidget(self.fit_table)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([650, 190])
        layout.addWidget(splitter, 1)
        self.fit_fraction_spin.valueChanged.connect(self.refresh)
        self.refresh_btn.clicked.connect(self.refresh)

    @staticmethod
    def component_msd(
        traj: pd.DataFrame, axis: str, frame_interval_s: float
    ) -> pd.DataFrame:
        """Compute one track's component MSD using exact frame-separated pairs."""
        if traj is None or traj.empty or axis not in traj.columns:
            return pd.DataFrame(columns=["lag_frame", "tau_s", "MSD", "n_pairs"])
        clean = traj[["frame", axis]].dropna().copy()
        if clean.empty:
            return pd.DataFrame(columns=["lag_frame", "tau_s", "MSD", "n_pairs"])
        clean["frame"] = np.rint(clean["frame"].to_numpy(dtype=float)).astype(int)
        series = clean.groupby("frame")[axis].mean().sort_index()
        if len(series) < 2:
            return pd.DataFrame(columns=["lag_frame", "tau_s", "MSD", "n_pairs"])
        positions = {int(frame): float(value) for (frame, value) in series.items()}
        frames = sorted(positions.keys())
        max_lag = int(frames[-1] - frames[0])
        rows = []
        for lag in range(1, max_lag + 1):
            displacements = [
                positions[frame + lag] - positions[frame]
                for frame in frames
                if frame + lag in positions
            ]
            if not displacements:
                continue
            values = np.asarray(displacements, dtype=float)
            rows.append(
                {
                    "lag_frame": int(lag),
                    "tau_s": round(float(lag) * float(frame_interval_s), 12),
                    "MSD": float(np.mean(values**2)),
                    "n_pairs": int(len(values)),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _average_curve(records: pd.DataFrame) -> pd.DataFrame:
        if records is None or records.empty:
            return pd.DataFrame(
                columns=[
                    "lag_frame",
                    "tau_s",
                    "MSD_mean_nm2",
                    "MSD_std_nm2",
                    "n_beads",
                    "n_videos",
                    "n_displacement_pairs",
                ]
            )
        if records["tau_s"].notna().all() and not records["tau_s"].duplicated().any():
            return (
                pd.DataFrame(
                    {
                        "lag_frame": records["lag_frame"].to_numpy(dtype=float),
                        "tau_s": records["tau_s"].to_numpy(dtype=float),
                        "MSD_mean_nm2": records["MSD"].to_numpy(dtype=float),
                        "MSD_std_nm2": 0.0,
                        "n_beads": records["bead_key"].notna().to_numpy(dtype=int),
                        "n_videos": records["video"].notna().to_numpy(dtype=int),
                        "n_displacement_pairs": records["n_pairs"]
                        .fillna(0)
                        .map(int)
                        .to_numpy(),
                    }
                )
                .sort_values("tau_s")
                .reset_index(drop=True)
            )
        rows = []
        for tau_s, subset in records.groupby("tau_s"):
            values = subset["MSD"].to_numpy(dtype=float)
            lag_values = subset["lag_frame"].to_numpy(dtype=float)
            rows.append(
                {
                    "lag_frame": float(np.median(lag_values)),
                    "tau_s": float(tau_s),
                    "MSD_mean_nm2": float(np.mean(values)),
                    "MSD_std_nm2": float(np.std(values, ddof=1))
                    if len(values) > 1
                    else 0.0,
                    "n_beads": int(subset["bead_key"].nunique()),
                    "n_videos": int(subset["video"].nunique()),
                    "n_displacement_pairs": int(subset["n_pairs"].sum()),
                }
            )
        return pd.DataFrame(rows).sort_values("tau_s").reset_index(drop=True)

    @staticmethod
    def _select_fit_fraction(curve: pd.DataFrame, fit_fraction: float) -> pd.DataFrame:
        if curve is None or curve.empty:
            return pd.DataFrame()
        fit_n = max(2, int(np.ceil(len(curve) * float(fit_fraction) / 100.0)))
        fit_n = min(len(curve), fit_n)
        selected = curve.iloc[:fit_n].copy()
        good = (
            np.isfinite(selected["tau_s"])
            & np.isfinite(selected["MSD_mean_nm2"])
            & (selected["tau_s"] > 0)
            & (selected["MSD_mean_nm2"] > 0)
        )
        return selected[good].reset_index(drop=True)

    @staticmethod
    def _resolve_group_alpha_settings(records: pd.DataFrame):
        if records is None or records.empty:
            return ("fixed", 1.0)
        settings = records[
            ["video", "msd_alpha_mode", "msd_fixed_alpha"]
        ].drop_duplicates(subset=["video"])
        modes = settings["msd_alpha_mode"].astype(str).str.lower()
        fixed_values = settings["msd_fixed_alpha"].to_numpy(dtype=float)
        if bool((modes == "fixed").all()) and fixed_values.size:
            if float(np.ptp(fixed_values)) <= 1e-09:
                return ("fixed", float(fixed_values[0]))
        return ("auto", np.nan)

    @classmethod
    def _estimate_shared_alpha(
        cls, curves: Dict[str, pd.DataFrame], fit_fraction: float
    ) -> float:
        numerator = 0.0
        denominator = 0.0
        for axis in cls.AXES:
            selected = cls._select_fit_fraction(curves.get(axis), fit_fraction)
            if len(selected) < 2:
                continue
            log_tau = np.log(selected["tau_s"].to_numpy(dtype=float))
            log_msd = np.log(selected["MSD_mean_nm2"].to_numpy(dtype=float))
            centered_tau = log_tau - float(np.mean(log_tau))
            centered_msd = log_msd - float(np.mean(log_msd))
            numerator += float(np.dot(centered_tau, centered_msd))
            denominator += float(np.dot(centered_tau, centered_tau))
        if denominator <= 1e-12:
            return 1.0
        return float(np.clip(numerator / denominator, 0.05, 2.0))

    @classmethod
    def _fit_average_curve(
        cls, curve: pd.DataFrame, alpha: float, fit_fraction: float, alpha_mode: str
    ) -> Optional[dict]:
        if curve is None or len(curve) < 2:
            return None
        selected = cls._select_fit_fraction(curve, fit_fraction)
        tau = selected["tau_s"].to_numpy(dtype=float)
        msd = selected["MSD_mean_nm2"].to_numpy(dtype=float)
        if len(tau) < 2:
            return None
        log_amplitude = float(np.mean(np.log(msd) - float(alpha) * np.log(tau)))
        diffusion = max(0.0, float(np.exp(log_amplitude)) / 2.0)
        predicted = 2.0 * diffusion * tau ** float(alpha)
        log_msd = np.log(msd)
        log_predicted = np.log(np.maximum(predicted, 1e-12))
        ss_res = float(np.sum((log_msd - log_predicted) ** 2))
        ss_tot = float(np.sum((log_msd - np.mean(log_msd)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        dense_tau = np.linspace(float(tau[0]), float(tau[-1]), 300)
        return {
            "alpha": float(alpha),
            "alpha_mode": str(alpha_mode),
            "Dstar_nm": float(diffusion),
            "r2": float(r2),
            "fit_n_points": int(len(tau)),
            "fit_tau_start_s": float(tau[0]),
            "fit_tau_end_s": float(tau[-1]),
            "fit_start_lag_frame": int(round(float(selected["lag_frame"].iloc[0]))),
            "fit_end_lag_frame": int(round(float(selected["lag_frame"].iloc[-1]))),
            "n_lag_points_total": int(len(curve)),
            "n_lag_points_selected": int(len(selected)),
            "curve_tau_s": dense_tau,
            "curve_msd_nm2": 2.0 * diffusion * dense_tau ** float(alpha),
            "fit_model": "ensemble_average_{0}_alpha".format(alpha_mode),
        }

    def set_videos(self, videos: List[str]):
        self._videos = [str(path) for path in videos]
        self.refresh()

    def fit_rows(self) -> List[dict]:
        return [dict(row) for row in self._fit_rows]

    def curves(self) -> Dict[tuple, pd.DataFrame]:
        return {key: value.copy() for (key, value) in self._curves.items()}

    def refresh(self, *_args):
        (records, self._curves, self._fit_rows) = self.analyze_videos(self._videos)
        fit_lookup = {(row["group"], row["axis"]): row for row in self._fit_rows}
        self.fig.clear()
        axes = self.fig.subplots(len(self.GROUPS), len(self.AXES), squeeze=False)
        for row_index, group in enumerate(self.GROUPS):
            for col_index, axis in enumerate(self.AXES):
                ax = axes[row_index][col_index]
                curve = self._curves.get((group, axis), pd.DataFrame())
                fit = fit_lookup.get((group, axis))
                color = self.AXIS_COLORS[axis]
                plot_curve = self._select_fit_fraction(
                    curve, float(self.fit_fraction_spin.value())
                )
                if plot_curve is not None and (not plot_curve.empty):
                    ax.plot(
                        plot_curve["tau_s"],
                        plot_curve["MSD_mean_nm2"],
                        "o-",
                        color=color,
                        linewidth=1.3,
                        markersize=3,
                        label="mean MSD{0} (fit window)".format(axis),
                    )
                if fit is not None:
                    ax.plot(
                        fit["curve_tau_s"],
                        fit["curve_msd_nm2"],
                        "--",
                        color="#202020",
                        linewidth=1.8,
                        label="{0}-alpha fit".format(fit["alpha_mode"]),
                    )
                    ax.text(
                        0.03,
                        0.96,
                        "D*={0:.4g}\nalpha={1:.3g} ({2}), R2={3:.3f}\n{4} beads / {5} videos".format(
                            fit["Dstar_nm"],
                            fit["alpha"],
                            fit["alpha_mode"],
                            fit["r2"],
                            fit["n_beads_total"],
                            fit["n_videos_total"],
                        ),
                        transform=ax.transAxes,
                        va="top",
                        ha="left",
                        fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.78, edgecolor="0.8"),
                    )
                elif curve is None or curve.empty:
                    ax.text(
                        0.5,
                        0.5,
                        "No tracked data",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        color="0.5",
                    )
                if row_index == 0:
                    ax.set_title("MSD{0}".format(axis), fontsize=10)
                if row_index == len(self.GROUPS) - 1:
                    ax.set_xlabel("tau (s)")
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                if col_index == 0:
                    ax.set_ylabel("{0}\nMSD (nm$^2$)".format(group))
                ax.grid(alpha=0.25)
                if fit is not None:
                    ax.legend(fontsize=7, loc="lower right")
        self.fig.tight_layout(
            rect=[0.0, 0.035, 1.0, 1.0], pad=0.9, h_pad=1.0, w_pad=1.0
        )
        self.canvas.draw_idle()
        self.fit_table.setRowCount(len(self._fit_rows))
        for row_index, fit in enumerate(self._fit_rows):
            values = [
                fit["group"],
                fit["axis"],
                fit["alpha_mode"],
                "{0:.4g}".format(fit["alpha"]),
                "{0:.6g}".format(fit["Dstar_nm"]),
                "{0:.4f}".format(fit["r2"]),
                "{0:.4g}-{1:.4g}".format(fit["fit_tau_start_s"], fit["fit_tau_end_s"]),
                str(fit["n_beads_total"]),
                str(fit["n_videos_total"]),
            ]
            for column, value in enumerate(values):
                self.fit_table.setItem(
                    row_index, column, QtWidgets.QTableWidgetItem(str(value))
                )
        n_videos = int(records["video"].nunique()) if not records.empty else 0
        n_beads = int(records["bead_key"].nunique()) if not records.empty else 0
        self.status_label.setText(
            "{0} tracked videos, {1} beads; first {2}% shown/exported".format(
                n_videos, n_beads, int(self.fit_fraction_spin.value())
            )
        )


class Traj3DWidget(QtWidgets.QWidget):
    """Interactive 3D bead trajectories.

    Drag to rotate (native), scroll to zoom x/y.  By default the x/y axes span
    the full video field-of-view (so beads sit where they are in the frame) and
    can be synced to the video overlay's zoom.  Lines are pickable to select a
    bead; a marker shows the current frame position of selected beads.
    """

    beadPicked = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(6, 5))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumSize(80, 80)
        layout = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        self.view_label = QtWidgets.QLabel("")
        self.view_label.setStyleSheet("color: #333; font-size: 11px;")
        self.view_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        bar.addWidget(self.view_label, 1)
        self.home_btn = QtWidgets.QPushButton("⌂ Reset home")
        self.home_btn.setToolTip(
            "Reset the 3D view to the default angle and full field-of-view."
        )
        self.home_btn.clicked.connect(self.reset_home)
        bar.addWidget(self.home_btn)
        layout.addLayout(bar)
        layout.addWidget(self.canvas)
        self.ax = self.fig.add_subplot(1, 1, 1, projection="3d")
        self._home_elev = -92.0
        self._home_azim = -89.0
        self._home_roll = 0.0
        self._apply_home_view()
        self._line_to_bead = {}
        self._tracks = None
        self._selected = None
        self._cur_frame = 0
        self._fov_xlim = None
        self._fov_ylim = None
        self._xy_xlim = None
        self._xy_ylim = None
        self.canvas.mpl_connect("pick_event", self._on_pick)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_motion)
        self._update_view_label()

    def _on_pick(self, event):
        bead = self._line_to_bead.get(event.artist)
        if bead is not None:
            self.beadPicked.emit(int(bead))

    def _on_motion(self, _event):
        self._update_view_label()

    def _update_view_label(self):
        """Show the current camera angles and x/y view span (nm)."""
        try:
            elev = float(self.ax.elev)
            azim = float(self.ax.azim)
        except Exception:
            return
        roll = getattr(self.ax, "roll", 0.0)
        try:
            roll = float(roll)
        except Exception:
            roll = 0.0
        (xl, yl) = self._cur_xy_limits()
        if xl is not None and yl is not None:
            span = "x [{0:.0f}, {1:.0f}]  y [{2:.0f}, {3:.0f}] nm".format(
                xl[0], xl[1], yl[0], yl[1]
            )
        else:
            span = "full FOV"
        self.view_label.setText(
            "elev {0:.0f}°  azim {1:.0f}°  roll {2:.0f}°   |   {3}".format(
                elev, azim, roll, span
            )
        )

    def set_fov(self, width_px, height_px, px_nm):
        """Set the full field-of-view extent (video size) in nm."""
        self._fov_xlim = (0.0, float(width_px) * float(px_nm))
        self._fov_ylim = (0.0, float(height_px) * float(px_nm))
        self._redraw()

    def set_xy_limits(self, xlim_nm, ylim_nm):
        """Sync the x/y view to the video overlay (nm). ``None`` -> full FOV."""
        self._xy_xlim = self._clamp_lim(xlim_nm, self._fov_xlim)
        self._xy_ylim = self._clamp_lim(ylim_nm, self._fov_ylim)
        self._redraw()

    def reset_home(self):
        """Reset camera angle to default and x/y to the full field-of-view."""
        self._apply_home_view()
        self._xy_xlim = None
        self._xy_ylim = None
        self._redraw()
        self._update_view_label()

    def _apply_home_view(self):
        """Apply the default camera angles (roll only if matplotlib supports it)."""
        try:
            self.ax.view_init(
                elev=self._home_elev, azim=self._home_azim, roll=self._home_roll
            )
        except TypeError:
            self.ax.view_init(elev=self._home_elev, azim=self._home_azim)

    def _on_scroll(self, event):
        scale = 0.83 if event.button == "up" else 1.0 / 0.83
        (xl, yl) = self._cur_xy_limits()
        if xl is not None and yl is not None:
            self._xy_xlim = self._clamp_lim(self._scale_lim(xl, scale), self._fov_xlim)
            self._xy_ylim = self._clamp_lim(self._scale_lim(yl, scale), self._fov_ylim)
        zl = self.ax.get_zlim3d()
        self.ax.set_zlim3d(*self._scale_lim(zl, scale))
        self._apply_xy_limits()
        self.canvas.draw_idle()
        self._update_view_label()

    @staticmethod
    def _scale_lim(lim, scale):
        (lo, hi) = lim
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * scale
        return (mid - half, mid + half)

    @staticmethod
    def _clamp_lim(lim, bounds):
        """Clamp ``lim`` so it stays within ``bounds`` (the full FOV).

        Prevents zooming/panning past the image edge (e.g. negative nm).
        Returns ``None`` when there is nothing to clamp.
        """
        if lim is None or bounds is None:
            return lim
        (lo, hi) = (float(min(lim)), float(max(lim)))
        (blo, bhi) = (float(min(bounds)), float(max(bounds)))
        width = hi - lo
        full = bhi - blo
        if width >= full:
            return (blo, bhi)
        if lo < blo:
            (lo, hi) = (blo, blo + width)
        if hi > bhi:
            (hi, lo) = (bhi, bhi - width)
        return (lo, hi)

    def _cur_xy_limits(self):
        """Currently effective x/y limits in nm (active override or full FOV)."""
        xl = self._xy_xlim if self._xy_xlim is not None else self._fov_xlim
        yl = self._xy_ylim if self._xy_ylim is not None else self._fov_ylim
        return (xl, yl)

    def _apply_xy_limits(self):
        (xl, yl) = self._cur_xy_limits()
        if xl is not None:
            self.ax.set_xlim3d(xl[0], xl[1])
        if yl is not None:
            self.ax.set_ylim3d(yl[0], yl[1])

    def set_data(self, tracks, selected=None, cur_frame=0):
        self._tracks = tracks
        self._selected = selected
        self._cur_frame = cur_frame
        self._redraw()

    def set_selected(self, selected):
        self._selected = selected
        self._redraw()

    def set_current_frame(self, frame0):
        self._cur_frame = int(frame0)
        self._redraw()

    def _redraw(self):
        try:
            cur_elev = float(self.ax.elev)
            cur_azim = float(self.ax.azim)
            cur_roll = float(getattr(self.ax, "roll", self._home_roll) or 0.0)
        except Exception:
            (cur_elev, cur_azim, cur_roll) = (
                self._home_elev,
                self._home_azim,
                self._home_roll,
            )
        self.ax.clear()
        self._line_to_bead = {}
        tracks = self._tracks
        if tracks is not None and (not tracks.empty):
            for bead_id, traj in tracks.groupby("id"):
                is_sel = self._selected is None or bead_id in self._selected
                col = bead_color(bead_id)
                traj = traj.sort_values("frame")
                (line,) = self.ax.plot(
                    traj["x"].values,
                    traj["y"].values,
                    traj["z"].values,
                    color=col,
                    alpha=0.95 if is_sel else 0.12,
                    linewidth=2.2 if is_sel else 0.8,
                    marker="o",
                    markersize=2.5 if is_sel else 1.0,
                    label=f"Object {bead_id}",
                    picker=True,
                )
                self._line_to_bead[line] = bead_id
                if is_sel:
                    pt = traj[traj["frame"] == self._cur_frame + 1]
                    if not pt.empty:
                        (x0, y0, z0) = (
                            float(pt.iloc[0]["x"]),
                            float(pt.iloc[0]["y"]),
                            float(pt.iloc[0]["z"]),
                        )
                        self.ax.scatter(
                            [x0],
                            [y0],
                            [z0],
                            color=col,
                            s=80,
                            edgecolors="k",
                            linewidths=1.0,
                            depthshade=False,
                        )
                        self.ax.text(
                            x0,
                            y0,
                            z0,
                            f"  {int(bead_id)}: ({x0:.0f}, {y0:.0f}, {z0:.0f})",
                            color=col,
                            fontsize=7,
                            fontweight="bold",
                        )
            self.ax.legend(fontsize=7, ncol=2)
        self.ax.set_xlabel("x (nm)")
        self.ax.set_ylabel("y (nm)")
        self.ax.set_zlabel("z (nm)")
        self.ax.set_title("3D trajectories (drag=rotate, scroll=zoom x/y)")
        self._apply_xy_limits()
        try:
            self.ax.view_init(elev=cur_elev, azim=cur_azim, roll=cur_roll)
        except TypeError:
            self.ax.view_init(elev=cur_elev, azim=cur_azim)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self._update_view_label()


class XYZTimeWidget(QtWidgets.QWidget):
    """Per-bead x, y, z vs frame, with a current-frame cursor.

    Click anywhere to jump to that frame (``framePicked``); click a curve to
    select that bead (``beadPicked``).
    """

    framePicked = QtCore.pyqtSignal(int)
    beadPicked = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(6, 5))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumSize(80, 80)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.canvas)
        self.ax_x = self.fig.add_subplot(3, 1, 1)
        self.ax_y = self.fig.add_subplot(3, 1, 2, sharex=self.ax_x)
        self.ax_z = self.fig.add_subplot(3, 1, 3, sharex=self.ax_x)
        self._axes = (self.ax_x, self.ax_y, self.ax_z)
        self._line_to_bead = {}
        self._cursors = []
        self._tracks = None
        self._selected = None
        self._cur_frame = 0
        self.canvas.mpl_connect("pick_event", self._on_pick)
        self.canvas.mpl_connect("button_press_event", self._on_click)

    def _on_pick(self, event):
        bead = self._line_to_bead.get(event.artist)
        if bead is not None:
            self.beadPicked.emit(int(bead))

    def _on_click(self, event):
        if event.inaxes in self._axes and event.xdata is not None:
            self.framePicked.emit(int(round(event.xdata)) - 1)

    def set_data(self, tracks, selected=None, cur_frame=0):
        self._tracks = tracks
        self._selected = selected
        self._cur_frame = cur_frame
        self._redraw()

    def set_selected(self, selected):
        self._selected = selected
        self._redraw()

    def set_current_frame(self, frame0):
        self._cur_frame = int(frame0)
        self._redraw()

    def _redraw(self):
        for ax in self._axes:
            ax.clear()
        self._line_to_bead = {}
        self._cursors = []
        tracks = self._tracks
        f1 = self._cur_frame + 1
        if tracks is not None and (not tracks.empty):
            for bead_id, traj in tracks.groupby("id"):
                is_sel = self._selected is None or bead_id in self._selected
                col = bead_color(bead_id)
                traj = traj.sort_values("frame")
                a = 0.95 if is_sel else 0.12
                lw = 1.8 if is_sel else 0.7
                row = traj[traj["frame"] == f1]
                for ax, comp in zip(self._axes, ("x", "y", "z")):
                    (line,) = ax.plot(
                        traj["frame"].values,
                        traj[comp].values,
                        color=col,
                        alpha=a,
                        linewidth=lw,
                        marker="o",
                        markersize=2.5 if is_sel else 1.0,
                        label=f"Object {bead_id}",
                        picker=True,
                    )
                    self._line_to_bead[line] = bead_id
                    if is_sel and (not row.empty):
                        val = float(row.iloc[0][comp])
                        ax.plot(
                            [f1],
                            [val],
                            marker="o",
                            color=col,
                            markersize=6,
                            markeredgecolor="k",
                            markeredgewidth=0.7,
                        )
                        ax.annotate(
                            f"{val:.0f}",
                            (f1, val),
                            textcoords="offset points",
                            xytext=(5, 4),
                            fontsize=7,
                            color=col,
                            fontweight="bold",
                        )
        for ax, comp in zip(self._axes, ("x (nm)", "y (nm)", "z (nm)")):
            cur = ax.axvline(f1, color="k", linewidth=1.0, linestyle="--", alpha=0.7)
            self._cursors.append(cur)
            ax.set_ylabel(comp)
            ax.grid(alpha=0.25)
        self.ax_x.set_title(f"Position vs frame  (frame {f1}; click to jump)")
        self.ax_z.set_xlabel("frame")
        self.fig.tight_layout()
        self.canvas.draw_idle()


class BeadTableWidget(QtWidgets.QWidget):
    """A frame-indexed table of each selected bead's x, y, z (nm).

    Rows are frames; columns are grouped per bead as ``id x | id y | id z``.
    The row for the current frame is highlighted and scrolled into view.
    Clicking a row jumps the video to that frame (``framePicked``).

    Shift/Ctrl-selecting bead cells and right-clicking removes their detections
    as one manual-cleansing update; the MSD is then recomputed by the main
    window. Reports are exported through the workbench's HTML export actions.
    """

    framePicked = QtCore.pyqtSignal(int)
    pointRemoved = QtCore.pyqtSignal(int, int)
    pointsRemoved = QtCore.pyqtSignal(object)
    undoRemove = QtCore.pyqtSignal()
    autoRemoveRequested = QtCore.pyqtSignal()
    recalcRequested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tracks = None
        self._selected = None
        self._cur_frame = 0
        self._frames: List[int] = []
        self._beads: List[int] = []
        self._highlighted_row = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        self.title = QtWidgets.QLabel("Per-frame x / y / z (nm)")
        self.title.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.title)
        hint = QtWidgets.QLabel(
            "Select object cells with Shift/Ctrl, then right-click to remove all selected detections in one update."
        )
        hint.setStyleSheet("color: gray; font-size: 10px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectItems)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.verticalHeader().setDefaultSectionSize(18)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self.table)
        undo_row = QtWidgets.QHBoxLayout()
        self.undo_btn = QtWidgets.QPushButton("↩ Undo remove")
        self.undo_btn.setToolTip("Restore the most recently removed detection.")
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self.undoRemove)
        self.auto_btn = QtWidgets.QPushButton("✂ Auto remove jumps")
        self.auto_btn.setToolTip(
            "Automatically remove sudden-jump outliers from each object's smooth\nx/y/z motion (points whose deviation from the local median path is\nfar larger than the track's typical frame-to-frame movement).\nRemoved points can be restored with Undo."
        )
        self.auto_btn.clicked.connect(self.autoRemoveRequested)
        undo_row.addWidget(self.undo_btn)
        undo_row.addWidget(self.auto_btn)
        undo_row.addStretch(1)
        layout.addLayout(undo_row)
        self.recalc_btn = QtWidgets.QPushButton("↻ Recalculate (fill gaps + MSD)")
        self.recalc_btn.setToolTip(
            "Fill each object's missing frames by interpolation and hold endpoints\nto extend every track to all video frames, then recompute absolute MSD.\nPositions without saved cell transforms are excluded from relative MSD.\nUse Re-register + relative MSD to compute missing transforms.\nInterpolated positions are not new observations; this clears removal Undo."
        )
        self.recalc_btn.clicked.connect(self.recalcRequested)
        layout.addWidget(self.recalc_btn)

    def set_undo_enabled(self, enabled: bool, count: int = 0):
        self.undo_btn.setEnabled(bool(enabled))
        if enabled and count:
            self.undo_btn.setText("↩ Undo remove ({0})".format(int(count)))
        else:
            self.undo_btn.setText("↩ Undo remove")

    def _bead_for_column(self, col: int) -> Optional[int]:
        if col <= 0 or not self._beads:
            return None
        idx = (col - 1) // 3
        if 0 <= idx < len(self._beads):
            return int(self._beads[idx])
        return None

    def _on_cell_clicked(self, row, _col):
        if 0 <= row < len(self._frames):
            self.framePicked.emit(self._frames[row] - 1)

    def _on_context_menu(self, pos):
        item = self.table.itemAt(pos)
        if item is None:
            return
        (row, col) = (item.row(), item.column())
        bead = self._bead_for_column(col)
        if bead is None or not 0 <= row < len(self._frames):
            return
        if not item.isSelected():
            self.table.clearSelection()
            item.setSelected(True)
        ordered_points = self._selected_detection_points()
        if not ordered_points:
            return
        menu = QtWidgets.QMenu(self)
        if len(ordered_points) == 1:
            (selected_bead, frame1) = ordered_points[0]
            text = "Remove detection: Object {0} @ frame {1}".format(
                selected_bead, frame1
            )
        else:
            text = "Remove {0} selected detections".format(len(ordered_points))
        act = menu.addAction(text)
        chosen = menu.exec_(self.table.viewport().mapToGlobal(pos))
        if chosen == act:
            if len(ordered_points) == 1:
                self.pointRemoved.emit(*ordered_points[0])
            else:
                self.pointsRemoved.emit(ordered_points)

    def _selected_detection_points(self):
        points = set()
        for selected in self.table.selectedItems():
            selected_bead = self._bead_for_column(selected.column())
            selected_row = selected.row()
            if (
                selected_bead is not None
                and 0 <= selected_row < len(self._frames)
                and selected.text().strip()
            ):
                points.add((int(selected_bead), int(self._frames[selected_row])))
        return sorted(points, key=lambda value: (value[1], value[0]))

    def set_data(self, tracks, selected=None, cur_frame=0):
        self._tracks = tracks
        self._selected = selected
        self._cur_frame = cur_frame
        self._rebuild()

    def set_selected(self, selected):
        self._selected = selected
        self._rebuild()

    def set_current_frame(self, frame0):
        self._cur_frame = int(frame0)
        self._highlight_current()

    def _visible_beads(self) -> List[int]:
        if self._tracks is None or self._tracks.empty:
            return []
        ids = sorted(self._tracks["id"].unique().tolist())
        if self._selected is None:
            return ids
        return [b for b in ids if b in self._selected]

    def _rebuild(self):
        self.table.clear()
        self._highlighted_row = None
        tracks = self._tracks
        if tracks is None or tracks.empty:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        beads = self._visible_beads()
        self._beads = beads
        all_frames = sorted((int(f) for f in tracks["frame"].unique()))
        self._frames = all_frames
        headers = ["frame"]
        for b in beads:
            headers += [f"{b}·x", f"{b}·y", f"{b}·z"]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(all_frames))
        lut = {}
        for b in beads:
            g = tracks[tracks["id"] == b]
            for _, r in g.iterrows():
                lut[b, int(r["frame"])] = (r["x"], r["y"], r["z"])
        for ri, f1 in enumerate(all_frames):
            it = QtWidgets.QTableWidgetItem(str(f1))
            it.setTextAlignment(QtCore.Qt.AlignCenter)
            self.table.setItem(ri, 0, it)
            ci = 1
            for b in beads:
                col = bead_color(b)
                qcol = QColor.fromRgbF(col[0], col[1], col[2])
                vals = lut.get((b, f1))
                for k in range(3):
                    txt = "" if vals is None else f"{vals[k]:.0f}"
                    cell = QtWidgets.QTableWidgetItem(txt)
                    cell.setTextAlignment(QtCore.Qt.AlignCenter)
                    cell.setForeground(qcol)
                    self.table.setItem(ri, ci, cell)
                    ci += 1
        self.table.resizeColumnsToContents()
        self._highlight_current()

    def _highlight_current(self):
        if not self._frames:
            return
        target = self._cur_frame + 1
        try:
            row = self._frames.index(target)
        except ValueError:
            below = [i for (i, f) in enumerate(self._frames) if f <= target]
            row = below[-1] if below else 0
        if self._highlighted_row is not None:
            for col in range(self.table.columnCount()):
                previous = self.table.item(self._highlighted_row, col)
                if previous is not None:
                    previous.setData(QtCore.Qt.BackgroundRole, None)
        for col in range(self.table.columnCount()):
            current = self.table.item(row, col)
            if current is not None:
                current.setBackground(QColor(255, 248, 205))
        self._highlighted_row = row
        self.table.scrollToItem(
            self.table.item(row, 0), QtWidgets.QAbstractItemView.PositionAtCenter
        )
