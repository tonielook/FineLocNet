"""PSF preview, track review, cell-registration, and ensemble views."""

import cv2
import numpy as np
import pandas as pd
from PyQt5 import QtCore, QtWidgets
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from . import _widgets as widgets
from .roi import ROI_SIZE, Roi
from .modality import preview_channel_limits, normalize_preview_channel
from ._registration_options import (
    get_registration_options,
    get_default_registration_options,
    set_registration_options,
)
from .registration import (
    DEFAULT_WINDOW_SIZE_PX,
    DEFAULT_MAX_SHIFT_PX,
    DEFAULT_DNA_MASK_RADIUS_PX,
)

CELL_MOTION_COLOR = "#00d8ff"


class VideoWidget(widgets.DualVideoWidget):
    """Viewer with explicit channel and trajectory controls."""

    registrationSettingsRequested = QtCore.pyqtSignal()
    registrationRunRequested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        self._shutting_down = False
        super().__init__(parent)
        self.dna_stack = None
        self.cell_stack = None
        self.relative_tracks = None
        self.cell_motion = None
        self.active_dna_id = None
        self._channel_limits = {}
        self._dna_channel_name = "Object"
        self._cell_channel_name = "cell"
        self.channel_combo = QtWidgets.QComboBox()
        self.channel_combo.addItem("Object channel (red display)", "dna")
        self.channel_combo.addItem("Cell channel (green display)", "cell")
        self.channel_combo.addItem("Merged object + cell", "merged")
        self.channel_combo.addItem(
            "Cell-stabilized merged (after registration)", "stabilized"
        )
        self.channel_combo.setToolTip(
            "Choose the raw image shown in both preview panes. Color indicates the analysis role, not the microscope's saved LUT."
        )
        self.channel_combo.currentIndexChanged.connect(self._on_channel_mode_changed)
        self.overlay_combo = QtWidgets.QComboBox()
        self.overlay_combo.addItem("Absolute object / ROI overlay", "absolute")
        self.overlay_combo.addItem("Cell-relative object overlay", "relative")
        self.overlay_combo.setToolTip(
            "The right pane can show absolute inference tracks or object movement after local cell motion is removed."
        )
        self.overlay_combo.currentIndexChanged.connect(self._on_overlay_mode_changed)
        self.info_button = QtWidgets.QToolButton()
        self.info_button.setText("(i)")
        self.info_button.setToolTip(
            "Explain channel colors, overlays, and ROI editing."
        )
        self.info_button.clicked.connect(self._show_viewer_info)
        self.registration_debug_button = QtWidgets.QToolButton()
        self.registration_debug_button.setText("Registration debug")
        self.registration_debug_button.setCheckable(True)
        self.registration_debug_button.setEnabled(False)
        self.registration_debug_button.setToolTip(
            "Overlay the fixed search window, reference template, matched current region, DNA masks, and frame-level registration QC."
        )
        self.registration_debug_button.toggled.connect(
            self._on_registration_debug_toggled
        )
        self.registration_info_button = QtWidgets.QToolButton()
        self.registration_info_button.setText("(i)")
        self.registration_info_button.setToolTip(
            "Explain the registration model, overlays, parameters, and QC."
        )
        self.registration_info_button.clicked.connect(self._show_registration_info)
        self.registration_settings_button = QtWidgets.QToolButton()
        self.registration_settings_button.setText("Registration settings...")
        self.registration_settings_button.setToolTip(
            "Choose the registration evidence and parameters used by the next Process or Re-track operation."
        )
        self.registration_settings_button.clicked.connect(
            lambda _checked=False: self.registrationSettingsRequested.emit()
        )
        self.registration_run_button = QtWidgets.QToolButton()
        self.registration_run_button.setText("Re-register + relative MSD")
        self.registration_run_button.setToolTip(
            "Reuse the current saved object tracks and registration settings to recalculate cell motion, relative tracks, and relative MSD."
        )
        self.registration_run_button.clicked.connect(
            lambda _checked=False: self.registrationRunRequested.emit()
        )
        self._set_relative_option_enabled(False)
        self.roi_move_button = QtWidgets.QToolButton()
        self.roi_move_button.setText("Move")
        self.roi_move_button.setCheckable(True)
        self.roi_inspect_button = QtWidgets.QToolButton()
        self.roi_inspect_button.setText("Inspect")
        self.roi_inspect_button.setCheckable(True)
        self.roi_inspect_button.setChecked(True)
        self.roi_add_button = QtWidgets.QToolButton()
        self.roi_add_button.setText("Add")
        self.roi_add_button.setCheckable(True)
        self.roi_remove_button = QtWidgets.QToolButton()
        self.roi_remove_button.setText("Remove")
        self.roi_remove_button.setCheckable(True)
        self.roi_mode_group = QtWidgets.QButtonGroup(self)
        self.roi_mode_group.setExclusive(True)
        for button in (
            self.roi_inspect_button,
            self.roi_move_button,
            self.roi_add_button,
            self.roi_remove_button,
        ):
            self.roi_mode_group.addButton(button)
        self.roi_mode_group.buttonClicked.connect(self._activate_roi_mode)
        self.roi_move_button.setToolTip("Drag an existing ROI in the right preview.")
        self.roi_add_button.setToolTip(
            "Click the right preview to add a 176 x 176 ROI."
        )
        self.roi_remove_button.setToolTip(
            "Click an ROI in the right preview to remove it."
        )
        selector_row = QtWidgets.QHBoxLayout()
        selector_row.addWidget(QtWidgets.QLabel("Image:"))
        selector_row.addWidget(self.channel_combo, 1)
        selector_row.addWidget(self.info_button)
        selector_row.addSpacing(12)
        selector_row.addWidget(QtWidgets.QLabel("Right overlay:"))
        selector_row.addWidget(self.overlay_combo, 1)
        self.layout().insertLayout(0, selector_row)
        registration_row = QtWidgets.QHBoxLayout()
        registration_row.addWidget(QtWidgets.QLabel("Cell movement:"))
        registration_row.addWidget(self.registration_debug_button)
        registration_row.addWidget(self.registration_run_button)
        registration_row.addWidget(self.registration_settings_button)
        registration_row.addWidget(self.registration_info_button)
        registration_row.addStretch(1)
        self.layout().insertLayout(1, registration_row)
        self._registration_widgets = [
            registration_row.itemAt(index).widget()
            for index in range(registration_row.count())
            if registration_row.itemAt(index).widget() is not None
        ]
        self.roi_controls = QtWidgets.QGroupBox("2. Object ROIs (176 x 176)")
        roi_layout = QtWidgets.QVBoxLayout(self.roi_controls)
        roi_row = QtWidgets.QHBoxLayout()
        roi_row.addWidget(self.roi_inspect_button)
        roi_row.addWidget(self.roi_move_button)
        roi_row.addWidget(self.roi_add_button)
        roi_row.addWidget(self.roi_remove_button)
        roi_row.addStretch(1)
        roi_layout.addLayout(roi_row)
        self.layout().insertWidget(2, self.roi_controls)
        self.canvas.mpl_connect("resize_event", self._layout_previews)
        self._layout_previews()

    def _layout_previews(self, _event=None):
        if self._shutting_down:
            return
        width, height = self.fig.bbox.width, self.fig.bbox.height
        margin, gap = 12.0 / width, 24.0 / width
        pane_width = (1.0 - 2 * margin - gap) / 2
        bottom = 8.0 / height
        pane_height = max(1.0 / height, 1.0 - 48.0 / height)
        for axis, x in (
            (self.ax_raw, margin),
            (self.ax_ovl, margin + pane_width + gap),
        ):
            axis.set_position((x, bottom, pane_width, pane_height))

    def set_active_dna_id(self, identifier):
        self.active_dna_id = int(identifier) if identifier is not None else None
        self.draw_frame()

    def _show_viewer_info(self):
        QtWidgets.QMessageBox.information(
            self,
            "PSF viewer",
            "Object is the neutral label for each tracked target, whether a bead, DNA locus or another emitter. The object channel used for ROI detection and inference is displayed in red; the cell-reference view is green. Merged mode shows separate channels together.\n\nRegistration compares each frame with its first-frame reference. Dual-channel registration normally uses 80% cell structure and 20% masked object-channel evidence. A shared single-channel reference instead uses one image with tracked spots replaced from unmasked surrounding background; it does not duplicate channel evidence. With Cell reference None, only absolute analysis is available. Translation, rigid and affine models are available; Affine is the default.\n\nThe right pane shows absolute object/ROI results or the cell-relative path. A yellow x is the absolute object position, a cyan diamond/path is the local-cell anchor, and the object-colored circle/path is relative motion.\n\nUse the left Object ROIs controls: Move and drag a box, Add and click a new center, or Remove and click a box in the right preview. Edits are saved automatically. Object IDs, colors and ensemble inclusion remain stable.",
        )

    def _show_registration_info(self):
        options = get_registration_options()
        evidence = (
            "cell-dominant dual-channel (80% cell + 20% DNA)"
            if float(options["dna_weight"]) > 0
            else "cell cell-channel only"
        )
        shared_reference = getattr(self, "_shared_reference", False)
        if shared_reference:
            evidence = "Single-channel image (tracked DNA masked; one evidence source)"
        transform_model = str(options["transform_model"])
        current_settings = "<table cellspacing='4'><tr><td><b>Evidence</b></td><td>{0}</td></tr><tr><td><b>Transform</b></td><td>{1}</td></tr><tr><td><b>Window</b></td><td>{2} x {2} px</td></tr><tr><td><b>Maximum translation</b></td><td>{3} px</td></tr><tr><td><b>DNA mask radius</b></td><td>{4} px</td></tr><tr><td><b>Minimum score</b></td><td>{5:.2f}</td></tr><tr><td><b>Maximum transform disagreement</b></td><td>{6:.1f} px</td></tr><tr><td><b>Maximum rotation</b></td><td>{7:.1f}&deg;</td></tr><tr><td><b>Maximum angle disagreement</b></td><td>{8:.1f}&deg;</td></tr><tr><td><b>Maximum scale change</b></td><td>{9:.1f}%</td></tr><tr><td><b>Maximum shear</b></td><td>{10:.1f}%</td></tr></table>".format(
            evidence,
            transform_model,
            int(options["window_size_px"]),
            int(options["max_shift_px"]),
            int(options["dna_mask_radius_px"]),
            float(options["min_registration_score"]),
            float(options["max_channel_disagreement_px"]),
            float(options["max_rotation_deg"]),
            float(options["max_channel_angle_disagreement_deg"]),
            100.0 * float(options["max_scale_change"]),
            100.0 * float(options["max_shear"]),
        )
        pages = [
            (
                "Implementation",
                "\n                <h2>Registration software stack</h2>\n                <p>The registration workflow is a FineLocNet Workbench implementation that\n                combines established numerical/image-registration libraries.\n                The low-level optimizers were not reimplemented from scratch.</p>\n                <table cellspacing='6' border='1' cellpadding='5'>\n                  <tr><th>Part</th><th>Implementation</th></tr>\n                  <tr>\n                    <td>TIFF access</td>\n                    <td><code>tifffile</code> memory mapping and FineLocNet Workbench channel/\n                    metadata handling.</td>\n                  </tr>\n                  <tr>\n                    <td>Gaussian preprocessing and DNA spot masking</td>\n                    <td>SciPy <code>gaussian_filter</code>, with masking,\n                    background replacement, normalization, and parameters\n                    written in FineLocNet Workbench.</td>\n                  </tr>\n                  <tr>\n                    <td>Translation correlation surface</td>\n                    <td>scikit-image <code>match_template</code> computes\n                    normalized template correlation. FineLocNet Workbench creates the search\n                    template, combines channel surfaces, selects the peak, and\n                    performs its own quadratic subpixel peak refinement.</td>\n                  </tr>\n                  <tr>\n                    <td>Rigid and Affine optimization</td>\n                    <td>OpenCV <code>cv2.findTransformECC</code> implements the\n                    established Enhanced Correlation Coefficient optimizer.\n                    OpenCV solves the Euclidean or Affine matrix parameters.</td>\n                  </tr>\n                  <tr>\n                    <td>Stabilized image resampling</td>\n                    <td>OpenCV <code>cv2.warpAffine</code>.</td>\n                  </tr>\n                  <tr>\n                    <td>Workflow around the optimizers</td>\n                    <td>Written specifically in FineLocNet Workbench: fixed-reference patch\n                    selection, DNA masking, cell/DNA weighting, Translation\n                    initialization, separate QC fits, transform decomposition,\n                    biological safety bounds, invalid-frame handling, CSV/meta\n                    persistence, inverse DNA-coordinate transformation, relative\n                    MSD filtering, and all debug overlays.</td>\n                  </tr>\n                </table>\n                <h3>Source organization</h3>\n                <p><code>registration.py</code> contains preprocessing,\n                Translation matching, OpenCV ECC integration, QC, inverse\n                coordinate mapping, and Relative MSD. <code>app.py</code> and <code>viewer.py</code>\n                contains settings, explanations, transformed playback, and\n                registration-debug visualization. <code>pipeline.py</code>\n                passes selected settings into registration and re-runs Relative\n                MSD.</p>\n                <p>Therefore Rigid/Affine are not a newly invented optimizer:\n                they use OpenCV's tested ECC implementation. The way it is\n                constrained and applied to this dual-channel DNA/cell problem is\n                custom FineLocNet Workbench code.</p>\n                <h3>Primary references</h3>\n                <ul>\n                  <li><a href='https://docs.opencv.org/4.x/dc/d6b/group__video__track.html'>\n                  OpenCV findTransformECC / computeECC API</a></li>\n                  <li><a href='https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html'>\n                  OpenCV geometric image transformations / warpAffine API</a></li>\n                  <li><a href='https://doi.org/10.1109/TPAMI.2008.113'>\n                  Evangelidis and Psarakis (2008), Parametric Image Alignment\n                  Using Enhanced Correlation Coefficient Maximization</a></li>\n                  <li><a href='https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.match_template'>\n                  scikit-image match_template API</a></li>\n                  <li><a href='https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.gaussian_filter.html'>\n                  SciPy gaussian_filter API</a></li>\n                </ul>\n                ",
            ),
            (
                "Overview",
                "\n                <h2>Registration target and reference</h2>\n                <p>The app registers a <b>local image patch around each DNA\n                track</b>. It does not segment a complete cell and does not\n                identify a biological cell boundary.</p>\n                <p>For each track, its first tracked frame is the fixed\n                reference. Every later frame is compared directly with this\n                first frame. Transforms are therefore not accumulated\n                frame-to-frame.</p>\n                <h3>Current settings</h3>\n                {settings}\n                <h3>Shared image preparation</h3>\n                <ol>\n                  <li>Extract one square cell patch and one DNA patch, centered\n                  on the DNA track's first-frame position. The patch size is the\n                  Registration window.</li>\n                  <li>Before DNA registration, replace circular regions around\n                  all tracked DNA spots with a Gaussian-smoothed local\n                  background. This prevents the moving DNA PSF from pulling the\n                  estimated cell transform.</li>\n                  <li>For each patch, apply Gaussian smoothing with\n                  &sigma;=1 px, subtract a broad Gaussian background with\n                  &sigma;=16 px, subtract the mean, and divide by the standard\n                  deviation.</li>\n                  <li>In dual-channel mode, combine the normalized evidence as\n                  0.80 x cell + 0.20 x masked DNA. cell is deliberately the\n                  dominant cell-structure signal.</li>\n                </ol>\n                <p>The four displayed corners are the corners of one reference\n                square after applying the single transform fitted from image\n                intensities throughout the registration region. They are not\n                independently tracked features.</p>\n                ".format(
                    settings=current_settings
                ),
            ),
            (
                "Translation",
                "\n                <h2>Translation: x/y displacement only</h2>\n                <p>This is the original stable method. It assumes that every\n                pixel in the local cell patch moves by the same horizontal and\n                vertical displacement. Rotation, scale, and shear are fixed.</p>\n                <h3>Exact procedure</h3>\n                <ol>\n                  <li>Remove a border equal to Maximum shift from all four sides\n                  of the preprocessed reference patch. The remaining central\n                  area is the template. Its size is\n                  <code>window - 2 x maximum shift</code>.</li>\n                  <li>Slide that entire template over the preprocessed current\n                  patch using normalized template correlation. This produces\n                  one correlation value for every allowed x/y displacement.</li>\n                  <li>Compute separate correlation surfaces for cell and\n                  masked DNA, then form the weighted joint surface:\n                  <code>0.80 x cell + 0.20 x DNA</code>.</li>\n                  <li>Select the highest point on the joint surface. Fit a\n                  one-dimensional quadratic around the peak in x and y to obtain\n                  subpixel displacement.</li>\n                </ol>\n                <p>The fitted transform matrix is\n                <code>[[1, 0, dx], [0, 1, dy]]</code>. The green box stays a\n                square and moves without rotating.</p>\n                <p>The Translation score is the normalized-correlation value at\n                the selected peak. Separate cell and DNA peaks are also found\n                for channel-disagreement QC.</p>\n                ",
            ),
            (
                "Rigid",
                "\n                <h2>Rigid: translation plus rotation</h2>\n                <p>Rigid maximizes agreement of the <b>preprocessed intensity\n                texture over the central registration region</b>. The corners\n                are not tracked and no separate corner patches are used.</p>\n                <h3>Exact procedure</h3>\n                <ol>\n                  <li>Run the complete Translation method first. Its dx/dy\n                  result initializes the rigid transform, which makes\n                  optimization more reliable.</li>\n                  <li>Build the normalized cell, masked-DNA, and 80/20 joint\n                  images described in Overview.</li>\n                  <li>Run OpenCV <code>findTransformECC</code> with the\n                  Euclidean motion model. The optimizer changes three\n                  parameters: x translation, y translation, and one rotation\n                  angle.</li>\n                  <li>ECC iteratively warps the current image and maximizes the\n                  Enhanced Correlation Coefficient against the fixed reference.\n                  The central valid region is used; the outer Maximum-shift\n                  margin is masked out.</li>\n                  <li>Run the same rigid refinement on cell alone for QC. A\n                  masked-DNA-only refinement is retained as an additional\n                  diagnostic, but the joint-versus-cell comparison determines\n                  rigid transform agreement.</li>\n                </ol>\n                <p>The 2x3 matrix has a 2x2 rotation block and a translation\n                column. Lengths and right angles are preserved. The green box\n                rotates as one rigid square; its four cyan trails are generated\n                by applying this same matrix to its four corners.</p>\n                ",
            ),
            (
                "Affine",
                "\n                <h2>Affine: translation, rotation, scale, and shear</h2>\n                <p>Affine also optimizes correlation over the\n                <b>whole central image region</b>. It does not divide the box\n                into four independently tracked corner patches.</p>\n                <h3>Exact procedure</h3>\n                <ol>\n                  <li>Run Translation first to initialize x/y displacement.</li>\n                  <li>Run OpenCV <code>findTransformECC</code> with the Affine\n                  motion model on the 80/20 joint normalized image.</li>\n                  <li>The optimizer estimates six matrix values: four values in\n                  a general 2x2 linear transform plus two translations.</li>\n                  <li>The 2x2 block is decomposed for reporting into rotation,\n                  x scale, y scale, and shear. Determinant, scale, shear, and\n                  rotation bounds are then checked.</li>\n                  <li>As with Rigid, a cell-only affine fit supplies the primary\n                  transform-agreement QC comparison.</li>\n                </ol>\n                <p>An affine transform can turn a square into a rectangle,\n                rotated rectangle, or slanted parallelogram. Opposite sides\n                remain parallel. It <b>cannot</b> create a true projective\n                trapezoid with converging opposite edges.</p>\n                <p>Affine is intended only as a bounded local approximation to\n                stretch/shear during cell curling. It is not a physical\n                non-rigid cell model. Larger deformation freedom can subtract\n                genuine intracellular DNA motion, so inspect the debug overlay\n                and compare Relative MSD with Translation/Rigid.</p>\n                ",
            ),
            (
                "ECC optimizer",
                "\n                <h2>Enhanced Correlation Coefficient optimization</h2>\n                <p>Rigid and Affine refinement use OpenCV\n                <code>cv2.findTransformECC</code>, an implementation of the\n                area-based Enhanced Correlation Coefficient (ECC) image\n                alignment algorithm. Area-based means that the optimizer uses\n                image intensities throughout the valid registration region,\n                rather than detecting and matching a small set of feature\n                points.</p>\n                <h3>Optimization objective</h3>\n                <p>For reference image T, current image I, and transform W(p),\n                the objective is:</p>\n                <p style='margin-left:20px;'>\n                <code>p* = arg max ECC(T(x), I(W(x; p)))</code></p>\n                <p>The enhanced correlation objective is designed to be less\n                sensitive to a global linear intensity change between images\n                than raw squared-pixel error. It still requires shared spatial\n                texture and a sufficiently accurate initial alignment.</p>\n                <h3>Inputs used by FineLocNet Workbench</h3>\n                <table cellspacing='5' border='1' cellpadding='4'>\n                  <tr><td>Template image</td><td>Fixed first-frame normalized\n                  patch.</td></tr>\n                  <tr><td>Input image</td><td>Normalized patch from the current\n                  frame.</td></tr>\n                  <tr><td>Initial matrix</td><td>The complete Translation\n                  result, not an identity guess.</td></tr>\n                  <tr><td>Motion type</td><td><code>MOTION_EUCLIDEAN</code>\n                  for Rigid or <code>MOTION_AFFINE</code> for Affine.</td></tr>\n                  <tr><td>Valid-pixel mask</td><td>The central region; the outer\n                  Maximum-shift margin is excluded.</td></tr>\n                  <tr><td>ECC Gaussian filter</td><td>5 x 5 pixels, passed as\n                  <code>gaussFiltSize=5</code>.</td></tr>\n                  <tr><td>Stopping rule</td><td>At most 100 iterations, or when\n                  the ECC increment is below <code>1e-5</code>.</td></tr>\n                </table>\n                <h3>Iteration concept</h3>\n                <ol>\n                  <li>Warp the current image toward the fixed reference using\n                  the current parameter estimate.</li>\n                  <li>Evaluate the intensity correlation and spatial image\n                  gradients over valid pixels.</li>\n                  <li>Use the selected motion model's Jacobian to estimate a\n                  parameter update that increases ECC.</li>\n                  <li>Update the 2x3 matrix and repeat until the iteration or\n                  ECC-increment stopping criterion is met.</li>\n                </ol>\n                <p>OpenCV performs these numerical iterations. FineLocNet Workbench supplies\n                the images, mask, initial matrix, model, and criteria.</p>\n                <h3>Joint and QC fits</h3>\n                <ol>\n                  <li>Fit the selected transform to the 80/20 joint image. This\n                  matrix is used for cell correction.</li>\n                  <li>Fit cell alone, initialized by the joint matrix. This is\n                  the primary structural QC comparison.</li>\n                  <li>When DNA evidence is enabled, fit masked DNA alone as an\n                  additional diagnostic.</li>\n                </ol>\n                <p>The configured rotation, scale, and shear limits are\n                post-fit biological/QC bounds. OpenCV is not silently clamping\n                the matrix during optimization; FineLocNet Workbench marks a converged result\n                invalid if it exceeds those bounds.</p>\n                <h3>Displayed score</h3>\n                <p>OpenCV returns its final ECC objective for convergence.\n                FineLocNet Workbench then warps the preprocessed images with the fitted matrix\n                and recomputes normalized correlation over the central region.\n                Those recomputed joint/cell/DNA values are the J/C/D scores\n                displayed and stored for consistent QC.</p>\n                ",
            ),
            (
                "Warping",
                "\n                <h2>Affine matrices, image warping, and DNA coordinates</h2>\n                <h3>Matrix direction</h3>\n                <p>The stored 2x3 matrix maps a point in the first-frame\n                reference patch to the corresponding point in the current\n                patch:</p>\n                <p style='margin-left:20px;'>\n                <code>[x_current, y_current]^T =\n                A [x_reference, y_reference]^T + t</code></p>\n                <p>Translation fixes A to identity. Rigid constrains A to a\n                rotation. Affine allows a general non-singular 2x2 A.</p>\n                <h3>Stabilized image generation</h3>\n                <p>Rigid and Affine playback calls:</p>\n                <p style='margin-left:20px;'>\n                <code>cv2.warpAffine(current, W, output_size,<br>\n                &nbsp;INTER_LINEAR | WARP_INVERSE_MAP,<br>\n                &nbsp;borderMode=BORDER_REFLECT)</code></p>\n                <p><code>WARP_INVERSE_MAP</code> means that each pixel in the\n                destination reference image is mapped through W to find the\n                location sampled from the current source image. This is the\n                sampling direction required to make the current frame look like\n                the fixed reference.</p>\n                <ul>\n                  <li><b>INTER_LINEAR</b> uses bilinear interpolation from the\n                  four neighboring source pixels.</li>\n                  <li><b>BORDER_REFLECT</b> supplies reflected pixels if a\n                  transformed sample falls beyond an image edge.</li>\n                  <li>Both DNA and cell are warped by the same matrix, preserving\n                  their channel alignment.</li>\n                </ul>\n                <p>Translation playback retains the faster no-resampling path:\n                the Matplotlib image extent is shifted by -dx/-dy.</p>\n                <h3>Relative DNA coordinates</h3>\n                <p>Scientific coordinates are not read from the resampled\n                display image. FineLocNet Workbench numerically solves the inverse matrix:</p>\n                <p style='margin-left:20px;'>\n                <code>p_reference = A^-1 (p_current - t)</code></p>\n                <p>The calculation is performed in local patch pixels and then\n                converted back to global nanometres. This avoids interpolation\n                error in the DNA coordinates. Relative z is unchanged.</p>\n                <h3>Debug geometry</h3>\n                <p>The four green-box corners are reference-template\n                coordinates multiplied by W. Their cyan histories repeat this\n                multiplication for every previous frame. The corner paths\n                therefore visualize matrix geometry only; they are not inputs\n                to ECC.</p>\n                ",
            ),
            (
                "QC and outputs",
                "\n                <h2>Scores, QC, and relative coordinates</h2>\n                <h3>Score interpretation</h3>\n                <p>Scores are correlation coefficients, approximately from -1\n                to 1. A value near 1 means the aligned background-subtracted\n                texture is very similar; 0 means no useful linear correlation;\n                negative values indicate opposing texture. A score is not a\n                probability and not neural-network confidence.</p>\n                <ul>\n                  <li><b>J</b>: joint 80/20 aligned-image score.</li>\n                  <li><b>C</b>: cell aligned with the selected joint transform.</li>\n                  <li><b>D</b>: masked DNA aligned with the selected joint transform.</li>\n                </ul>\n                <p>Translation obtains J from the weighted template-correlation\n                peak. Rigid and Affine report normalized aligned-image\n                correlation after ECC optimization.</p>\n                <h3>Invalid-frame criteria</h3>\n                <ul>\n                  <li>Joint or cell score is below Minimum score.</li>\n                  <li>The transform reaches the translation search boundary.</li>\n                  <li>The joint transform differs too much from the primary\n                  cell-only transform in center displacement or angle.</li>\n                  <li>Rigid/Affine rotation exceeds its configured bound.</li>\n                  <li>Affine scale or shear exceeds its configured bound, the\n                  determinant is non-positive, or the transformed template\n                  leaves the registration patch.</li>\n                  <li>ECC does not converge.</li>\n                </ul>\n                <p>Invalid transforms remain in <code>cell_motion.csv</code> for\n                diagnosis, but frame pairs containing invalid registration are\n                excluded from Relative MSD.</p>\n                <h3>Relative DNA coordinate calculation</h3>\n                <p>The absolute DNA x/y coordinate is converted to local patch\n                coordinates and inverse-transformed through the fitted 2x3 cell\n                matrix into the first-frame reference system. Translation\n                therefore subtracts dx/dy; Rigid additionally removes rotation;\n                Affine additionally removes fitted scale/shear. Relative z is\n                unchanged because the cell channel has no axial measurement.</p>\n                <h3>Debug-overlay elements</h3>\n                <ul>\n                  <li>White dashed: full extracted registration window.</li>\n                  <li>Magenta dotted: central reference template.</li>\n                  <li>Green/orange: that one template transformed by the fitted\n                  matrix; orange means QC invalid.</li>\n                  <li>Four cyan paths: history of the transformed template\n                  corners. They visualize one matrix, not four trackers.</li>\n                  <li>Magenta circles: DNA DNA regions replaced before\n                  registration.</li>\n                </ul>\n                <p>Cell-stabilized playback inverse-warps both channels with the\n                selected transform. Correct alignment should make the local cell\n                texture and current green box approximately stationary relative\n                to the reference.</p>\n                ",
            ),
        ]
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Cell registration: exact implementation")
        dialog.resize(940, 760)
        layout = QtWidgets.QVBoxLayout(dialog)
        tabs = QtWidgets.QTabWidget()
        for title, html in pages:
            browser = QtWidgets.QTextBrowser()
            browser.setOpenExternalLinks(True)
            if shared_reference:
                html = (
                    "<h2>This video: shared single-channel reference</h2>"
                    "<p>The same physical image supplies object detections and registration "
                    "texture. All tracked DNA spots are replaced from unmasked surrounding "
                    "background in both reference and moving patches. Insufficient remaining "
                    "contrast raises an error or an explicitly invalid transform, not zero motion.</p>"
                    "<p>The primary score C and registration score J describe that one image. "
                    "A separate DNA score D and channel-disagreement checks are unavailable. "
                    "The dual-channel 80/20 descriptions and channel comparisons below apply "
                    "only to recordings with two different channels. XY transform bounds and "
                    "QC still apply; z is unchanged.</p>"
                ) + html
            browser.setHtml(html)
            tabs.addTab(browser, title)
        tabs.insertTab(
            max(0, tabs.count() - 1),
            self._registration_visual_examples(),
            "Visual examples",
        )
        layout.addWidget(tabs, 1)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec_()

    def _registration_visual_examples(self):
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(content)
        explanation = QtWidgets.QLabel(
            "Generated examples illustrate the transform geometry and the sampling direction used for stabilized playback. They are diagrams, not measurements from the selected video."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        geometry_figure = Figure(figsize=(9, 7))
        geometry_canvas = FigureCanvas(geometry_figure)
        geometry_canvas.setMinimumHeight(520)
        reference = np.asarray([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
        angle = np.radians(25.0)
        transforms = [
            (
                "Translation",
                np.eye(2),
                np.asarray([0.45, 0.2]),
                "same size and orientation",
            ),
            (
                "Rigid",
                np.asarray(
                    [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
                ),
                np.asarray([0.3, 0.15]),
                "translation + rotation",
            ),
            (
                "Affine",
                np.asarray([[1.15, 0.3], [0.08, 0.75]]),
                np.asarray([0.22, 0.12]),
                "rotation/stretch/shear",
            ),
        ]
        for index, (title, linear, translation, subtitle) in enumerate(
            transforms, start=1
        ):
            axis = geometry_figure.add_subplot(2, 2, index)
            transformed = reference.dot(linear.T) + translation
            reference_closed = np.vstack([reference, reference[0]])
            transformed_closed = np.vstack([transformed, transformed[0]])
            axis.plot(
                reference_closed[:, 0],
                reference_closed[:, 1],
                ":",
                color="#cc33cc",
                linewidth=2,
                label="reference template",
            )
            axis.plot(
                transformed_closed[:, 0],
                transformed_closed[:, 1],
                "-",
                color="#22aa55",
                linewidth=2,
                label="matched region",
            )
            for source, target in zip(reference, transformed):
                axis.plot(
                    [source[0], target[0]],
                    [source[1], target[1]],
                    "-",
                    color=CELL_MOTION_COLOR,
                    alpha=0.75,
                )
                axis.plot(
                    [target[0]],
                    [target[1]],
                    marker="D",
                    color=CELL_MOTION_COLOR,
                    markersize=4,
                )
            axis.set_title("{0}\n{1}".format(title, subtitle), fontsize=10)
            axis.set_aspect("equal")
            axis.set_xlim(-1.05, 1.25)
            axis.set_ylim(1.05, -1.05)
            axis.grid(alpha=0.2)
            if index == 1:
                axis.legend(fontsize=7, loc="lower right")
        inverse_axis = geometry_figure.add_subplot(2, 2, 4)
        affine_linear = transforms[-1][1]
        affine_translation = transforms[-1][2]
        current = reference.dot(affine_linear.T) + affine_translation
        recovered = (current - affine_translation).dot(np.linalg.inv(affine_linear).T)
        current_closed = np.vstack([current, current[0]])
        recovered_closed = np.vstack([recovered, recovered[0]])
        inverse_axis.plot(
            current_closed[:, 0],
            current_closed[:, 1],
            "-",
            color="#22aa55",
            linewidth=2,
            label="current",
        )
        inverse_axis.plot(
            recovered_closed[:, 0],
            recovered_closed[:, 1],
            ":",
            color="#cc33cc",
            linewidth=2,
            label="inverse-mapped",
        )
        inverse_axis.set_title(
            "Inverse coordinate mapping\ncurrent -> reference", fontsize=10
        )
        inverse_axis.set_aspect("equal")
        inverse_axis.set_xlim(-1.05, 1.25)
        inverse_axis.set_ylim(1.05, -1.05)
        inverse_axis.grid(alpha=0.2)
        inverse_axis.legend(fontsize=7, loc="lower right")
        geometry_figure.tight_layout()
        layout.addWidget(geometry_canvas)
        warp_label = QtWidgets.QLabel(
            "Synthetic warpAffine example: the Affine matrix creates a current frame from a reference texture. Stabilization samples the current image with the same reference-to-current matrix and WARP_INVERSE_MAP."
        )
        warp_label.setWordWrap(True)
        layout.addWidget(warp_label)
        size = 160
        (yy, xx) = np.mgrid[:size, :size]
        reference_image = (
            np.exp(-((xx - 45) ** 2 + (yy - 48) ** 2) / (2.0 * 11**2))
            + 0.75 * np.exp(-((xx - 112) ** 2 + (yy - 105) ** 2) / (2.0 * 16**2))
            + 0.45 * np.exp(-((xx - 105) ** 2 + (yy - 42) ** 2) / (2.0 * 8**2))
        ).astype(np.float32)
        cv2.line(reference_image, (30, 125), (132, 72), 0.65, 4)
        center = np.asarray([(size - 1) / 2.0, (size - 1) / 2.0])
        demo_angle = np.radians(12.0)
        rotation = np.asarray(
            [
                [np.cos(demo_angle), -np.sin(demo_angle)],
                [np.sin(demo_angle), np.cos(demo_angle)],
            ]
        )
        demo_linear = rotation.dot(np.asarray([[1.06, 0.08], [0.0, 0.94]]))
        center_displacement = np.asarray([10.0, -7.0])
        demo_translation = center + center_displacement - demo_linear.dot(center)
        demo_matrix = np.column_stack([demo_linear, demo_translation]).astype(
            np.float32
        )
        current_image = cv2.warpAffine(
            reference_image,
            demo_matrix,
            (size, size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        stabilized_image = cv2.warpAffine(
            current_image,
            demo_matrix,
            (size, size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT,
        )
        difference = np.abs(reference_image - stabilized_image)
        warp_figure = Figure(figsize=(10, 3))
        warp_canvas = FigureCanvas(warp_figure)
        warp_canvas.setMinimumHeight(300)
        for index, (title, image) in enumerate(
            (
                ("Reference", reference_image),
                ("Current after Affine", current_image),
                ("Stabilized", stabilized_image),
                ("|Reference - stabilized|", difference),
            ),
            start=1,
        ):
            axis = warp_figure.add_subplot(1, 4, index)
            axis.imshow(image, cmap="gray")
            axis.set_title(title, fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
        warp_figure.tight_layout()
        layout.addWidget(warp_canvas)
        scroll.setWidget(content)
        return scroll

    def _on_overlay_mode_changed(self):
        roi_enabled = self.dna_stack is not None
        for button in (
            self.roi_move_button,
            self.roi_add_button,
            self.roi_remove_button,
        ):
            button.setEnabled(roi_enabled)
        self.draw_frame()

    def _activate_roi_mode(self, button):
        self._drag_roi = None
        if button is self.roi_inspect_button:
            return
        if self.timer.isActive():
            self.toggle_play()
        self.registration_debug_button.setChecked(False)
        self.overlay_combo.setCurrentIndex(self.overlay_combo.findData("absolute"))
        if self.channel_combo.currentData() == "stabilized":
            self.channel_combo.setCurrentIndex(self.channel_combo.findData("dna"))

    def _on_channel_mode_changed(self):
        if (
            self.channel_combo.currentData() == "stabilized"
            and self.overlay_combo.model().item(1).isEnabled()
        ):
            if self.overlay_combo.currentIndex() != 1:
                self.overlay_combo.setCurrentIndex(1)
            else:
                self.draw_frame()
        else:
            self.draw_frame()

    def _on_registration_debug_toggled(self, checked):
        if checked:
            relative_index = self.overlay_combo.findData("relative")
            relative_item = self.overlay_combo.model().item(relative_index)
            if relative_item is not None and relative_item.isEnabled():
                self.overlay_combo.setCurrentIndex(relative_index)
            if (
                self.cell_stack is not None
                and self.channel_combo.currentData() == "dna"
            ):
                self.channel_combo.setCurrentIndex(
                    self.channel_combo.findData("merged")
                )
        self.draw_frame()

    @staticmethod
    def _sample_limits(stack):
        return preview_channel_limits(stack)

    def _set_relative_option_enabled(self, enabled):
        item = self.overlay_combo.model().item(1)
        if item is not None:
            item.setEnabled(bool(enabled))
        if not enabled and self.overlay_combo.currentData() == "relative":
            self.overlay_combo.setCurrentIndex(0)
        if self.channel_combo.count() > 3:
            stabilized_item = self.channel_combo.model().item(
                self.channel_combo.findData("stabilized")
            )
            if stabilized_item is not None:
                stabilized_item.setEnabled(bool(enabled))
        if not enabled and self.channel_combo.currentData() == "stabilized":
            self.channel_combo.setCurrentIndex(0)
        self.registration_debug_button.setEnabled(bool(enabled))
        if not enabled:
            self.registration_debug_button.setChecked(False)

    def set_data(self, stack, detections, tracks, rois):
        self.active_dna_id = None
        self.dna_stack = stack
        self.cell_stack = None
        self.relative_tracks = None
        self.cell_motion = None
        self._channel_limits = {}
        self._set_relative_option_enabled(False)
        self.roi_inspect_button.setChecked(True)
        self.channel_combo.blockSignals(True)
        self.channel_combo.setCurrentIndex(0)
        self.channel_combo.blockSignals(False)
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
            self._channel_limits["dna"] = self._sample_limits(stack)
            (self._vmin, self._vmax) = self._channel_limits["dna"]
        self.slider.blockSignals(True)
        self.slider.setMinimum(0)
        self.slider.setMaximum(max(0, self.n_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.frame_label.setText("1 / {0}".format(self.n_frames))
        self.draw_frame()

    def set_channel_stacks(
        self, dna_stack, cell_stack, dna_name, cell_name, *, shared_reference=False
    ):
        if cell_stack is not None and dna_stack.shape != cell_stack.shape:
            raise ValueError(
                "DNA and cell stacks must have matching T/Y/X shapes; found {0} and {1}".format(
                    dna_stack.shape, cell_stack.shape
                )
            )
        self.dna_stack = dna_stack
        self.cell_stack = cell_stack
        self._shared_reference = shared_reference
        self.stack = dna_stack
        self.n_frames = int(dna_stack.shape[0])
        self._dna_channel_name = str(dna_name)
        self._cell_channel_name = str(cell_name)
        self._channel_limits = {"dna": self._sample_limits(dna_stack)}
        if cell_stack is not None:
            self._channel_limits["cell"] = self._sample_limits(cell_stack)
        selected_mode = self.channel_combo.currentData() or "dna"
        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        self.channel_combo.addItem(
            "{0} - object channel (red display)".format(self._dna_channel_name), "dna"
        )
        if cell_stack is not None:
            self.channel_combo.addItem(
                "{0} - cell (green display)".format(self._cell_channel_name), "cell"
            )
            if not shared_reference:
                self.channel_combo.addItem(
                    "Merged: {0} object + {1} cell".format(
                        self._dna_channel_name, self._cell_channel_name
                    ),
                    "merged",
                )
            self.channel_combo.addItem(
                "Shared-image stabilized (selected object)"
                if shared_reference
                else "Cell-stabilized merged (selected object/cell)",
                "stabilized",
            )
        for button in (
            self.registration_settings_button,
            self.registration_run_button,
            self.registration_info_button,
        ):
            button.setEnabled(cell_stack is not None)
        for widget in self._registration_widgets:
            widget.setVisible(cell_stack is not None)
        stabilized_item = self.channel_combo.model().item(
            self.channel_combo.findData("stabilized")
        )
        if stabilized_item is not None:
            stabilized_item.setEnabled(
                self.relative_tracks is not None and (not self.relative_tracks.empty)
            )
        selected_index = self.channel_combo.findData(selected_mode)
        self.channel_combo.setCurrentIndex(max(0, selected_index))
        self.channel_combo.blockSignals(False)
        self.draw_frame()

    def set_relative_data(self, relative_tracks, cell_motion):
        self.relative_tracks = relative_tracks
        self.cell_motion = cell_motion
        available = relative_tracks is not None and (not relative_tracks.empty)
        self._set_relative_option_enabled(available)
        self.draw_frame()

    def _active_registration_id(self):
        if self.cell_motion is None or self.cell_motion.empty:
            return None
        available = set((int(value) for value in self.cell_motion["id"].unique()))
        if self.active_dna_id is not None:
            return self.active_dna_id if self.active_dna_id in available else None
        selected = getattr(self, "selected_beads", None)
        if selected:
            matching = sorted((int(value) for value in selected if value in available))
            if matching:
                return matching[0]
        return min(available) if available else None

    @staticmethod
    def _row_local_matrix(row):
        matrix_columns = (
            "affine_m00",
            "affine_m01",
            "affine_m02",
            "affine_m10",
            "affine_m11",
            "affine_m12",
        )
        if all((column in row.index for column in matrix_columns)):
            return np.asarray(
                [
                    [
                        float(row["affine_m00"]),
                        float(row["affine_m01"]),
                        float(row["affine_m02"]),
                    ],
                    [
                        float(row["affine_m10"]),
                        float(row["affine_m11"]),
                        float(row["affine_m12"]),
                    ],
                ],
                dtype=np.float64,
            )
        return np.asarray(
            [
                [1.0, 0.0, float(row["cell_dx_px"])],
                [0.0, 1.0, float(row["cell_dy_px"])],
            ],
            dtype=np.float64,
        )

    @classmethod
    def _row_global_matrix(cls, row):
        local = cls._row_local_matrix(row)
        if (
            "reference_patch_x0_px" in row.index
            and "reference_patch_y0_px" in row.index
        ):
            origin = np.asarray(
                [
                    float(row["reference_patch_x0_px"]),
                    float(row["reference_patch_y0_px"]),
                ]
            )
        else:
            window_size = float(
                row.get("registration_window_size_px", DEFAULT_WINDOW_SIZE_PX)
            )
            origin = np.asarray(
                [
                    float(row.get("reference_center_x_px", 0.0)) - window_size / 2.0,
                    float(row.get("reference_center_y_px", 0.0)) - window_size / 2.0,
                ]
            )
        linear = local[:, :2]
        global_translation = origin - linear.dot(origin) + local[:, 2]
        return np.column_stack([linear, global_translation])

    @staticmethod
    def _transform_points(points, matrix):
        points = np.asarray(points, dtype=np.float64)
        return points.dot(matrix[:, :2].T) + matrix[:, 2]

    def _points_in_display_coordinates(self, points, row):
        points = np.asarray(points, dtype=np.float64)
        if self.channel_combo.currentData() != "stabilized":
            return points
        transform_model = str(row.get("transform_model", "translation"))
        if transform_model == "translation":
            return points - np.asarray(self._display_cell_shift)
        global_matrix = self._row_global_matrix(row)
        inverse_linear = np.linalg.inv(global_matrix[:, :2])
        return (points - global_matrix[:, 2]).dot(inverse_linear.T)

    @staticmethod
    def _normalize_channel(frame, limits):
        return normalize_preview_channel(frame, limits)

    def _display_frame(self):
        mode = self.channel_combo.currentData() or "dna"
        self._display_cell_shift = (0.0, 0.0)
        self._display_uses_extent = False
        self._display_motion_row = None
        dna = self._normalize_channel(
            self.dna_stack[self.cur_frame], self._channel_limits["dna"]
        )
        rgb = np.zeros(dna.shape + (3,), dtype=np.float32)
        if mode == "dna":
            rgb[..., 0] = dna
            label = "{0} object channel (red display)".format(self._dna_channel_name)
        elif mode == "cell":
            cell = self._normalize_channel(
                self.cell_stack[self.cur_frame], self._channel_limits["cell"]
            )
            rgb[..., 1] = cell
            label = "{0} cell channel (green display)".format(self._cell_channel_name)
        else:
            cell = self._normalize_channel(
                self.cell_stack[self.cur_frame], self._channel_limits["cell"]
            )
            rgb[..., 0] = dna
            rgb[..., 1] = cell
            if mode == "stabilized":
                active_id = self._active_registration_id()
                motion = (
                    self.cell_motion[
                        (self.cell_motion["id"].astype(int) == active_id)
                        & (self.cell_motion["frame"].astype(int) == self.cur_frame + 1)
                    ]
                    if active_id is not None
                    else None
                )
                if motion is not None and (not motion.empty):
                    row = motion.iloc[0]
                    self._display_motion_row = row
                    transform_model = str(row.get("transform_model", "translation"))
                    if transform_model == "translation":
                        self._display_cell_shift = (
                            float(row["cell_dx_px"]),
                            float(row["cell_dy_px"]),
                        )
                        self._display_uses_extent = True
                    else:
                        (height, width) = rgb.shape[:2]
                        rgb = cv2.warpAffine(
                            rgb,
                            self._row_global_matrix(row).astype(np.float32),
                            (width, height),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT,
                        )
                    label = "Cell-stabilized {0} merged for object/cell {1}: {2} object + {3} cell".format(
                        transform_model,
                        active_id,
                        self._dna_channel_name,
                        self._cell_channel_name,
                    )
                else:
                    label = "Cell-stabilized frame unavailable for selected bead/cell"
            else:
                label = "Merged: {0} object (red) + {1} cell (green)".format(
                    self._dna_channel_name, self._cell_channel_name
                )
        return (rgb, label)

    def _draw_absolute_overlay(self):
        for roi in self.rois:
            rectangle = widgets.mpatches.Rectangle(
                (roi.x0, roi.y0),
                roi.size,
                roi.size,
                fill=False,
                edgecolor="#22aaff",
                linewidth=1.0,
                linestyle="--",
            )
            self.ax_ovl.add_patch(rectangle)
            self.ax_ovl.text(
                roi.x0 + 2,
                roi.y0 + 12,
                "R{0}".format(roi.index),
                color="#22aaff",
                fontsize=7,
            )
        if self.det_beads:
            self.ax_ovl.scatter(
                [bead[0] for bead in self.det_beads],
                [bead[1] for bead in self.det_beads],
                s=60,
                marker="+",
                color="#33ff66",
                linewidths=1.2,
            )
        pixel_size_nm = float(self._pixel_size_nm)
        if self.tracks is not None and (not self.tracks.empty):
            for bead_id, trajectory in self.tracks.groupby("id"):
                if not self._bead_visible(bead_id):
                    continue
                visible = trajectory.sort_values("frame")
                visible = visible[visible["frame"] <= self.cur_frame + 1]
                if visible.empty:
                    continue
                color = widgets.bead_color(bead_id)
                self.ax_ovl.plot(
                    visible["x"] / pixel_size_nm,
                    visible["y"] / pixel_size_nm,
                    "-",
                    color=color,
                    linewidth=1.2,
                    alpha=0.9,
                )
                last = visible.iloc[-1]
                self.ax_ovl.plot(
                    [last["x"] / pixel_size_nm],
                    [last["y"] / pixel_size_nm],
                    marker=".",
                    color=color,
                    markersize=5,
                )
                self.ax_ovl.text(
                    last["x"] / pixel_size_nm + 3,
                    last["y"] / pixel_size_nm - 3,
                    str(int(bead_id)),
                    color=color,
                    fontsize=8,
                    fontweight="bold",
                )
        elif self.detections is not None and (not self.detections.empty):
            current = self.detections[self.detections["frame"] == self.cur_frame]
            if not current.empty:
                self.ax_ovl.scatter(
                    current["x"],
                    current["y"],
                    s=40,
                    facecolors="none",
                    edgecolors="#ff4444",
                    linewidths=1.2,
                )

    def _draw_relative_overlay(self):
        if (
            self.relative_tracks is None
            or self.relative_tracks.empty
            or self.cell_motion is None
            or self.cell_motion.empty
        ):
            self.ax_ovl.text(
                0.5,
                0.5,
                "Relative tracks unavailable\nRun Process or Re-track first",
                transform=self.ax_ovl.transAxes,
                ha="center",
                va="center",
                color="white",
                fontsize=10,
                bbox={"facecolor": "black", "alpha": 0.65, "pad": 6},
            )
            return
        pixel_size_nm = float(self._pixel_size_nm)
        stabilized = self.channel_combo.currentData() == "stabilized"
        active_id = self._active_registration_id() if stabilized else None
        rendered = False
        for bead_id, trajectory in self.relative_tracks.groupby("id"):
            if stabilized and int(bead_id) != active_id:
                continue
            if not self._bead_visible(bead_id):
                continue
            visible = trajectory.sort_values("frame")
            visible = visible[visible["frame"] <= self.cur_frame + 1]
            if visible.empty:
                continue
            color = widgets.bead_color(bead_id)
            self.ax_ovl.plot(
                visible["x_rel_nm"] / pixel_size_nm,
                visible["y_rel_nm"] / pixel_size_nm,
                "-",
                color=color,
                linewidth=1.5,
                alpha=0.95,
            )
            visible = visible.dropna(subset=["x_rel_nm", "y_rel_nm"])
            if visible.empty:
                continue
            rendered = True
            last = visible.iloc[-1]
            relative_x = float(last["x_rel_nm"]) / pixel_size_nm
            relative_y = float(last["y_rel_nm"]) / pixel_size_nm
            absolute_x = float(last["x_abs_nm"]) / pixel_size_nm
            absolute_y = float(last["y_abs_nm"]) / pixel_size_nm
            first = trajectory.sort_values("frame").iloc[0]
            anchor_x = float(first["x_abs_nm"]) / pixel_size_nm
            anchor_y = float(first["y_abs_nm"]) / pixel_size_nm
            motion = self.cell_motion[
                (self.cell_motion["id"].astype(int) == int(bead_id))
                & (self.cell_motion["frame"].astype(int) <= self.cur_frame + 1)
            ].sort_values("frame")
            if not stabilized:
                if not motion.empty:
                    self.ax_ovl.plot(
                        anchor_x + motion["cell_dx_px"],
                        anchor_y + motion["cell_dy_px"],
                        "-",
                        color=CELL_MOTION_COLOR,
                        linewidth=1.3,
                        alpha=0.95,
                    )
                    current_motion = motion.iloc[-1]
                    self.ax_ovl.plot(
                        [anchor_x + float(current_motion["cell_dx_px"])],
                        [anchor_y + float(current_motion["cell_dy_px"])],
                        marker="D",
                        color=CELL_MOTION_COLOR,
                        markersize=4,
                    )
                self.ax_ovl.plot(
                    [relative_x, absolute_x],
                    [relative_y, absolute_y],
                    ":",
                    color="#ffee66",
                    linewidth=1.0,
                    alpha=0.9,
                )
            self.ax_ovl.plot(
                [relative_x], [relative_y], marker="o", color=color, markersize=4
            )
            if not stabilized:
                self.ax_ovl.plot(
                    [absolute_x],
                    [absolute_y],
                    marker="x",
                    color="#ffee66",
                    markersize=6,
                    markeredgewidth=1.4,
                )
            else:
                self.ax_ovl.plot(
                    [anchor_x],
                    [anchor_y],
                    marker="D",
                    color=CELL_MOTION_COLOR,
                    markersize=4,
                )
            self.ax_ovl.text(
                relative_x + 3,
                relative_y - 3,
                str(int(bead_id)),
                color=color,
                fontsize=8,
                fontweight="bold",
            )
        if rendered:
            if not stabilized:
                self.ax_ovl.plot(
                    [],
                    [],
                    marker="x",
                    linestyle="none",
                    color="#ffee66",
                    markersize=6,
                    label="absolute object",
                )
            self.ax_ovl.plot(
                [],
                [],
                marker="D",
                linestyle="none" if stabilized else "-",
                color=CELL_MOTION_COLOR,
                markersize=4,
                label="registered cell anchor",
            )
            self.ax_ovl.plot(
                [],
                [],
                marker="o",
                linestyle="-",
                color="white",
                markersize=4,
                label="object relative to cell",
            )
            legend = self.ax_ovl.legend(
                loc="lower right", fontsize=6, framealpha=0.65, facecolor="black"
            )
            for text in legend.get_texts():
                text.set_color("white")

    @staticmethod
    def _registration_valid(value):
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return bool(value)

    def _draw_registration_debug(self):
        if (
            not self.registration_debug_button.isChecked()
            or self.cell_motion is None
            or self.cell_motion.empty
            or (self.relative_tracks is None)
            or self.relative_tracks.empty
        ):
            return
        active_id = self._active_registration_id()
        if active_id is None:
            return
        motion = self.cell_motion[
            (self.cell_motion["id"].astype(int) == active_id)
            & (self.cell_motion["frame"].astype(int) == self.cur_frame + 1)
        ]
        trajectory = self.relative_tracks[
            self.relative_tracks["id"].astype(int) == active_id
        ].sort_values("frame")
        if motion.empty or trajectory.empty:
            self.ax_ovl.text(
                0.02,
                0.98,
                "Registration debug unavailable for bead/cell {0}, frame {1}".format(
                    active_id, self.cur_frame + 1
                ),
                transform=self.ax_ovl.transAxes,
                ha="left",
                va="top",
                color="white",
                fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.75, "pad": 4},
            )
            return
        row = motion.iloc[0]
        first = trajectory.iloc[0]
        pixel_size_nm = float(self._pixel_size_nm)
        center_x = float(
            row.get("reference_center_x_px", float(first["x_abs_nm"]) / pixel_size_nm)
        )
        center_y = float(
            row.get("reference_center_y_px", float(first["y_abs_nm"]) / pixel_size_nm)
        )
        window_size = int(
            row.get("registration_window_size_px", DEFAULT_WINDOW_SIZE_PX)
        )
        max_shift = int(row.get("registration_max_shift_px", DEFAULT_MAX_SHIFT_PX))
        template_size = max(1, window_size - 2 * max_shift)
        dx = float(row["cell_dx_px"])
        dy = float(row["cell_dy_px"])
        valid = self._registration_valid(row.get("registration_valid", True))
        matched_color = "#44ff88" if valid else "#ff8800"

        def square_corners(size):
            half = float(size) / 2.0
            return np.asarray(
                [
                    [center_x - half, center_y - half],
                    [center_x + half, center_y - half],
                    [center_x + half, center_y + half],
                    [center_x - half, center_y + half],
                ]
            )

        search_corners = square_corners(window_size)
        reference_corners = square_corners(template_size)
        matched_corners = self._transform_points(
            reference_corners, self._row_global_matrix(row)
        )
        boxes = (
            (search_corners, "white", "--", "search window"),
            (reference_corners, "#ff66ff", ":", "reference template"),
            (matched_corners, matched_color, "-", "matched cell region"),
        )
        for corners, color, linestyle, label in boxes:
            display_corners = self._points_in_display_coordinates(corners, row)
            polygon = widgets.mpatches.Polygon(
                display_corners,
                closed=True,
                fill=False,
                edgecolor=color,
                linewidth=1.2,
                linestyle=linestyle,
                alpha=0.9,
                label=label,
            )
            self.ax_ovl.add_patch(polygon)
        history = self.cell_motion[
            (self.cell_motion["id"].astype(int) == active_id)
            & (self.cell_motion["frame"].astype(int) <= self.cur_frame + 1)
        ].sort_values("frame")
        if not history.empty:
            corner_histories = [[] for _ in range(4)]
            for _, history_row in history.iterrows():
                transformed = self._transform_points(
                    reference_corners, self._row_global_matrix(history_row)
                )
                transformed = self._points_in_display_coordinates(transformed, row)
                for corner_index, point in enumerate(transformed):
                    corner_histories[corner_index].append(point)
            for corner_history in corner_histories:
                corner_history = np.asarray(corner_history)
                self.ax_ovl.plot(
                    corner_history[:, 0],
                    corner_history[:, 1],
                    "-",
                    color=CELL_MOTION_COLOR,
                    linewidth=1.0,
                    alpha=0.85,
                )
                self.ax_ovl.plot(
                    [float(corner_history[-1, 0])],
                    [float(corner_history[-1, 1])],
                    marker="D",
                    color=CELL_MOTION_COLOR,
                    markersize=3,
                )
        dna_weight = float(row.get("dna_channel_weight", 0.2))
        mask_radius = int(row.get("dna_mask_radius_px", DEFAULT_DNA_MASK_RADIUS_PX))
        if (
            dna_weight > 0 or bool(row.get("reference_shared_channel", False))
        ) and mask_radius > 0:
            current_spots = self.relative_tracks[
                self.relative_tracks["frame"].astype(int) == self.cur_frame + 1
            ]
            for _, spot in current_spots.iterrows():
                spot_center = self._points_in_display_coordinates(
                    [
                        [
                            float(spot["x_abs_nm"]) / pixel_size_nm,
                            float(spot["y_abs_nm"]) / pixel_size_nm,
                        ]
                    ],
                    row,
                )[0]
                circle = widgets.mpatches.Circle(
                    tuple(spot_center),
                    mask_radius,
                    fill=False,
                    edgecolor="#ff66ff",
                    linewidth=0.8,
                    linestyle=":",
                    alpha=0.8,
                )
                self.ax_ovl.add_patch(circle)
        cell_score = float(row.get("cell_channel_score", np.nan))
        dna_score = float(row.get("dna_channel_score", np.nan))
        joint_score = float(row.get("registration_score", np.nan))
        transform_model = str(row.get("transform_model", "translation"))
        disagreement = float(
            row.get(
                "channel_disagreement_px"
                if transform_model == "translation"
                else "joint_cell_disagreement_px",
                np.nan,
            )
        )
        dna_summary = "-" if not np.isfinite(dna_score) else "{0:.3f}".format(dna_score)
        disagreement_summary = (
            "-" if not np.isfinite(disagreement) else "{0:.2f}px".format(disagreement)
        )
        angle_disagreement = float(
            row.get(
                "channel_angle_disagreement_deg"
                if transform_model == "translation"
                else "joint_cell_angle_disagreement_deg",
                np.nan,
            )
        )
        angle_disagreement_summary = (
            "-"
            if not np.isfinite(angle_disagreement)
            else "{0:.2f}deg".format(angle_disagreement)
        )
        transform_summary = "a{0:+.2f}deg".format(float(row.get("rotation_deg", 0.0)))
        if transform_model == "affine":
            transform_summary += " S{0:.3f}/{1:.3f} H{2:+.3f}".format(
                float(row.get("scale_x", 1.0)),
                float(row.get("scale_y", 1.0)),
                float(row.get("shear", 0.0)),
            )
        qc_color = "#44ff88" if valid else "#ff8800"
        qc_status = "VALID" if valid else "INVALID"
        if self._registration_valid(row.get("search_boundary", False)):
            qc_status += "/BOUNDARY"
        self.ax_ovl.text(
            0.02,
            0.98,
            "Cell {0} {1} | F{2}->F{3} | {4}\nd({5:+.2f},{6:+.2f})px {7} | box {8}/{9}px\nJ/C/D {10:.3f}/{11:.3f}/{12} | dQC {13} dA {14}".format(
                active_id,
                transform_model,
                self.cur_frame + 1,
                int(row.get("reference_frame", trajectory["frame"].min())),
                qc_status,
                dx,
                dy,
                transform_summary,
                window_size,
                template_size,
                joint_score,
                cell_score,
                dna_summary,
                disagreement_summary,
                angle_disagreement_summary,
            ),
            transform=self.ax_ovl.transAxes,
            ha="left",
            va="top",
            color=qc_color,
            fontsize=7,
            bbox={"facecolor": "black", "alpha": 0.78, "pad": 4},
        )

    def _renumber_rois(self):
        for index, roi in enumerate(self.rois):
            roi.index = index

    def _on_mouse_press(self, event):
        if (
            self.dna_stack is None
            or self.roi_inspect_button.isChecked()
            or self.overlay_combo.currentData() != "absolute"
        ):
            return
        if (
            event.inaxes is self.ax_ovl
            and event.button == 1
            and (event.xdata is not None)
            and (event.ydata is not None)
        ):
            if self.roi_add_button.isChecked():
                size = int(ROI_SIZE)
                roi = Roi(index=len(self.rois), x0=0, y0=0, size=size, bead_indices=[])
                (roi.x0, roi.y0) = self._clamp_roi_origin(
                    roi,
                    float(event.xdata) - size / 2.0,
                    float(event.ydata) - size / 2.0,
                )
                self.rois.append(roi)
                self._renumber_rois()
                self.roisEdited.emit(list(self.rois))
                self.draw_frame()
                return
            if self.roi_remove_button.isChecked():
                x = float(event.xdata)
                y = float(event.ydata)
                for index in range(len(self.rois) - 1, -1, -1):
                    roi = self.rois[index]
                    if roi.x0 <= x <= roi.x1 and roi.y0 <= y <= roi.y1:
                        self.rois.pop(index)
                        self._renumber_rois()
                        self.roisEdited.emit(list(self.rois))
                        self.draw_frame()
                        break
                return
        super()._on_mouse_press(event)

    def draw_frame(self):
        if self._shutting_down:
            return
        self.ax_raw.clear()
        self.ax_ovl.clear()
        for axis in (self.ax_raw, self.ax_ovl):
            axis.set_xticks([])
            axis.set_yticks([])
        if self.dna_stack is None or not self.n_frames or (not self._channel_limits):
            self.canvas.draw_idle()
            return
        (frame, channel_label) = self._display_frame()
        image_kwargs = {}
        if (
            self.channel_combo.currentData() == "stabilized"
            and self._display_uses_extent
        ):
            (shift_x, shift_y) = self._display_cell_shift
            (height, width) = frame.shape[:2]
            image_kwargs["extent"] = (
                -0.5 - shift_x,
                width - 0.5 - shift_x,
                height - 0.5 - shift_y,
                -0.5 - shift_y,
            )
        self.frame_label.setText("{0} / {1}".format(self.cur_frame + 1, self.n_frames))
        self.ax_raw.imshow(frame, **image_kwargs)
        self.ax_raw.set_title(
            "{0}\nframe {1}/{2}".format(
                channel_label, self.cur_frame + 1, self.n_frames
            ),
            fontsize=9,
        )
        self.ax_ovl.imshow(frame, **image_kwargs)
        if self.overlay_combo.currentData() == "relative":
            if self.channel_combo.currentData() == "stabilized":
                self.ax_ovl.set_title(
                    "Cell-stabilized playback\ncolored path = object movement within the cell",
                    fontsize=9,
                )
            else:
                self.ax_ovl.set_title(
                    "Cell-relative object path\ncolored = relative; yellow x = absolute; cyan = cell",
                    fontsize=9,
                )
            self._draw_relative_overlay()
        else:
            self.ax_ovl.set_title("Absolute object inference / ROI overlay", fontsize=9)
            self._draw_absolute_overlay()
        self._draw_registration_debug()
        if (
            self.channel_combo.currentData() == "stabilized"
            and self._zoom_xlim is None
            and (self._zoom_ylim is None)
        ):
            (height, width) = frame.shape[:2]
            for axis in (self.ax_raw, self.ax_ovl):
                axis.set_xlim(-0.5, width - 0.5)
                axis.set_ylim(height - 0.5, -0.5)
        else:
            self._apply_zoom()
        self._layout_previews()
        self.canvas.draw_idle()

    def release_resources(self):
        """Stop rendering and close the TIFF mappings owned by this viewer."""
        self._shutting_down = True
        self.timer.stop()
        memory_maps = {}
        for array in (self.stack, self.dna_stack, self.cell_stack):
            mapping = getattr(array, "_mmap", None)
            if mapping is not None:
                memory_maps[id(mapping)] = mapping
        self.stack = None
        self.dna_stack = None
        self.cell_stack = None
        self.detections = None
        self.tracks = None
        self.relative_tracks = None
        self.cell_motion = None
        self.rois = []
        self.det_beads = []
        self.n_frames = 0
        self._channel_limits = {}
        self.fig.clear()
        self.canvas.close()
        for mapping in memory_maps.values():
            if not mapping.closed:
                mapping.close()


class RelativeMSDWidget(widgets.MSDWidget):
    """The standard MSD chart with gap-aware cell-relative component fits."""

    def _axis_msd_for_bead(self, bead_id, axis):
        if self._tracks is None or self._tracks.empty:
            return None
        trajectory = self._tracks[
            self._tracks["id"].astype(int) == int(bead_id)
        ].sort_values("frame")
        if "registration_valid" in trajectory.columns:
            trajectory = trajectory[
                trajectory["registration_valid"].fillna(False).astype(bool)
            ]
        if trajectory.empty or axis not in trajectory.columns:
            return None
        frame_interval_s = 1.0
        curve = self._msd_dict.get(int(bead_id))
        if curve is not None and (not curve.empty):
            if "lag_frames" in curve.columns:
                first = curve.iloc[0]
                lag_frames = int(first["lag_frames"])
                if lag_frames > 0:
                    frame_interval_s = float(first["time"]) / float(lag_frames)
            elif float(curve["time"].iloc[0]) > 0:
                frame_interval_s = float(curve["time"].iloc[0])
        frames = trajectory["frame"].to_numpy(dtype=int)
        values = trajectory[axis].to_numpy(dtype=float)
        squared_displacements = {}
        for start in range(len(values) - 1):
            lags = frames[start + 1 :] - frames[start]
            displacements = values[start + 1 :] - values[start]
            for lag, squared in zip(lags, displacements**2):
                if int(lag) > 0:
                    squared_displacements.setdefault(int(lag), []).append(
                        float(squared)
                    )
        lag_frames = sorted(squared_displacements)
        times = [lag * frame_interval_s for lag in lag_frames]
        return pd.DataFrame(
            {
                "time": times,
                "tau": times,
                "MSD": [
                    float(np.mean(squared_displacements[lag])) for lag in lag_frames
                ],
                "lag_frames": lag_frames,
                "n_pairs": [len(squared_displacements[lag]) for lag in lag_frames],
            }
        )

    def show_msd(
        self, msd_dict, avg, selected=None, preserve_fit_window=False, tracks=None
    ):
        super().show_msd(
            msd_dict,
            avg,
            selected,
            preserve_fit_window=preserve_fit_window,
            tracks=tracks,
        )
        if self.fig.axes:
            mode_text = "auto-alpha" if self.alpha_mode() == "auto" else "fixed-alpha"
            self.fig.axes[0].set_title(
                "Relative 3D MSD + {0} fit\n(cell translation removed)".format(
                    mode_text
                ),
                fontsize=10,
            )
            self.fig.tight_layout()
            self.canvas.draw_idle()

    def _show_formula(self):
        QtWidgets.QMessageBox.information(
            self,
            "Relative MSD definition",
            "Relative MSD inverse-maps each lateral DNA coordinate through the registered cell transform into the first-frame reference system. For Translation this is r_rel(t) = r_DNA(t) - d_cell(t); Rigid also removes rotation, and Affine also removes bounded local stretch/shear. Relative z remains the absolute inferred z because the cell channel has no axial measurement.\n\nFor each actual frame lag, the app averages squared 3D relative displacements over every valid frame pair. Frames failing registration QC are excluded. The chart, lag-window selection, alpha model, D* fits, average curve, and fit table otherwise use the same format as Absolute MSD.",
        )


class MSDResultsTableModel(QtCore.QAbstractTableModel):
    """Compact sortable model for potentially large MSD result tables."""

    def __init__(self, columns, parent=None):
        super().__init__(parent)
        self.columns = list(columns)
        self.frame = pd.DataFrame(columns=[key for (key, _label) in self.columns])

    def set_frame(self, frame):
        self.beginResetModel()
        if frame is None or frame.empty:
            self.frame = pd.DataFrame(columns=[key for (key, _label) in self.columns])
        else:
            self.frame = frame.reindex(
                columns=[key for (key, _label) in self.columns]
            ).reset_index(drop=True)
        self.endResetModel()

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.frame)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self.frame.iat[index.row(), index.column()]
        if role == QtCore.Qt.DisplayRole:
            if pd.isna(value):
                return ""
            if isinstance(value, (float, np.floating)):
                return "{0:.7g}".format(float(value))
            return str(value)
        if role == QtCore.Qt.TextAlignmentRole:
            if isinstance(value, (int, float, np.integer, np.floating)):
                return int(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        if role == QtCore.Qt.UserRole:
            return value
        return None

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if role != QtCore.Qt.DisplayRole:
            return None
        if orientation == QtCore.Qt.Horizontal:
            return self.columns[section][1]
        return str(section + 1)

    def sort(self, column, order=QtCore.Qt.AscendingOrder):
        if self.frame.empty:
            return
        self.layoutAboutToBeChanged.emit()
        key = self.columns[column][0]
        self.frame = self.frame.sort_values(
            key,
            ascending=order == QtCore.Qt.AscendingOrder,
            kind="mergesort",
            na_position="last",
        ).reset_index(drop=True)
        self.layoutChanged.emit()


class EnsembleWidget(widgets.EnsembleMSDWidget):
    """Absolute and optional cell-relative ensemble MSD for selected inputs."""

    GROUPS = ("absolute", "relative")
    AVERAGE_COLUMNS = (
        ("motion_type", "Motion"),
        ("axis", "Axis"),
        ("lag_frame", "Lag (frames)"),
        ("tau_s", "Tau (s)"),
        ("MSD_mean_nm2", "Mean MSD (nm^2)"),
        ("MSD_std_nm2", "SD (nm^2)"),
        ("MSD_sem_nm2", "SEM (nm^2)"),
        ("n_beads", "Objects"),
        ("n_videos", "Videos"),
        ("n_displacement_pairs", "Pairs"),
    )
    PER_BEAD_COLUMNS = (
        ("motion_type", "Motion"),
        ("video_stem", "Video"),
        ("bead_id", "Object"),
        ("axis", "Axis"),
        ("lag_frame", "Lag (frames)"),
        ("tau_s", "Tau (s)"),
        ("MSD", "MSD (nm^2)"),
        ("n_pairs", "Pairs"),
    )
    PER_DNA_FIT_COLUMNS = (
        ("included", "Included in ensemble"),
        ("video_stem", "Video"),
        ("bead_id", "Object"),
        ("motion_type", "Motion"),
        ("axis", "Axis"),
        ("alpha_mode", "Alpha mode"),
        ("alpha", "Alpha"),
        ("Dstar_nm", "D* (nm^2/s^a)"),
        ("r2", "R^2"),
        ("fit_tau_start_s", "Fit tau start (s)"),
        ("fit_tau_end_s", "Fit tau end (s)"),
        ("fit_n_points", "Fit lag points"),
    )

    def __init__(self, result_factory, parent=None):
        self.result_factory = result_factory
        self._records = pd.DataFrame()
        self._coverage = {"absolute": 0, "relative": 0}
        self._dna_selection = pd.DataFrame()
        self._per_dna_fits = pd.DataFrame()
        self._report_inputs = []
        self._report_export_running = False
        super().__init__(parent)
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumWidth(200)
        self.alpha_source_label.setText("per-video Fixed / Auto settings")
        self.alpha_source_label.setToolTip(
            "A motion group uses fixed alpha only when every selected video explicitly uses the same fixed value. Otherwise alpha is fitted from the selected Absolute or Relative MSD curves."
        )
        self.refresh_btn.setText("Refresh selected videos")
        self.refresh_btn.setToolTip("Re-read every currently selected video.")
        self.export_report_btn = QtWidgets.QPushButton("Export HTML report...")
        self.export_report_btn.setToolTip(
            "Save one offline report with ensemble statistics, labelled video previews, and included object coordinates and MSD results."
        )
        self.export_report_btn.setEnabled(False)
        controls = self.layout().itemAt(0).layout()
        controls.insertWidget(
            controls.indexOf(self.refresh_btn) + 1, self.export_report_btn
        )
        controls.removeWidget(self.status_label)
        self.layout().insertWidget(1, self.status_label)
        self.fit_fraction_spin.setToolTip(
            "Lag points used for fitting and GUI plots. HTML tables retain all "
            "lags; report plots show the first 25% of lags."
        )
        result_splitter = self.fit_table.parentWidget()
        self.fit_table.setParent(None)
        self.result_tabs = QtWidgets.QTabWidget()
        self.result_tabs.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding
        )
        self.result_tabs.addTab(self.fit_table, "Ensemble fit summary")
        self.fit_table.horizontalHeaderItem(7).setText("Objects")
        self.fit_table.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding
        )
        self.fit_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Interactive
        )
        self.per_dna_fit_model = MSDResultsTableModel(self.PER_DNA_FIT_COLUMNS, self)
        self.per_dna_fit_table = self._result_table(self.per_dna_fit_model)
        self.result_tabs.addTab(self.per_dna_fit_table, "Per-object fit summary")
        self.average_model = MSDResultsTableModel(self.AVERAGE_COLUMNS, self)
        self.average_table = self._result_table(self.average_model)
        self.result_tabs.addTab(self.average_table, "All ensemble lag values")
        self.per_bead_model = MSDResultsTableModel(self.PER_BEAD_COLUMNS, self)
        self.per_bead_table = self._result_table(self.per_bead_model)
        self.result_tabs.addTab(self.per_bead_table, "All per-object lag values")
        result_splitter.addWidget(self.result_tabs)
        result_splitter.setStretchFactor(0, 3)
        result_splitter.setStretchFactor(1, 2)
        result_splitter.setSizes([560, 320])

    @staticmethod
    def _result_table(model):
        table = QtWidgets.QTableView()
        table.setModel(model)
        table.setSortingEnabled(True)
        table.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding
        )
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        table.horizontalHeader().setStretchLastSection(False)
        table.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        return table

    def set_videos(self, videos):
        self.GROUPS = (
            ("absolute", "relative")
            if any(
                self.result_factory(path).modality.has_cell_reference for path in videos
            )
            else ("absolute",)
        )
        super().set_videos(videos)

    @staticmethod
    def _valid_registration_mask(values):
        return values.fillna(False).map(
            lambda value: str(value).strip().lower() in ("1", "true", "yes")
            if isinstance(value, str)
            else bool(value)
        )

    def _collect_records(self, videos):
        rows = []
        selection_rows = []
        self._report_inputs = []
        coverage = {"absolute": set(), "relative": set()}
        for video_path in videos:
            video_result = self.result_factory(video_path)
            if video_result.load_meta().get("calibration_pending"):
                self._report_inputs.append(
                    {
                        "video_result": video_result,
                        "tracks": pd.DataFrame(),
                        "status": "Calibration changed - rebuild tracks first",
                    }
                )
                continue
            absolute_tracks = video_result.load_tracks()
            if absolute_tracks is None or absolute_tracks.empty:
                self._report_inputs.append(
                    {
                        "video_result": video_result,
                        "tracks": pd.DataFrame(),
                        "status": "No absolute tracks",
                    }
                )
                continue
            available_ids = absolute_tracks["id"].astype(int).unique().tolist()
            included_ids = video_result.load_ensemble_bead_ids(available_ids)
            for bead_id in sorted(available_ids):
                selection_rows.append(
                    {
                        "video": str(video_result.video_path),
                        "video_stem": video_result.stem,
                        "bead_id": int(bead_id),
                        "included": int(bead_id) in included_ids,
                    }
                )
            if not included_ids:
                self._report_inputs.append(
                    {
                        "video_result": video_result,
                        "tracks": pd.DataFrame(),
                        "status": "No objects included in ensemble",
                    }
                )
                continue
            absolute_tracks = absolute_tracks[
                absolute_tracks["id"].astype(int).isin(included_ids)
            ].copy()
            relative_tracks = video_result.load_relative_tracks()
            relative_snapshot = None
            if relative_tracks is not None and (not relative_tracks.empty):
                relative_tracks = relative_tracks[
                    relative_tracks["id"].astype(int).isin(included_ids)
                ].copy()
                if "registration_valid" in relative_tracks.columns:
                    relative_tracks["registration_valid"] = (
                        self._valid_registration_mask(
                            relative_tracks["registration_valid"]
                        )
                    )
                    relative_snapshot = relative_tracks.copy()
                    relative_tracks = relative_tracks[
                        relative_tracks["registration_valid"]
                    ]
                else:
                    relative_snapshot = relative_tracks.copy()
                required = ["frame", "id", "x_rel_nm", "y_rel_nm", "z_rel_nm"]
                if all((column in relative_tracks for column in required)):
                    relative_tracks = relative_tracks[required].rename(
                        columns={"x_rel_nm": "x", "y_rel_nm": "y", "z_rel_nm": "z"}
                    )
                else:
                    relative_tracks = None
            meta = video_result.load_meta()
            self._report_inputs.append(
                {
                    "video_result": video_result,
                    "tracks": absolute_tracks.copy(),
                    "relative_tracks": relative_snapshot,
                    "meta": dict(meta),
                }
            )
            frame_interval_s = float(meta["frame_interval_s"])
            if not np.isfinite(frame_interval_s) or frame_interval_s <= 0:
                raise ValueError(f"{video_result.stem}: invalid frame interval.")
            alpha_mode = str(meta.get("msd_alpha_mode", "auto")).lower()
            if alpha_mode not in ("fixed", "auto"):
                alpha_mode = "auto"
            fixed_alpha = float(
                np.clip(float(meta.get("msd_fixed_alpha", 1.0)), 0.05, 2.0)
            )
            track_sets = (("absolute", absolute_tracks), ("relative", relative_tracks))
            for motion_type, tracks in track_sets:
                if tracks is None or tracks.empty:
                    continue
                coverage[motion_type].add(str(video_result.video_path))
                for bead_id, trajectory in tracks.groupby("id"):
                    bead_key = "{0}:{1}".format(video_result.video_path, int(bead_id))
                    trajectory = trajectory.sort_values("frame")
                    for axis in self.AXES:
                        component = self.component_msd(
                            trajectory, axis, frame_interval_s
                        )
                        for _, item in component.iterrows():
                            rows.append(
                                {
                                    "group": motion_type,
                                    "motion_type": motion_type,
                                    "speed": "",
                                    "channel": "Object absolute"
                                    if motion_type == "absolute"
                                    else "Object relative to cell",
                                    "pair_key": str(video_result.video_path),
                                    "video": str(video_result.video_path),
                                    "video_stem": video_result.stem,
                                    "msd_alpha_mode": alpha_mode,
                                    "msd_fixed_alpha": fixed_alpha,
                                    "bead_id": int(bead_id),
                                    "bead_key": bead_key,
                                    "axis": axis,
                                    "lag_frame": int(item["lag_frame"]),
                                    "tau_s": float(item["tau_s"]),
                                    "MSD": float(item["MSD"]),
                                    "n_pairs": int(item["n_pairs"]),
                                }
                            )
        self._coverage = {key: len(value) for (key, value) in coverage.items()}
        self._dna_selection = pd.DataFrame(selection_rows)
        return pd.DataFrame(rows)

    def _fit_per_dna(self, records, fit_fraction):
        rows = []
        if records is not None and (not records.empty):
            group_columns = ["motion_type", "video", "bead_id"]
            for keys, dna_records in records.groupby(group_columns):
                (motion_type, video, bead_id) = keys
                video_stem = dna_records["video_stem"].iloc[0]
                curves = {}
                for axis in self.AXES:
                    curves[axis] = self._average_curve(
                        dna_records[dna_records["axis"] == axis]
                    )
                (alpha_mode, alpha) = self._resolve_group_alpha_settings(dna_records)
                if alpha_mode == "auto":
                    alpha = self._estimate_shared_alpha(curves, fit_fraction)
                for axis in self.AXES:
                    fit = self._fit_average_curve(
                        curves[axis], alpha, fit_fraction, alpha_mode
                    )
                    if fit is None:
                        continue
                    rows.append(
                        dict(
                            {
                                "included": "Yes",
                                "video": video,
                                "video_stem": video_stem,
                                "bead_id": int(bead_id),
                                "motion_type": motion_type,
                                "axis": axis,
                            },
                            **fit,
                        )
                    )
        fitted_keys = set(((str(row["video"]), int(row["bead_id"])) for row in rows))
        if self._dna_selection is not None and (not self._dna_selection.empty):
            for _, item in self._dna_selection.iterrows():
                key = (str(item["video"]), int(item["bead_id"]))
                if not bool(item["included"]):
                    rows.append(
                        {
                            "included": "No - excluded",
                            "video": key[0],
                            "video_stem": item["video_stem"],
                            "bead_id": key[1],
                            "motion_type": "Not calculated",
                        }
                    )
                elif key not in fitted_keys:
                    rows.append(
                        {
                            "included": "Yes - insufficient lags",
                            "video": key[0],
                            "video_stem": item["video_stem"],
                            "bead_id": key[1],
                            "motion_type": "Not fitted",
                        }
                    )
        return pd.DataFrame(rows)

    def analyze_videos(self, videos):
        records = self._collect_records([str(path) for path in videos])
        self._records = records.copy()
        curves = {}
        fit_rows = []
        fit_fraction = float(self.fit_fraction_spin.value())
        self._per_dna_fits = self._fit_per_dna(records, fit_fraction)
        for motion_type in self.GROUPS:
            motion_records = (
                records[records["group"] == motion_type]
                if not records.empty
                else records
            )
            motion_curves = {}
            for axis in self.AXES:
                subset = (
                    motion_records[motion_records["axis"] == axis]
                    if not motion_records.empty
                    else motion_records
                )
                curve = self._average_curve(subset)
                curves[motion_type, axis] = curve
                motion_curves[axis] = curve
            (alpha_mode, alpha) = self._resolve_group_alpha_settings(motion_records)
            if alpha_mode == "auto":
                alpha = self._estimate_shared_alpha(motion_curves, fit_fraction)
            for axis in self.AXES:
                curve = motion_curves[axis]
                subset = (
                    motion_records[motion_records["axis"] == axis]
                    if not motion_records.empty
                    else motion_records
                )
                fit = self._fit_average_curve(curve, alpha, fit_fraction, alpha_mode)
                if fit is None:
                    continue
                fit_rows.append(
                    dict(
                        {
                            "group": motion_type,
                            "motion_type": motion_type,
                            "speed": "",
                            "channel": "Object absolute"
                            if motion_type == "absolute"
                            else "Object relative to cell",
                            "axis": axis,
                            "n_beads_total": int(subset["bead_key"].nunique()),
                            "n_videos_total": int(subset["video"].nunique()),
                        },
                        **fit,
                    )
                )
        return (records, curves, fit_rows)

    def refresh(self, *_args):
        super().refresh(*_args)
        average_rows = []
        for (motion_type, axis), curve in self._curves.items():
            if curve is None or curve.empty:
                continue
            for _, point in curve.iterrows():
                n_beads = int(point["n_beads"])
                standard_deviation = float(point["MSD_std_nm2"])
                average_rows.append(
                    {
                        "motion_type": motion_type,
                        "axis": axis,
                        "lag_frame": int(round(float(point["lag_frame"]))),
                        "tau_s": float(point["tau_s"]),
                        "MSD_mean_nm2": float(point["MSD_mean_nm2"]),
                        "MSD_std_nm2": standard_deviation,
                        "MSD_sem_nm2": standard_deviation / np.sqrt(n_beads)
                        if n_beads > 0
                        else np.nan,
                        "n_beads": n_beads,
                        "n_videos": int(point["n_videos"]),
                        "n_displacement_pairs": int(point["n_displacement_pairs"]),
                    }
                )
        average_frame = pd.DataFrame(average_rows)
        if not average_frame.empty:
            average_frame = average_frame.sort_values(
                ["motion_type", "axis", "lag_frame"]
            )
        self.average_model.set_frame(average_frame)
        per_bead = self._records.copy()
        if not per_bead.empty:
            per_bead = per_bead.sort_values(
                ["motion_type", "video_stem", "bead_id", "axis", "lag_frame"]
            )
        self.per_bead_model.set_frame(per_bead)
        per_dna_fits = self._per_dna_fits.copy()
        if not per_dna_fits.empty:
            per_dna_fits = per_dna_fits.sort_values(
                ["video_stem", "bead_id", "included", "motion_type", "axis"],
                na_position="last",
            )
        self.per_dna_fit_model.set_frame(per_dna_fits)
        bead_count = (
            int(self._records["bead_key"].nunique()) if not self._records.empty else 0
        )
        available_count = (
            len(self._dna_selection) if self._dna_selection is not None else 0
        )
        excluded_count = (
            int((~self._dna_selection["included"]).sum()) if available_count else 0
        )
        self.status_label.setText(
            "{0} selected with absolute tracks · {1} with relative tracks · {2}/{3} objects included · {4} deselected (excluded from MSD) · {5} ensemble lag rows · {6} per-object lag rows".format(
                self._coverage["absolute"],
                self._coverage["relative"],
                bead_count,
                available_count,
                excluded_count,
                len(average_frame),
                len(per_bead),
            )
        )
        self.set_report_export_running(self._report_export_running)

    def set_report_export_running(self, running):
        self._report_export_running = bool(running)
        self.export_report_btn.setEnabled(
            not running
            and any((not item["tracks"].empty for item in self._report_inputs))
        )
        self.export_report_btn.setText(
            "Exporting report..." if running else "Export HTML report..."
        )
        self.refresh_btn.setEnabled(not running)
        self.fit_fraction_spin.setEnabled(not running)


class RegistrationSettingsDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, *, shared_reference=False):
        super().__init__(parent)
        self.shared_reference = shared_reference
        self.setWindowTitle("Cell registration settings")
        options = get_registration_options()
        layout = QtWidgets.QVBoxLayout(self)
        explanation = QtWidgets.QLabel(
            "Save settings for the next localization, track rebuild, or Re-register operation. "
            "Saving alone does not change existing registration or MSD results."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        form = QtWidgets.QFormLayout()
        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.addItem(
            "cell-dominant dual-channel (80% cell + 20% masked DNA)", "dual"
        )
        self.method_combo.addItem("cell cell channel only (100% cell)", "cell_only")
        self.method_combo.setCurrentIndex(0 if float(options["dna_weight"]) > 0 else 1)
        if shared_reference:
            self._channel_weights = (
                float(options["cell_weight"]),
                float(options["dna_weight"]),
            )
            self.method_combo.clear()
            self.method_combo.addItem(
                "Single-channel image (tracked DNA masked)", "shared"
            )
            self.method_combo.setEnabled(False)
            explanation.setText(
                "The same channel supplies object detections and the image reference. "
                "Tracked DNA spots are masked; one image supplies the registration evidence, "
                "without duplicate channel weights or channel-disagreement checks. "
                "Save settings, then Re-register to update existing results."
            )
        form.addRow("Evidence:", self.method_combo)
        self.transform_combo = QtWidgets.QComboBox()
        self.transform_combo.addItem(
            "Translation (stable: x/y shift only)", "translation"
        )
        self.transform_combo.addItem("Rigid (translation + rotation)", "rigid")
        self.transform_combo.addItem(
            "Affine (translation + rotation + stretch/shear)", "affine"
        )
        transform_index = self.transform_combo.findData(str(options["transform_model"]))
        self.transform_combo.setCurrentIndex(max(0, transform_index))
        self.transform_combo.setToolTip(
            "Translation removes lateral shifts only. Rigid adds rotation. Affine is the default and also permits bounded local stretch and shear."
        )
        form.addRow("Transform:", self.transform_combo)
        self.window_spin = QtWidgets.QSpinBox()
        self.window_spin.setRange(64, 512)
        self.window_spin.setSingleStep(32)
        self.window_spin.setValue(int(options["window_size_px"]))
        self.window_spin.setToolTip(
            "Square local region around the DNA track used for cell texture. This directly controls the outer white debug box."
        )
        form.addRow("Registration window / white box (px):", self.window_spin)
        self.shift_spin = QtWidgets.QSpinBox()
        self.shift_spin.setRange(1, max(1, self.window_spin.value() // 2 - 1))
        self.shift_spin.setValue(int(options["max_shift_px"]))
        self.shift_spin.setToolTip(
            "Largest allowed x/y displacement from the first reference frame. The inner template box size is window - 2 x maximum shift."
        )
        form.addRow("Maximum shift (px):", self.shift_spin)
        self.mask_spin = QtWidgets.QSpinBox()
        self.mask_spin.setRange(1 if shared_reference else 0, 64)
        self.mask_spin.setValue(int(options["dna_mask_radius_px"]))
        self.mask_spin.setToolTip(
            "Radius replaced by local background around every tracked DNA spot. Applied to the shared single-channel reference, or the secondary DNA image in dual-channel registration."
        )
        form.addRow("DNA masking radius (px):", self.mask_spin)
        self.score_spin = QtWidgets.QDoubleSpinBox()
        self.score_spin.setRange(0.0, 1.0)
        self.score_spin.setSingleStep(0.05)
        self.score_spin.setDecimals(2)
        self.score_spin.setValue(float(options["min_registration_score"]))
        self.score_spin.setToolTip(
            "Normalized template correlation, not a probability: 1 is a very similar texture match, 0 is no useful match, and negative values indicate opposing texture. Frames below this joint or cell score are excluded from relative MSD."
        )
        form.addRow("Minimum score:", self.score_spin)
        self.disagreement_spin = QtWidgets.QDoubleSpinBox()
        self.disagreement_spin.setRange(0.1, 20.0)
        self.disagreement_spin.setSingleStep(0.5)
        self.disagreement_spin.setDecimals(1)
        self.disagreement_spin.setValue(float(options["max_channel_disagreement_px"]))
        self.disagreement_spin.setToolTip(
            "Translation: maximum independent cell/DNA displacement disagreement. Rigid/Affine: maximum joint-versus-primary-cell center disagreement."
        )
        form.addRow("Maximum transform disagreement (px):", self.disagreement_spin)
        self.rotation_spin = QtWidgets.QDoubleSpinBox()
        self.rotation_spin.setRange(0.5, 30.0)
        self.rotation_spin.setSingleStep(1.0)
        self.rotation_spin.setDecimals(1)
        self.rotation_spin.setSuffix(" deg")
        self.rotation_spin.setValue(float(options["max_rotation_deg"]))
        self.rotation_spin.setToolTip(
            "Reject rigid/affine frames whose absolute rotation exceeds this fixed-reference bound."
        )
        form.addRow("Maximum rotation:", self.rotation_spin)
        self.angle_disagreement_spin = QtWidgets.QDoubleSpinBox()
        self.angle_disagreement_spin.setRange(0.1, 15.0)
        self.angle_disagreement_spin.setSingleStep(0.5)
        self.angle_disagreement_spin.setDecimals(1)
        self.angle_disagreement_spin.setSuffix(" deg")
        self.angle_disagreement_spin.setValue(
            float(options["max_channel_angle_disagreement_deg"])
        )
        self.angle_disagreement_spin.setToolTip(
            "In dual-channel rigid/affine mode, reject frames where the joint rotation differs from the primary cell rotation by more than this."
        )
        form.addRow("Maximum angle disagreement:", self.angle_disagreement_spin)
        self.scale_spin = QtWidgets.QDoubleSpinBox()
        self.scale_spin.setRange(0.0, 50.0)
        self.scale_spin.setSingleStep(1.0)
        self.scale_spin.setDecimals(1)
        self.scale_spin.setSuffix(" %")
        self.scale_spin.setValue(100.0 * float(options["max_scale_change"]))
        self.scale_spin.setToolTip(
            "Affine only: reject frames whose local x or y scale differs from the reference by more than this percentage."
        )
        form.addRow("Maximum scale change:", self.scale_spin)
        self.shear_spin = QtWidgets.QDoubleSpinBox()
        self.shear_spin.setRange(0.0, 50.0)
        self.shear_spin.setSingleStep(1.0)
        self.shear_spin.setDecimals(1)
        self.shear_spin.setSuffix(" %")
        self.shear_spin.setValue(100.0 * float(options["max_shear"]))
        self.shear_spin.setToolTip(
            "Affine only: reject frames whose local shear exceeds this bound."
        )
        form.addRow("Maximum shear:", self.shear_spin)
        layout.addLayout(form)
        note = QtWidgets.QLabel(
            "Reference: the first frame of each DNA track. Affine is the default, with bounded local rotation, stretch and shear. Translation removes lateral shifts only; Rigid adds rotation without stretch/shear. Projective and non-rigid transformations are not applied. The inner reference/matched debug boxes are derived from window size and maximum shift."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Save settings")
        self.restore_defaults_button = buttons.addButton(
            "Restore defaults", QtWidgets.QDialogButtonBox.ResetRole
        )
        self.restore_defaults_button.setToolTip(
            "Restore the recommended 256px window, 32px search, 80/20 channel weights, affine transform, 18px DNA mask, 0.40 score, and model/QC bounds."
        )
        self.restore_defaults_button.clicked.connect(self._restore_defaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.window_spin.valueChanged.connect(self._update_shift_limit)
        self.method_combo.currentIndexChanged.connect(self._update_method_controls)
        self.transform_combo.currentIndexChanged.connect(self._update_method_controls)
        self._update_method_controls()

    def _update_shift_limit(self):
        self.shift_spin.setMaximum(max(1, self.window_spin.value() // 2 - 1))

    def _update_method_controls(self):
        dual = self.method_combo.currentData() == "dual"
        transform_model = self.transform_combo.currentData()
        self.mask_spin.setEnabled(dual or self.shared_reference)
        self.disagreement_spin.setEnabled(dual)
        self.rotation_spin.setEnabled(transform_model in ("rigid", "affine"))
        self.angle_disagreement_spin.setEnabled(
            dual and transform_model in ("rigid", "affine")
        )
        self.scale_spin.setEnabled(transform_model == "affine")
        self.shear_spin.setEnabled(transform_model == "affine")

    def _restore_defaults(self):
        defaults = get_default_registration_options()
        if not self.shared_reference:
            self.method_combo.setCurrentIndex(
                self.method_combo.findData(
                    "dual" if float(defaults["dna_weight"]) > 0 else "cell_only"
                )
            )
        self.transform_combo.setCurrentIndex(
            self.transform_combo.findData(defaults["transform_model"])
        )
        self.window_spin.setValue(int(defaults["window_size_px"]))
        self.shift_spin.setValue(int(defaults["max_shift_px"]))
        self.mask_spin.setValue(int(defaults["dna_mask_radius_px"]))
        self.score_spin.setValue(float(defaults["min_registration_score"]))
        self.disagreement_spin.setValue(float(defaults["max_channel_disagreement_px"]))
        self.rotation_spin.setValue(float(defaults["max_rotation_deg"]))
        self.scale_spin.setValue(100.0 * float(defaults["max_scale_change"]))
        self.shear_spin.setValue(100.0 * float(defaults["max_shear"]))
        self.angle_disagreement_spin.setValue(
            float(defaults["max_channel_angle_disagreement_deg"])
        )
        self._update_method_controls()

    def selected_options(self):
        dual = self.method_combo.currentData() == "dual"
        return {
            "window_size_px": int(self.window_spin.value()),
            "max_shift_px": int(self.shift_spin.value()),
            "cell_weight": self._channel_weights[0]
            if self.shared_reference
            else 0.8
            if dual
            else 1.0,
            "dna_weight": self._channel_weights[1]
            if self.shared_reference
            else 0.2
            if dual
            else 0.0,
            "dna_mask_radius_px": int(self.mask_spin.value())
            if dual or self.shared_reference
            else 0,
            "min_registration_score": float(self.score_spin.value()),
            "max_channel_disagreement_px": float(self.disagreement_spin.value()),
            "transform_model": str(self.transform_combo.currentData()),
            "max_rotation_deg": float(self.rotation_spin.value()),
            "max_scale_change": float(self.scale_spin.value()) / 100.0,
            "max_shear": float(self.shear_spin.value()) / 100.0,
            "max_channel_angle_disagreement_deg": float(
                self.angle_disagreement_spin.value()
            ),
        }

    def accept(self):
        try:
            set_registration_options(self.selected_options())
        except ValueError as error:
            QtWidgets.QMessageBox.warning(
                self, "Invalid registration settings", str(error)
            )
            return
        super().accept()
