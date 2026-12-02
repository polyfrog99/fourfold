"""Main application window."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF, QSize, QSettings
from PySide6.QtGui import QAction, QKeySequence, QColor, QPen, QIcon, QPixmap, QFont, QBrush
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
                               QCheckBox, QSpinBox, QDoubleSpinBox, QTabWidget, QScrollArea, QListWidget,
                               QListWidgetItem, QAbstractItemView, QFileDialog, QMessageBox, QProgressBar,
                               QSlider, QToolBar, QGridLayout, QDockWidget, QFormLayout, QButtonGroup,
                               QRadioButton, QApplication, QStyle, QSizePolicy, QDialog, QDialogButtonBox,
                               QLineEdit)

from ..core import alignment as al
from ..core.alignment import METHODS, METHOD_LABELS, ManualAdjust
from ..core.animation import PLAY_MODES, PLAY_MODE_LABELS
from ..core.canvas import CROP_MODES, CROP_MODE_LABELS, ASPECTS
from ..core.export import FORMATS, export_animation, export_frames, format_available, ExportError
from ..core.imageio import IMAGE_EXTENSIONS, downscale, to_uint8
from ..core.importer import detect_split, DEFAULT_ORDER
from ..core.project import Project, Session, apply_preset, make_preset
from ..core.render import canvas_matrix, warp_rgba, flatten
from ..core.reconstruction import DONOR_MODES, INPAINT, UNRESOLVED, fill_overlay, apply_overlay
from ..core.jxl import jxl_available, install_jxl, can_install as jxl_can_install
from ..core.interpolation import ENGINES, SAFEGUARDS, rife_available, install_rife, generated_keys
from .widgets import ImageView, Section, SliderSpin, to_qimage, draw_dashed_rect
from . import workers

from .. import __version__

APP_NAME = "Fourfold"
PROJECT_FILTER = "Four Frames project (*.ffproj)"
IMAGE_FILTER = "Images (" + " ".join("*" + e for e in IMAGE_EXTENSIONS) + ");;All files (*)"
FRAME_COLOURS = [QColor(255, 99, 71), QColor(80, 200, 120), QColor(90, 160, 255), QColor(255, 200, 60)]


def combo(items: dict | list, tooltip="") -> QComboBox:
    c = QComboBox()
    if isinstance(items, dict):
        for k, v in items.items():
            c.addItem(v, k)
    else:
        for k in items:
            c.addItem(str(k), k)
    if tooltip:
        c.setToolTip(tooltip)
    return c


def set_combo(c: QComboBox, value):
    i = c.findData(value)
    if i >= 0:
        c.setCurrentIndex(i)


def row(label: str, widget, tooltip="") -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lab = QLabel(label)
    lab.setMinimumWidth(110)
    lay.addWidget(lab)
    lay.addWidget(widget, 1)
    if tooltip:
        lab.setToolTip(tooltip)
        widget.setToolTip(tooltip)
    return w


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        self.session = Session()
        self.project_path: str | None = None
        self.selected = 1            # frame shown against the reference in the Align view
        self._syncing = False
        self._align_job = None
        self._export_job = None
        self._pending_align = False
        self._undo: list[str] = []
        self._undo_pos = -1
        self._preview = []           # processed preview frames (RGBA)
        self._disp_gen = None
        self._preview_rect = None
        self._preview_scale = 1.0
        self._raw_preview = []
        self._play_pos = 0
        self._drag = None
        self.settings_store = QSettings("Fourfold", "Fourfold")

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance)
        self._refresh_timer = QTimer(self, singleShot=True, interval=40)
        self._refresh_timer.timeout.connect(self.refresh)
        self._align_timer = QTimer(self, singleShot=True, interval=450)
        self._align_timer.timeout.connect(self.start_alignment)
        self._undo_timer = QTimer(self, singleShot=True, interval=350)
        self._undo_timer.timeout.connect(self._push_undo)
        self._build_actions()
        self._build_ui()
        self.sync_ui_from_project()
        self._update_enabled()
        self.statusBar().showMessage("Open a 2×2 scan (File ▸ Open scan) or four separate frames to begin.")

    # ================================================================== UI construction
    def _build_actions(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        self.addToolBar(tb)
        st = self.style()

        def act(text, slot, shortcut=None, icon=None, tip=None):
            a = QAction(text, self)
            if icon is not None:
                a.setIcon(st.standardIcon(icon))
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setToolTip(tip)
            a.triggered.connect(slot)
            return a

        self.act_open_scan = act("Open scan…", self.open_scan, "Ctrl+O", QStyle.SP_DialogOpenButton,
                                 "Open one image containing all four exposures (2×2)")
        self.act_open_frames = act("Open 4 frames…", self.open_frames, "Ctrl+Shift+O", QStyle.SP_DirOpenIcon,
                                   "Open four separately scanned exposures")
        self.act_open_project = act("Open project…", self.open_project, None, QStyle.SP_FileDialogContentsView)
        self.act_save = act("Save project", self.save_project, "Ctrl+S", QStyle.SP_DialogSaveButton)
        self.act_save_as = act("Save project as…", lambda: self.save_project(True), "Ctrl+Shift+S")
        self.act_undo = act("Undo", self.undo, QKeySequence.Undo, QStyle.SP_ArrowBack)
        self.act_redo = act("Redo", self.redo, QKeySequence.Redo, QStyle.SP_ArrowForward)
        self.act_export = act("Export…", self.export, "Ctrl+E", QStyle.SP_DriveFDIcon,
                              "Export the animation or frames using the Export settings")
        self.act_export_many = act("Export several formats…", self.export_many, "Ctrl+Shift+E", None,
                                   "Render once and write several formats into one folder")
        self.act_save_preset = act("Save settings as preset…", self.save_preset)
        self.act_load_preset = act("Load preset…", self.load_preset)
        self.act_reset = act("Reset all settings", self.reset_settings)
        for a in (self.act_open_scan, self.act_open_frames, self.act_open_project, self.act_save):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.act_undo)
        tb.addAction(self.act_redo)
        tb.addSeparator()
        tb.addAction(self.act_export)

        m = self.menuBar().addMenu("&File")
        for a in (self.act_open_scan, self.act_open_frames, self.act_open_project, None, self.act_save,
                  self.act_save_as, None, self.act_export, self.act_export_many, None):
            m.addSeparator() if a is None else m.addAction(a)
        m.addAction(act("Quit", self.close, "Ctrl+Q"))
        m = self.menuBar().addMenu("&Edit")
        for a in (self.act_undo, self.act_redo, None, self.act_save_preset, self.act_load_preset, None,
                  self.act_reset):
            m.addSeparator() if a is None else m.addAction(a)
        m = self.menuBar().addMenu("&Help")
        m.addAction(act("Keyboard shortcuts", self.show_shortcuts))
        m.addAction(act("About", lambda: QMessageBox.about(
            self, APP_NAME, f"<b>{APP_NAME}</b> {__version__}<br>Registration and animation for four-lens "
                            "ActionSampler photographs.<br>All processing happens on this computer.<br><br>"
                            "<a href='https://github.com/polyfrog99/fourfold/blob/main/docs/GUIDE.md'>User guide</a> · <a href='https://github.com/polyfrog99/fourfold'>Source on GitHub</a> (MIT licence)")))

    def _build_ui(self):
        # ---------------- left: frames
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(6, 6, 6, 6)
        ll.addWidget(QLabel("<b>Frames</b> (drag to reorder)"))
        self.frame_list = QListWidget()
        self.frame_list.setViewMode(QListWidget.IconMode)
        self.frame_list.setFlow(QListWidget.TopToBottom)
        self.frame_list.setWrapping(False)
        self.frame_list.setIconSize(QSize(190, 130))
        self.frame_list.setMovement(QListWidget.Snap)
        self.frame_list.setDragDropMode(QAbstractItemView.InternalMove)
        self.frame_list.setDefaultDropAction(Qt.MoveAction)
        self.frame_list.setSpacing(4)
        self.frame_list.setMinimumWidth(215)
        self.frame_list.model().rowsMoved.connect(self._order_from_list)
        self.frame_list.currentRowChanged.connect(self._select_frame)
        self.frame_list.itemChanged.connect(self._frame_use_changed)
        ll.addWidget(self.frame_list, 1)
        hb = QHBoxLayout()
        b = QPushButton("Reverse")
        b.setToolTip("Reverse the playback order")
        b.clicked.connect(self._reverse_order)
        hb.addWidget(b)
        b = QPushButton("Default order")
        b.setToolTip("ActionSampler order: top-left, bottom-left, bottom-right, top-right")
        b.clicked.connect(self._default_order)
        hb.addWidget(b)
        ll.addLayout(hb)
        self.diag = QLabel()
        self.diag.setWordWrap(True)
        self.diag.setTextFormat(Qt.RichText)
        self.diag.setStyleSheet("color:#bbb; font-size: 11px;")
        self.diag.setMinimumHeight(120)
        self.diag.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        ll.addWidget(self.diag)
        dock = QDockWidget("Frames", self)
        dock.setWidget(left)
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setTitleBarWidget(QWidget())
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

        # ---------------- centre: tabs
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(lambda _: self.schedule_refresh())
        self.setCentralWidget(self.tabs)

        # Split tab
        self.split_view = ImageView()
        self.split_view.placeholder = "Open a 2×2 scan to adjust the split lines.\n\nDrag the lines to move them."
        self.split_view.overlay = self._split_overlay
        self.split_view.pressed.connect(self._split_press)
        self.split_view.dragged.connect(self._split_drag)
        self.split_view.released.connect(lambda *_: self._split_release())
        self.split_view.hovered.connect(self._split_hover)
        self.tabs.addTab(self.split_view, "1 · Split")

        # Align tab
        align_tab = QWidget()
        al_lay = QVBoxLayout(align_tab)
        al_lay.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 0)
        bar.addWidget(QLabel("Compare frame:"))
        self.cmp_group = QButtonGroup(self)
        for i in range(4):
            rb = QRadioButton(str(i + 1))
            self.cmp_group.addButton(rb, i)
            bar.addWidget(rb)
        self.cmp_group.idToggled.connect(lambda i, on: on and self._select_frame(i))
        bar.addSpacing(16)
        self.cmp_mode = combo({"overlay": "Overlay", "difference": "Difference", "flicker": "Flicker",
                               "side": "Side by side"})
        self.cmp_mode.currentIndexChanged.connect(self._cmp_mode_changed)
        bar.addWidget(self.cmp_mode)
        self.cmp_opacity = QSlider(Qt.Horizontal)
        self.cmp_opacity.setRange(0, 100)
        self.cmp_opacity.setValue(50)
        self.cmp_opacity.setMaximumWidth(140)
        self.cmp_opacity.setToolTip("Opacity of the compared frame over the reference")
        self.cmp_opacity.valueChanged.connect(lambda _: self.schedule_refresh())
        bar.addWidget(QLabel("Opacity"))
        bar.addWidget(self.cmp_opacity)
        self.cmp_unaligned = QCheckBox("Before alignment")
        self.cmp_unaligned.setToolTip("Show the frame without any transform, to judge the improvement")
        self.cmp_unaligned.toggled.connect(lambda _: self.schedule_refresh())
        bar.addWidget(self.cmp_unaligned)
        self.cmp_features = QCheckBox("Features")
        self.cmp_features.setToolTip("Show the matched background features used for alignment")
        self.cmp_features.toggled.connect(lambda _: self.schedule_refresh())
        bar.addWidget(self.cmp_features)
        self.cmp_crop = QCheckBox("Crop outline")
        self.cmp_crop.setChecked(True)
        self.cmp_crop.toggled.connect(lambda _: self.schedule_refresh())
        bar.addWidget(self.cmp_crop)
        bar.addStretch(1)
        al_lay.addLayout(bar)
        self.align_view = ImageView()
        self.align_view.placeholder = "Load images to inspect alignment."
        self.align_view.overlay = self._align_overlay
        self.align_view.pressed.connect(self._align_press)
        self.align_view.dragged.connect(self._align_drag)
        self.align_view.released.connect(self._align_release)
        al_lay.addWidget(self.align_view, 1)
        hint = QLabel("Drag to move the compared frame · Shift+drag to rotate · Ctrl+drag to scale · "
                      "Arrow keys nudge (Shift = 10 px) · Ctrl+wheel zoom · double-click to fit")
        hint.setStyleSheet("color:#999; padding: 2px 6px;")
        al_lay.addWidget(hint)
        self._flicker_timer = QTimer(self, interval=400)
        self._flicker_timer.timeout.connect(self._flicker)
        self._flicker_state = False
        self.tabs.addTab(align_tab, "2 · Align")

        # Preview tab
        pv_tab = QWidget()
        pv_lay = QVBoxLayout(pv_tab)
        pv_lay.setContentsMargins(0, 0, 0, 0)
        self.preview_view = ImageView()
        self.preview_view.placeholder = "The processed animation appears here."
        pv_lay.addWidget(self.preview_view, 1)
        ctrl = QHBoxLayout()
        ctrl.setContentsMargins(6, 2, 6, 6)
        st = self.style()
        self.btn_prev = QPushButton(icon=st.standardIcon(QStyle.SP_MediaSkipBackward))
        self.btn_play = QPushButton(icon=st.standardIcon(QStyle.SP_MediaPlay))
        self.btn_next = QPushButton(icon=st.standardIcon(QStyle.SP_MediaSkipForward))
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.btn_play.clicked.connect(self.toggle_play)
        for b_ in (self.btn_prev, self.btn_play, self.btn_next):
            ctrl.addWidget(b_)
        self.timeline_slider = QSlider(Qt.Horizontal)
        self.timeline_slider.valueChanged.connect(self._seek)
        ctrl.addWidget(self.timeline_slider, 1)
        self.frame_label = QLabel("–")
        self.frame_label.setMinimumWidth(170)
        ctrl.addWidget(self.frame_label)
        ctrl.addWidget(QLabel("Speed"))
        self.speed = combo({0.25: "0.25×", 0.5: "0.5×", 1.0: "1×", 1.5: "1.5×", 2.0: "2×"})
        set_combo(self.speed, 1.0)
        self.speed.currentIndexChanged.connect(self._update_timer)
        ctrl.addWidget(self.speed)
        self.show_interp = QCheckBox("Interpolated")
        self.show_interp.setChecked(True)
        self.show_interp.setToolTip("Untick to compare with the four real frames only")
        self.show_interp.toggled.connect(lambda _: (self._sync_slider(), self._show_play_frame()))
        ctrl.addWidget(self.show_interp)
        self.show_original = QCheckBox("Original (unprocessed)")
        self.show_original.setToolTip("Compare against the untouched exposures")
        self.show_original.toggled.connect(lambda _: (self._sync_slider(), self._show_play_frame()))
        ctrl.addWidget(self.show_original)
        pv_lay.addLayout(ctrl)
        tools = QHBoxLayout()
        tools.setContentsMargins(6, 0, 6, 6)
        self.show_fillmap = QCheckBox("Show fill map (green = borrowed, yellow = inpainted, red = empty)")
        self.show_fillmap.setToolTip("Tint reconstructed areas: green = taken from another frame, "
                                     "yellow = inpainted, red = left empty. While ticked, exports "
                                     "carry the same colours.")
        self.show_fillmap.toggled.connect(lambda on: self._fillmap_toggled(on, self.show_fillmap))
        tools.addWidget(self.show_fillmap)
        tools.addSpacing(12)
        tools.addWidget(QLabel("Mask brush:"))
        self.brush_mode = combo({0: "Off", 1: "Block filling (protect)", 2: "Allow filling", 3: "Erase"},
                                "Paint on the current frame to override where pixels may be filled in "
                                "from other frames. Pauses playback.")
        self.brush_mode.currentIndexChanged.connect(self._brush_mode_changed)
        tools.addWidget(self.brush_mode)
        self.brush_size = QSpinBox()
        self.brush_size.setRange(4, 300)
        self.brush_size.setValue(40)
        self.brush_size.setSuffix(" px")
        tools.addWidget(self.brush_size)
        b = QPushButton("Clear this frame's mask")
        b.clicked.connect(self._clear_strokes)
        tools.addWidget(b)
        tools.addStretch(1)
        self.fill_label = QLabel()
        self.fill_label.setStyleSheet("color:#bbb;")
        tools.addWidget(self.fill_label)
        pv_lay.addLayout(tools)
        self.preview_view.overlay = self._preview_overlay
        self.preview_view.pressed.connect(self._brush_press)
        self.preview_view.dragged.connect(self._brush_drag)
        self.preview_view.released.connect(self._brush_release)
        self.preview_view.hovered.connect(self._brush_hover)
        self._brush_stroke = None
        self._brush_hover_pt = None
        self._fill_maps = None
        self._fill_stats = None
        self._fill_job = None
        self._play_images = None
        self._play_tl = None
        self.tabs.addTab(pv_tab, "3 · Preview")

        # ---------------- right: settings
        self.settings_panel = QWidget()
        sp = QVBoxLayout(self.settings_panel)
        sp.setContentsMargins(4, 4, 4, 4)
        sp.setSpacing(0)
        self._build_split_section(sp)
        self._build_align_section(sp)
        self._build_manual_section(sp)
        self._build_crop_section(sp)
        self._build_recon_section(sp)
        self._build_interp_section(sp)
        self._build_playback_section(sp)
        self._build_export_section(sp)
        sp.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.settings_panel)
        scroll.setMinimumWidth(400)
        dock = QDockWidget("Settings", self)
        dock.setWidget(scroll)
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setTitleBarWidget(QWidget())
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

        # ---------------- status bar
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setRange(0, 1000)
        self.progress.hide()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.hide()
        self.cancel_btn.clicked.connect(self._cancel_jobs)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(self.cancel_btn)

    # ---- settings sections
    def _build_split_section(self, parent):
        sec = Section("Import && split")
        parent.addWidget(sec)
        self.sec_split = sec
        self.split_x = SliderSpin("Vertical split", 30, 70, 0.05, 2, " %", "Position of the line between left and right frames")
        self.split_y = SliderSpin("Horizontal split", 30, 70, 0.05, 2, " %", "Position of the line between top and bottom frames")
        self.gutter_x = SliderSpin("Gap (left/right)", 0, 5, 0.05, 2, " %", "Width removed around the vertical split (film border / scanner gap)")
        self.gutter_y = SliderSpin("Gap (top/bottom)", 0, 5, 0.05, 2, " %", "Width removed around the horizontal split")
        self.border = SliderSpin("Outer border", 0, 10, 0.05, 2, " %", "Trim from the outside edges of the scan")
        for w in (self.split_x, self.split_y, self.gutter_x, self.gutter_y, self.border):
            sec.add(w)
            w.valueChanged.connect(self._split_changed)
        b = QPushButton("Auto-detect split")
        b.clicked.connect(self._auto_split)
        sec.add(b)

    def _build_align_section(self, parent):
        sec = Section("Alignment")
        parent.addWidget(sec)
        self.align_enabled = QCheckBox("Align frames automatically")
        self.align_enabled.toggled.connect(lambda _: self._align_changed(True))
        sec.add(self.align_enabled)
        self.method = combo(METHOD_LABELS, "Which kinds of difference between frames to correct")
        self.method.currentIndexChanged.connect(lambda _: self._align_changed(True))
        sec.add(row("Method", self.method))
        self.reference = combo({**{i: f"Frame {i + 1}" for i in range(4)}, -1: "Average of all frames"},
                               "Frame that stays still; the others are aligned to it. 'Average' keeps every "
                               "frame's correction as small as possible, which usually means less cropping.")
        self.reference.currentIndexChanged.connect(lambda _: self._align_changed(True))
        sec.add(row("Reference", self.reference))
        self.strategy = combo({"reference": "Each frame to the reference", "sequential": "Chain neighbouring frames"},
                              "Chaining can help when the first and last frames differ a lot")
        self.strategy.currentIndexChanged.connect(lambda _: self._align_changed(True))
        sec.add(row("Strategy", self.strategy))
        self.strength = SliderSpin("Strength", 0, 100, 1, 0, " %",
                                   "Scales the correction itself (shift, rotation, scale) towards none. "
                                   "Lower values keep more of the frame but leave some wobble.")
        self.strength.valueChanged.connect(lambda _: self._align_changed(False))
        sec.add(self.strength)
        self.match_exposure = QCheckBox("Match exposure && colour to the reference")
        self.match_exposure.setToolTip("Removes brightness/colour flicker between lenses (off keeps the original look)")
        self.match_exposure.toggled.connect(lambda _: self._changed("tone"))
        sec.add(self.match_exposure)
        # advanced
        adv = Section("Advanced alignment", expanded=False)
        adv.button.setStyleSheet("QToolButton { border: none; padding: 4px 2px; color: #ccc; }")
        sec.add(adv)
        self.max_shift = SliderSpin("Max shift", 0, 40, 0.5, 1, " %", "Largest allowed movement, as % of the frame's longer side")
        self.max_rot = SliderSpin("Max rotation", 0, 30, 0.1, 1, " °")
        self.max_scale = SliderSpin("Max scale", 0, 30, 0.1, 1, " %", "Largest allowed zoom difference (also limits shear)")
        self.max_persp = SliderSpin("Max perspective", 0, 50, 0.5, 1, "", "Limit on perspective distortion (homography only)")
        for w in (self.max_shift, self.max_rot, self.max_scale, self.max_persp):
            adv.add(w)
            w.valueChanged.connect(lambda _: self._align_changed(False))
        self.features = QSpinBox()
        self.features.setRange(500, 30000)
        self.features.setSingleStep(500)
        self.features.setKeyboardTracking(False)
        self.features.valueChanged.connect(lambda _: self._align_changed(True))
        adv.add(row("Features", self.features, "Number of feature points detected per frame"))
        self.ratio = SliderSpin("Match sensitivity", 0.5, 0.95, 0.01, 2, "",
                                "Higher accepts more (and less certain) feature matches")
        self.ratio.valueChanged.connect(lambda _: self._align_changed(True))
        adv.add(self.ratio)
        self.ecc = QCheckBox("Refine with ECC (sub-pixel)")
        self.ecc.toggled.connect(lambda _: self._align_changed(True))
        adv.add(self.ecc)
        self.ignore_motion = QCheckBox("Ignore moving subjects")
        self.ignore_motion.setToolTip("Exclude areas that change between frames from the fine refinement")
        self.ignore_motion.toggled.connect(lambda _: self._align_changed(True))
        adv.add(self.ignore_motion)
        self.work_size = QSpinBox()
        self.work_size.setRange(600, 4000)
        self.work_size.setSingleStep(200)
        self.work_size.setKeyboardTracking(False)
        self.work_size.valueChanged.connect(lambda _: self._align_changed(True))
        adv.add(row("Analysis size", self.work_size, "Longest side (px) used to measure alignment. "
                                                       "Transforms are always applied at full resolution."))
        hb = QHBoxLayout()
        self.anchor_btn = QPushButton("Draw anchor region")
        self.anchor_btn.setCheckable(True)
        self.anchor_btn.setToolTip("Drag a rectangle in the Align view around something that should stay "
                                   "perfectly still (e.g. a building). Alignment will use only that area.")
        self.anchor_btn.toggled.connect(self._anchor_mode)
        hb.addWidget(self.anchor_btn)
        b = QPushButton("Clear anchor")
        b.clicked.connect(self._clear_anchor)
        hb.addWidget(b)
        adv.add(hb)
        b = QPushButton("Re-run alignment")
        b.clicked.connect(lambda: self.start_alignment(force=True))
        sec.add(b)

    def _build_manual_section(self, parent):
        sec = Section("Manual adjustment")
        parent.addWidget(sec)
        self.manual_label = QLabel()
        sec.add(self.manual_label)
        grid = QGridLayout()
        self.m_dx = QDoubleSpinBox(); self.m_dx.setRange(-5000, 5000); self.m_dx.setDecimals(1); self.m_dx.setSuffix(" px")
        self.m_dy = QDoubleSpinBox(); self.m_dy.setRange(-5000, 5000); self.m_dy.setDecimals(1); self.m_dy.setSuffix(" px")
        self.m_rot = QDoubleSpinBox(); self.m_rot.setRange(-45, 45); self.m_rot.setDecimals(2); self.m_rot.setSingleStep(0.05); self.m_rot.setSuffix(" °")
        self.m_scale = QDoubleSpinBox(); self.m_scale.setRange(50, 200); self.m_scale.setDecimals(2); self.m_scale.setSingleStep(0.1); self.m_scale.setSuffix(" %")
        for i, (lab, w) in enumerate((("Move X", self.m_dx), ("Move Y", self.m_dy), ("Rotate", self.m_rot),
                                      ("Scale", self.m_scale))):
            grid.addWidget(QLabel(lab), i // 2, (i % 2) * 2)
            grid.addWidget(w, i // 2, (i % 2) * 2 + 1)
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self._manual_changed)
        sec.add(grid)
        hb = QHBoxLayout()
        b = QPushButton("Reset this frame")
        b.clicked.connect(self._reset_manual)
        hb.addWidget(b)
        b = QPushButton("Reset all frames")
        b.clicked.connect(lambda: self._reset_manual(all_frames=True))
        hb.addWidget(b)
        sec.add(hb)

    def _build_crop_section(self, parent):
        sec = Section("Crop && canvas")
        parent.addWidget(sec)
        self.crop_mode = combo(CROP_MODE_LABELS)
        self.crop_mode.currentIndexChanged.connect(lambda _: self._crop_changed())
        sec.add(row("Mode", self.crop_mode))
        self.aspect = combo({k: ("Free" if k == "free" else "Original frame" if k == "original" else k) for k in ASPECTS})
        self.aspect.currentIndexChanged.connect(lambda _: self._crop_changed())
        sec.add(row("Aspect ratio", self.aspect))
        self.extra_x = SliderSpin("Extra crop", -10, 20, 0.1, 1, " %",
                                  "Crop further in (positive) or keep more edge (negative, leaves empty corners)")
        self.extra_x.valueChanged.connect(lambda _: self._crop_changed())
        sec.add(self.extra_x)
        self.lock_extra = QCheckBox("Same horizontally and vertically")
        self.lock_extra.toggled.connect(lambda _: self._crop_changed())
        sec.add(self.lock_extra)
        self.extra_y = SliderSpin("Extra crop (vert.)", -10, 20, 0.1, 1, " %")
        self.extra_y.valueChanged.connect(lambda _: self._crop_changed())
        sec.add(self.extra_y)
        # manual
        self.manual_box = QWidget()
        g = QGridLayout(self.manual_box)
        g.setContentsMargins(0, 0, 0, 0)
        self.crop_l, self.crop_t, self.crop_r, self.crop_b = [QDoubleSpinBox() for _ in range(4)]
        for i, (lab, w) in enumerate((("Left", self.crop_l), ("Top", self.crop_t), ("Right", self.crop_r),
                                      ("Bottom", self.crop_b))):
            w.setRange(-50, 150)
            w.setDecimals(1)
            w.setSuffix(" %")
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _: self._crop_changed())
            g.addWidget(QLabel(lab), i // 2, (i % 2) * 2)
            g.addWidget(w, i // 2, (i % 2) * 2 + 1)
        b = QPushButton("Start from automatic crop")
        b.clicked.connect(self._manual_from_auto)
        g.addWidget(b, 2, 0, 1, 4)
        sec.add(self.manual_box)
        # fixed
        self.fixed_box = QWidget()
        g = QGridLayout(self.fixed_box)
        g.setContentsMargins(0, 0, 0, 0)
        self.fixed_w, self.fixed_h = QSpinBox(), QSpinBox()
        for w in (self.fixed_w, self.fixed_h):
            w.setRange(16, 20000)
            w.setSuffix(" px")
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _: self._crop_changed())
        g.addWidget(QLabel("Width"), 0, 0); g.addWidget(self.fixed_w, 0, 1)
        g.addWidget(QLabel("Height"), 0, 2); g.addWidget(self.fixed_h, 0, 3)
        self.offset_x = SliderSpin("Position X", -1, 1, 0.05, 2)
        self.offset_y = SliderSpin("Position Y", -1, 1, 0.05, 2)
        for w in (self.offset_x, self.offset_y):
            w.valueChanged.connect(lambda _: self._crop_changed())
        g.addWidget(self.offset_x, 1, 0, 1, 4)
        g.addWidget(self.offset_y, 2, 0, 1, 4)
        sec.add(self.fixed_box)
        self.background = combo({"black": "Black", "white": "White", "grey": "Grey",
                                 "transparent": "Transparent (PNG/TIFF/WebP)"},
                                "What appears where no frame (and no reconstruction) has picture. "
                                "Video and GIF use black when Transparent is chosen.")
        self.background.currentIndexChanged.connect(lambda _: self._crop_changed())
        sec.add(row("Empty areas", self.background))
        self.interp = combo({"lanczos": "Lanczos (sharpest)", "cubic": "Bicubic", "linear": "Bilinear (softest)"},
                            "Resampling used when transforming frames at full resolution")
        self.interp.currentIndexChanged.connect(lambda _: self._changed("render"))
        sec.add(row("Resampling", self.interp))
        self.crop_info = QLabel()
        self.crop_info.setWordWrap(True)
        self.crop_info.setStyleSheet("color:#bbb;")
        sec.add(self.crop_info)

    def _build_recon_section(self, parent):
        sec = Section("Reconstruction (fill missing edges)")
        parent.addWidget(sec)
        self.recon_enabled = QCheckBox("Fill missing edges from the other frames")
        self.recon_enabled.setToolTip("Where alignment leaves a frame short of picture, borrow the matching "
                                      "pixels from the neighbouring exposures (static scene only).")
        self.recon_enabled.toggled.connect(lambda _: self._recon_changed())
        sec.add(self.recon_enabled)
        self.min_cover = combo({4: "All 4 frames (no filling needed)", 3: "At least 3 frames",
                                2: "At least 2 frames (recommended)", 1: "Any frame (most image)"},
                               "Automatic crop keeps every pixel that this many frames can see. "
                               "Lower = more picture, more reconstruction.")
        self.min_cover.currentIndexChanged.connect(lambda _: self._recon_changed())
        self.recon_rows = [sec.add(row("Keep area seen by", self.min_cover))]
        self.donor_mode = combo(DONOR_MODES, "Which frame missing pixels are borrowed from")
        self.donor_mode.currentIndexChanged.connect(lambda _: self._recon_changed())
        self.recon_rows.append(sec.add(row("Take pixels from", self.donor_mode)))
        self.donor_frame = combo({i: f"Frame {i + 1}" for i in range(4)})
        self.donor_frame.currentIndexChanged.connect(lambda _: self._recon_changed())
        self.donor_frame_row = sec.add(row("Donor frame", self.donor_frame))
        self.recon_conf = SliderSpin("Confidence", 0, 100, 1, 0, " %",
                                     "How sure the app must be that borrowed pixels show the static scene. "
                                     "Higher = safer against ghosting, but fills less.")
        self.recon_conf.valueChanged.connect(lambda _: self._recon_changed())
        self.recon_rows.append(sec.add(self.recon_conf))
        self.recon_dist = SliderSpin("Max fill distance", 0, 40, 0.5, 1, " %",
                                     "How far beyond a frame's own edge pixels may be borrowed (% of the long side)")
        self.recon_dist.valueChanged.connect(lambda _: self._recon_changed())
        self.recon_rows.append(sec.add(self.recon_dist))
        adv = Section("Advanced reconstruction", expanded=False)
        adv.button.setStyleSheet("QToolButton { border: none; padding: 4px 2px; color: #ccc; }")
        self.recon_rows.append(sec.add(adv))
        self.recon_blend = SliderSpin("Seam blending", 0, 5, 0.1, 1, " %", "Width of the soft transition at the seam")
        self.recon_blend.valueChanged.connect(lambda _: self._recon_changed())
        adv.add(self.recon_blend)
        self.recon_tone = QCheckBox("Match brightness/colour of borrowed pixels")
        self.recon_tone.toggled.connect(lambda _: self._recon_changed())
        adv.add(self.recon_tone)
        self.recon_inpaint = QCheckBox("Inpaint small remaining gaps")
        self.recon_inpaint.toggled.connect(lambda _: self._recon_changed())
        adv.add(self.recon_inpaint)
        self.inpaint_method = combo({"telea": "Telea (fast marching)", "ns": "Navier–Stokes"})
        self.inpaint_method.currentIndexChanged.connect(lambda _: self._recon_changed())
        adv.add(row("Inpainting", self.inpaint_method))
        self.inpaint_size = SliderSpin("Max inpaint width", 0, 5, 0.1, 1, " %",
                                       "Gaps wider than this are left empty rather than invented")
        self.inpaint_size.valueChanged.connect(lambda _: self._recon_changed())
        adv.add(self.inpaint_size)
        self.recon_grain = QCheckBox("Add matching grain to inpainted areas")
        self.recon_grain.toggled.connect(lambda _: self._recon_changed())
        adv.add(self.recon_grain)
        self.recon_bg = combo({"black": "Black", "white": "White", "grey": "Grey",
                               "transparent": "Transparent (PNG/TIFF/WebP)"},
                              "Colour used where no frame can supply pixels (same as Crop ▸ Empty areas)")
        self.recon_bg.currentIndexChanged.connect(self._recon_bg_changed)
        self.recon_rows.append(sec.add(row("Unfilled areas", self.recon_bg)))
        note = QLabel("Check the result in Preview with <i>Show fill map</i>. Paint with the mask brush "
                      "to stop filling where something moved.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#999;")
        self.recon_rows.append(sec.add(note))

    def _build_interp_section(self, parent):
        sec = Section("Interpolation (in-between frames)", expanded=False)
        parent.addWidget(sec)
        self.interp_enabled = QCheckBox("Generate in-between frames")
        self.interp_enabled.setToolTip("Adds generated frames between the four exposures for smoother motion. "
                                       "The real exposures are never changed.")
        self.interp_enabled.toggled.connect(lambda _: self._interp_changed())
        sec.add(self.interp_enabled)
        self.interp_factor = combo({2: "2× (1 new frame per gap)", 3: "3× (2 new frames)", 4: "4× (3 new frames)"})
        self.interp_factor.currentIndexChanged.connect(lambda _: self._interp_changed())
        self.interp_rows = [sec.add(row("Frame count", self.interp_factor))]
        self.interp_engine = combo(ENGINES)
        self.interp_engine.currentIndexChanged.connect(lambda _: self._interp_changed())
        self.interp_rows.append(sec.add(row("Engine", self.interp_engine)))
        self.rife_btn = QPushButton("Download RIFE…")
        self.rife_btn.setToolTip("One-time download of rife-ncnn-vulkan (MIT licence) from GitHub. "
                                 "Uses your graphics card through Vulkan, or the CPU.")
        self.rife_btn.clicked.connect(self._install_rife)
        self.interp_rows.append(sec.add(self.rife_btn))
        self.interp_safeguard = combo(SAFEGUARDS, "What happens where motion is too large or unclear to "
                                                  "interpolate: a soft cross-fade, or showing the nearest real frame.")
        self.interp_safeguard.currentIndexChanged.connect(lambda _: self._interp_changed())
        self.interp_rows.append(sec.add(row("Unclear motion", self.interp_safeguard)))
        self.interp_motion = SliderSpin("Max motion", 1, 30, 0.5, 1, " %",
                                        "Movement larger than this (% of the long side) is not interpolated")
        self.interp_motion.valueChanged.connect(lambda _: self._interp_changed())
        self.interp_rows.append(sec.add(self.interp_motion))
        self.interp_strict = SliderSpin("Strictness", 0, 100, 1, 0, " %",
                                        "Higher = falls back to the safeguard sooner (fewer warping artefacts)")
        self.interp_strict.valueChanged.connect(lambda _: self._interp_changed())
        self.interp_rows.append(sec.add(self.interp_strict))
        self.interp_share = SliderSpin("In-between time", 10, 100, 5, 0, " %",
                                       "How much of each gap the generated frames get. 100% = even split. "
                                       "Lower keeps the real frames on screen longer, so the in-betweens only "
                                       "soften the jump: a subtler effect than plain 2×.")
        self.interp_share.valueChanged.connect(lambda _: self._interp_changed())
        self.interp_rows.append(sec.add(self.interp_share))
        self.include_generated = QCheckBox("Frame export includes generated frames")
        self.include_generated.setToolTip("Individual frame export writes the whole interpolated sequence "
                                          "instead of only the four exposures")
        self.include_generated.toggled.connect(lambda _: self._interp_changed())
        self.interp_rows.append(sec.add(self.include_generated))
        note = QLabel("Works best when subjects move a little between exposures. Untick <i>Interpolated</i> "
                      "under the preview to compare with the original four frames.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#999;")
        self.interp_rows.append(sec.add(note))

    def _build_playback_section(self, parent):
        sec = Section("Playback")
        parent.addWidget(sec)
        self.duration = QSpinBox()
        self.duration.setRange(20, 5000)
        self.duration.setSingleStep(10)
        self.duration.setSuffix(" ms")
        self.duration.setKeyboardTracking(False)
        self.duration.valueChanged.connect(lambda _: self._playback_changed())
        sec.add(row("Frame duration", self.duration))
        self.play_mode = combo(PLAY_MODE_LABELS)
        self.play_mode.currentIndexChanged.connect(lambda _: self._playback_changed())
        sec.add(row("Mode", self.play_mode))
        adv = Section("Per-frame hold", expanded=False)
        adv.button.setStyleSheet("QToolButton { border: none; padding: 4px 2px; color: #ccc; }")
        g = QGridLayout()
        self.holds = []
        for i in range(4):
            w = QSpinBox()
            w.setRange(0, 5000)
            w.setSingleStep(50)
            w.setSuffix(" ms")
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _: self._playback_changed())
            g.addWidget(QLabel(f"Frame {i + 1} +"), i // 2, (i % 2) * 2)
            g.addWidget(w, i // 2, (i % 2) * 2 + 1)
            self.holds.append(w)
        adv.add(g)
        sec.add(adv)

    def _build_export_section(self, parent):
        sec = Section("Export")
        parent.addWidget(sec)
        self.fmt = QComboBox()
        for k, (label, _) in FORMATS.items():
            ok, why = format_available(k)
            self.fmt.addItem(label if ok else f"{label} (unavailable)", k)
            if not ok:
                idx = self.fmt.count() - 1
                self.fmt.model().item(idx).setEnabled(False)
                self.fmt.setItemData(idx, why, Qt.ToolTipRole)
        self.fmt.currentIndexChanged.connect(lambda _: self._export_changed())
        sec.add(row("Format", self.fmt))
        self.crf = SliderSpin("Quality (CRF)", 0, 40, 1, 0, "", "Lower is better quality and larger files. 12–18 is visually lossless for film grain.")
        self.quality = SliderSpin("Quality", 1, 100, 1, 0, "")
        self.preset = combo(["ultrafast", "fast", "medium", "slow", "veryslow"], "Slower = smaller files at the same quality")
        self.chroma = combo({"420": "4:2:0 (plays everywhere)", "444": "4:4:4 (full colour detail)"})
        self.lossless = QCheckBox("Lossless")
        self.max_width = QSpinBox()
        self.max_width.setRange(0, 20000)
        self.max_width.setSingleStep(100)
        self.max_width.setSpecialValueText("Original size")
        self.max_width.setSuffix(" px")
        self.gif_dither = combo({"sierra2_4a": "Sierra (smooth)", "floyd_steinberg": "Floyd–Steinberg",
                                 "bayer": "Ordered (Bayer)", "none": "None"})
        self.gif_palette = combo({"global": "One palette for all frames", "per-frame": "Palette per frame"})
        self.gif_colors = QSpinBox()
        self.gif_colors.setRange(16, 256)
        self.frame_format = combo({"png": "PNG (lossless, 16-bit)", "tiff": "TIFF (lossless, 16-bit)", "jpg": "JPEG",
                                   "jxl": "JPEG XL (16-bit)"})
        self.jxl_effort = QSpinBox()
        self.jxl_effort.setRange(1, 9)
        self.jxl_btn = QPushButton("Download JPEG XL encoder…")
        self.jxl_btn.setToolTip("One-time download of the official libjxl tools (BSD licence) from GitHub")
        self.jxl_btn.clicked.connect(self._install_jxl)
        self.export_fillmap = QCheckBox("Colour the fill map into the export")
        self.export_fillmap.setToolTip("Same as 'Show fill map' under the preview: green = borrowed, "
                                       "yellow = inpainted, red = empty. Needs reconstruction.")
        self.export_fillmap.toggled.connect(lambda on: self._fillmap_toggled(on, self.export_fillmap))
        self.loop_count = QSpinBox()
        self.loop_count.setRange(0, 100)
        self.loop_count.setSpecialValueText("Forever")
        self.video_repeats = QSpinBox()
        self.video_repeats.setRange(1, 200)
        self.export_rows = {
            "crf": sec.add(self.crf), "quality": sec.add(self.quality),
            "preset": sec.add(row("Encoder speed", self.preset)), "chroma": sec.add(row("Colour", self.chroma)),
            "lossless": sec.add(self.lossless), "max_width": sec.add(row("Max width", self.max_width)),
            "gif_dither": sec.add(row("Dithering", self.gif_dither)),
            "gif_palette": sec.add(row("Palette", self.gif_palette)),
            "gif_colors": sec.add(row("Colours", self.gif_colors)),
            "frame_format": sec.add(row("Image format", self.frame_format)),
            "jxl_effort": sec.add(row("JPEG XL effort", self.jxl_effort,
                                      "1 = fastest, 9 = smallest files. 7 is a good balance.")),
            "jxl_btn": sec.add(self.jxl_btn),
            "fill_map": sec.add(self.export_fillmap),
            "loop_count": sec.add(row("Loops", self.loop_count)),
            "video_repeats": sec.add(row("Repeat cycle", self.video_repeats,
                                         "Videos don't loop by themselves in most players, so the cycle is repeated")),
        }
        for w in (self.crf, self.quality):
            w.valueChanged.connect(lambda _: self._export_changed())
        for w in (self.preset, self.chroma, self.gif_dither, self.gif_palette, self.frame_format):
            w.currentIndexChanged.connect(lambda _: self._export_changed())
        for w in (self.max_width, self.gif_colors, self.loop_count, self.video_repeats, self.jxl_effort):
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _: self._export_changed())
        self.lossless.toggled.connect(lambda _: self._export_changed())
        self.export_btn = QPushButton("Export…")
        self.export_btn.setStyleSheet("font-weight:600; padding:6px;")
        self.export_btn.clicked.connect(self.export)
        sec.add(self.export_btn)
        self.export_many_btn = QPushButton("Export several formats…")
        self.export_many_btn.clicked.connect(self.export_many)
        sec.add(self.export_many_btn)

    # ================================================================== project <-> UI
    def sync_ui_from_project(self):
        p = self.session.project
        self._syncing = True
        try:
            sp = p.split
            self.split_x.setValue(sp.split_x * 100)
            self.split_y.setValue(sp.split_y * 100)
            self.gutter_x.setValue(sp.gutter_x * 100)
            self.gutter_y.setValue(sp.gutter_y * 100)
            self.border.setValue(sp.border * 100)
            a = p.align
            self.align_enabled.setChecked(a.enabled)
            set_combo(self.method, a.method)
            set_combo(self.reference, a.reference)
            set_combo(self.strategy, a.strategy)
            self.strength.setValue(a.strength * 100)
            self.max_shift.setValue(a.max_shift * 100)
            self.max_rot.setValue(a.max_rotation)
            self.max_scale.setValue(a.max_scale * 100)
            self.max_persp.setValue(a.max_perspective * 100)
            self.features.setValue(int(a.features))
            self.ratio.setValue(a.match_ratio)
            self.ecc.setChecked(a.refine_ecc)
            self.ignore_motion.setChecked(a.ignore_motion)
            self.work_size.setValue(int(a.work_size))
            self.match_exposure.setChecked(p.match_exposure)
            c = p.crop
            set_combo(self.crop_mode, c.mode)
            set_combo(self.aspect, c.aspect)
            self.extra_x.setValue(c.extra_x * 100)
            self.extra_y.setValue(c.extra_y * 100)
            self.lock_extra.setChecked(c.lock_extra)
            for w, v in zip((self.crop_l, self.crop_t, self.crop_r, self.crop_b), c.manual):
                w.setValue(v * 100)
            self.fixed_w.setValue(int(c.fixed_w))
            self.fixed_h.setValue(int(c.fixed_h))
            self.offset_x.setValue(c.offset_x)
            self.offset_y.setValue(c.offset_y)
            set_combo(self.background, c.background)
            set_combo(self.interp, p.interp)
            set_combo(self.recon_bg, c.background)
            it = p.interpolation
            self.interp_enabled.setChecked(it.enabled)
            set_combo(self.interp_factor, int(it.factor))
            set_combo(self.interp_engine, it.engine)
            set_combo(self.interp_safeguard, it.safeguard)
            self.interp_motion.setValue(it.max_motion * 100)
            self.interp_strict.setValue(it.strictness * 100)
            self.interp_share.setValue(it.share * 100)
            self.include_generated.setChecked(p.export.include_generated)
            r = p.recon
            self.recon_enabled.setChecked(r.enabled)
            set_combo(self.min_cover, int(r.min_cover))
            set_combo(self.donor_mode, r.donor)
            set_combo(self.donor_frame, int(r.donor_frame))
            self.recon_conf.setValue(r.confidence * 100)
            self.recon_dist.setValue(r.max_distance * 100)
            self.recon_blend.setValue(r.blend * 100)
            self.recon_tone.setChecked(r.match_tone)
            self.recon_inpaint.setChecked(r.inpaint)
            set_combo(self.inpaint_method, r.inpaint_method)
            self.inpaint_size.setValue(r.inpaint_size * 100)
            self.recon_grain.setChecked(r.add_grain)
            pb = p.playback
            self.duration.setValue(int(pb.duration_ms))
            set_combo(self.play_mode, pb.mode)
            for w, v in zip(self.holds, list(pb.hold_ms) + [0] * 4):
                w.setValue(int(v))
            e = p.export
            set_combo(self.fmt, e.format)
            self.crf.setValue(e.crf)
            self.quality.setValue(e.quality)
            set_combo(self.preset, e.preset)
            set_combo(self.chroma, e.chroma)
            self.lossless.setChecked(e.lossless)
            self.max_width.setValue(int(e.max_width))
            set_combo(self.gif_dither, e.gif_dither)
            set_combo(self.gif_palette, e.gif_palette)
            self.gif_colors.setValue(int(e.gif_colors))
            set_combo(self.frame_format, e.frame_format)
            self.jxl_effort.setValue(int(e.jxl_effort))
            self.show_fillmap.setChecked(e.fill_map)
            self.export_fillmap.setChecked(e.fill_map)
            self.loop_count.setValue(int(pb.loop_count))
            self.video_repeats.setValue(int(pb.video_repeats))
            self._sync_manual_controls()
        finally:
            self._syncing = False
        self._update_visibility()

    def _sync_manual_controls(self):
        p = self.session.project
        ids = p.source_ids()
        sid = ids[self.selected] if self.selected < len(ids) else None
        adj = p.manual.get(sid, ManualAdjust()) if sid else ManualAdjust()
        old = self._syncing
        self._syncing = True
        self.m_dx.setValue(adj.dx)
        self.m_dy.setValue(adj.dy)
        self.m_rot.setValue(adj.rotation)
        self.m_scale.setValue(adj.scale * 100)
        self._syncing = old
        fixed = self.session.fixed_ref()
        self.manual_label.setText(f"Frame {self.selected + 1}" + (" (reference)" if fixed == self.selected else "")
                                  + " — select a frame on the left or in the Align view.")

    def _update_visibility(self):
        mode = self.crop_mode.currentData()
        self.manual_box.setVisible(mode == "manual")
        self.fixed_box.setVisible(mode == "fixed")
        auto_like = mode in ("auto", "full")
        self.extra_x.setVisible(auto_like)
        self.lock_extra.setVisible(auto_like)
        self.extra_y.setVisible(auto_like and not self.lock_extra.isChecked())
        self.aspect.parentWidget().setVisible(mode != "fixed" and mode != "full")
        self.max_persp.setVisible(self.method.currentData() == "homography")
        on = self.recon_enabled.isChecked()
        for w in self.recon_rows:
            w.setVisible(on)
        self.donor_frame_row.setVisible(on and self.donor_mode.currentData() == "frame")
        ion = self.interp_enabled.isChecked()
        for w in self.interp_rows:
            w.setVisible(ion)
        have_rife = rife_available()
        self.rife_btn.setVisible(ion and not have_rife and self.interp_engine.currentData() == "rife")
        self.rife_btn.setText("Download RIFE…")
        fmt = self.fmt.currentData()
        video = fmt in ("mp4_h264", "mp4_h265")
        jxl = fmt == "jxl" or (fmt == "frames" and self.frame_format.currentData() == "jxl")
        show = {
            "crf": video and not self.lossless.isChecked(), "preset": video, "chroma": video and not self.lossless.isChecked(),
            "lossless": video or fmt == "webp" or jxl,
            "quality": ((fmt == "webp" or jxl) and not self.lossless.isChecked())
                       or (fmt == "frames" and self.frame_format.currentData() == "jpg"),
            "jxl_effort": jxl, "jxl_btn": jxl and not jxl_available() and jxl_can_install(),
            "max_width": True, "gif_dither": fmt == "gif", "gif_palette": fmt == "gif", "gif_colors": fmt == "gif",
            "frame_format": fmt == "frames", "fill_map": self.recon_enabled.isChecked(), "loop_count": fmt in ("gif", "webp", "jxl"),
            "video_repeats": video or fmt == "mkv_ffv1",
        }
        for k, w in self.export_rows.items():
            w.setVisible(show.get(k, True))

    def _update_enabled(self):
        has = self.session.has_sources
        for a in (self.act_save, self.act_save_as, self.act_export, self.act_export_many, self.act_save_preset):
            a.setEnabled(has)
        self.export_btn.setEnabled(has)
        self.export_many_btn.setEnabled(has)
        self.sec_split.setEnabled(self.session.scan is not None)
        self.act_undo.setEnabled(self._undo_pos > 0)
        self.act_redo.setEnabled(self._undo_pos < len(self._undo) - 1)

    # ================================================================== change handlers
    def _changed(self, kind: str):
        """Central place for every settings change."""
        if self._syncing:
            return
        if kind == "split":
            self.session.invalidate()
            self._refresh_thumbs()
            self._align_timer.start()
        elif kind == "align_est":
            self._align_timer.start()
        self._undo_timer.start()
        self.schedule_refresh()

    def _split_changed(self, *_):
        if self._syncing:
            return
        sp = self.session.project.split
        sp.split_x = self.split_x.value() / 100
        sp.split_y = self.split_y.value() / 100
        sp.gutter_x = self.gutter_x.value() / 100
        sp.gutter_y = self.gutter_y.value() / 100
        sp.border = self.border.value() / 100
        self._changed("split")

    def _auto_split(self):
        if self.session.scan is None:
            return
        order = list(self.session.project.split.order)
        s = detect_split(self.session.scan)
        s.order = order
        self.session.project.split = s
        self.sync_ui_from_project()
        self._changed("split")

    def _align_changed(self, needs_estimate: bool):
        if self._syncing:
            return
        a = self.session.project.align
        a.enabled = self.align_enabled.isChecked()
        a.method = self.method.currentData()
        ref_changed = a.reference != self.reference.currentData()
        a.reference = self.reference.currentData()
        a.strategy = self.strategy.currentData()
        a.strength = self.strength.value() / 100
        a.max_shift = self.max_shift.value() / 100
        a.max_rotation = self.max_rot.value()
        a.max_scale = self.max_scale.value() / 100
        a.max_perspective = self.max_persp.value() / 100
        a.features = self.features.value()
        a.match_ratio = self.ratio.value()
        a.refine_ecc = self.ecc.isChecked()
        a.ignore_motion = self.ignore_motion.isChecked()
        a.work_size = self.work_size.value()
        self._update_visibility()
        self._sync_manual_controls()
        if ref_changed:
            self._refresh_thumbs()
        self._changed("align_est" if needs_estimate else "align")

    def _manual_changed(self, *_):
        if self._syncing or not self.session.has_sources:
            return
        p = self.session.project
        sid = p.source_ids()[self.selected]
        adj = p.adjust_for(sid)
        adj.dx, adj.dy = self.m_dx.value(), self.m_dy.value()
        adj.rotation, adj.scale = self.m_rot.value(), self.m_scale.value() / 100
        self._changed("manual")

    def _reset_manual(self, all_frames=False):
        p = self.session.project
        if all_frames:
            p.manual = {}
        else:
            p.manual.pop(p.source_ids()[self.selected], None)
        self._sync_manual_controls()
        self._changed("manual")

    def _crop_changed(self):
        if self._syncing:
            return
        c = self.session.project.crop
        c.mode = self.crop_mode.currentData()
        c.aspect = self.aspect.currentData()
        c.extra_x = self.extra_x.value() / 100
        c.extra_y = self.extra_y.value() / 100
        c.lock_extra = self.lock_extra.isChecked()
        c.manual = [self.crop_l.value() / 100, self.crop_t.value() / 100, self.crop_r.value() / 100,
                    self.crop_b.value() / 100]
        c.fixed_w, c.fixed_h = self.fixed_w.value(), self.fixed_h.value()
        c.offset_x, c.offset_y = self.offset_x.value(), self.offset_y.value()
        c.background = self.background.currentData()
        self._syncing = True
        set_combo(self.recon_bg, c.background)
        self._syncing = False
        self._update_visibility()
        self._changed("crop")

    def _recon_changed(self):
        if self._syncing:
            return
        r = self.session.project.recon
        r.enabled = self.recon_enabled.isChecked()
        r.min_cover = int(self.min_cover.currentData())
        r.donor = self.donor_mode.currentData()
        r.donor_frame = int(self.donor_frame.currentData())
        r.confidence = self.recon_conf.value() / 100
        r.max_distance = self.recon_dist.value() / 100
        r.blend = self.recon_blend.value() / 100
        r.match_tone = self.recon_tone.isChecked()
        r.inpaint = self.recon_inpaint.isChecked()
        r.inpaint_method = self.inpaint_method.currentData()
        r.inpaint_size = self.inpaint_size.value() / 100
        r.add_grain = self.recon_grain.isChecked()
        self._update_visibility()
        self._changed("recon")

    def _recon_bg_changed(self):
        if self._syncing:
            return
        set_combo(self.background, self.recon_bg.currentData())  # triggers _crop_changed

    def _interp_changed(self):
        if self._syncing:
            return
        it = self.session.project.interpolation
        it.enabled = self.interp_enabled.isChecked()
        it.factor = int(self.interp_factor.currentData())
        it.engine = self.interp_engine.currentData()
        it.safeguard = self.interp_safeguard.currentData()
        it.max_motion = self.interp_motion.value() / 100
        it.strictness = self.interp_strict.value() / 100
        it.share = self.interp_share.value() / 100
        self.session.project.export.include_generated = self.include_generated.isChecked()
        if it.engine == "rife" and not rife_available():
            self.statusBar().showMessage("RIFE isn't installed yet: optical flow is used until you download it.", 8000)
        self._update_visibility()
        self._changed("interp")

    def _install_rife(self):
        if QMessageBox.question(
                self, "Download RIFE",
                "This downloads the rife-ncnn-vulkan release from GitHub (about 430 MB, MIT licence) and keeps "
                "only the program and one model (about 25 MB) in your user folder.\n\nDownload now?") \
                != QMessageBox.Yes:
            return
        job = workers.Job(install_rife)
        job.signals.progress.connect(self._job_progress)
        job.signals.finished.connect(lambda res, j=job: (self._job_ended(j), self._update_visibility(),
                                                         self.statusBar().showMessage("RIFE installed.", 6000),
                                                         self._changed("interp")))
        job.signals.failed.connect(lambda msg, j=job: self._job_failed("RIFE download failed", msg, j))
        job.signals.cancelled.connect(lambda j=job: self._job_ended(j))
        self._export_job = job  # shares the progress bar / cancel button
        self._show_progress("Downloading RIFE…")
        workers.start(job)

    def _install_jxl(self):
        if QMessageBox.question(
                self, "Download JPEG XL encoder",
                "This downloads the official libjxl tools from GitHub (about 50 MB, BSD licence) and keeps only "
                "the encoder and decoder (about 10 MB) in your user folder.\n\nDownload now?") != QMessageBox.Yes:
            return False
        job = workers.Job(install_jxl)
        job.signals.progress.connect(self._job_progress)
        job.signals.finished.connect(lambda res, j=job: (self._job_ended(j), self._update_visibility(),
                                                         self.statusBar().showMessage(
                                                             "JPEG XL encoder installed.", 6000)))
        job.signals.failed.connect(lambda msg, j=job: self._job_failed("JPEG XL download failed", msg, j))
        job.signals.cancelled.connect(lambda j=job: self._job_ended(j))
        self._export_job = job  # shares the progress bar / cancel button
        self._show_progress("Downloading the JPEG XL encoder…")
        workers.start(job)
        return True

    def _needs_jxl(self, formats) -> bool:
        """True (and offers the download) when a JPEG XL export can't run yet."""
        e = self.session.project.export
        want = any(f == "jxl" or (f == "frames" and e.frame_format == "jxl") for f in formats)
        if not want or jxl_available():
            return False
        if jxl_can_install():
            if self._install_jxl():
                self.statusBar().showMessage("Export again once the download has finished.", 8000)
        else:
            self.error("JPEG XL needs libjxl's 'cjxl' tool on your PATH.")
        return True

    def _manual_from_auto(self):
        if not self.session.has_sources:
            return
        from ..core.canvas import CropSettings, compute_crop
        s = self.session
        try:
            r = compute_crop(s.frame_sizes(), s.matrices(), s.ref_size(),
                             CropSettings(mode="auto", aspect=s.project.crop.aspect))
        except ValueError as exc:
            self.error(str(exc))
            return
        W, H = s.ref_size()
        s.project.crop.manual = [r[0] / W, r[1] / H, r[2] / W, r[3] / H]
        self.sync_ui_from_project()
        self._changed("crop")

    def _playback_changed(self):
        if self._syncing:
            return
        pb = self.session.project.playback
        pb.duration_ms = self.duration.value()
        pb.mode = self.play_mode.currentData()
        pb.hold_ms = [w.value() for w in self.holds]
        self._update_timer()
        self._changed("playback")

    def _export_changed(self):
        if self._syncing:
            return
        e = self.session.project.export
        e.format = self.fmt.currentData()
        e.crf = int(self.crf.value())
        e.quality = int(self.quality.value())
        e.preset = self.preset.currentData()
        e.chroma = self.chroma.currentData()
        e.lossless = self.lossless.isChecked()
        e.max_width = self.max_width.value()
        e.gif_dither = self.gif_dither.currentData()
        e.gif_palette = self.gif_palette.currentData()
        e.gif_colors = self.gif_colors.value()
        e.frame_format = self.frame_format.currentData()
        e.jxl_effort = self.jxl_effort.value()
        pb = self.session.project.playback
        pb.loop_count = self.loop_count.value()
        pb.video_repeats = self.video_repeats.value()
        self._update_visibility()
        self._undo_timer.start()

    # ================================================================== frames list / order
    def _refresh_thumbs(self):
        self._thumbs_busy = True
        self.frame_list.blockSignals(True)
        self.frame_list.clear()
        if self.session.has_sources:
            try:
                frames, _ = self.session.preview_frames()
            except ValueError as exc:
                self.statusBar().showMessage(str(exc))
                frames = []
            ids = self.session.project.source_ids()
            ref = self.session.fixed_ref()
            skip = set(self.session.project.skip)
            for i, f in enumerate(frames):
                small, _ = downscale(f, 220)
                used = ids[i] not in skip
                label = f"{i + 1} · {self._id_label(ids[i])}"
                label += "  (reference)" if i == ref and used else "" if used else "  (not used)"
                item = QListWidgetItem(QIcon(QPixmap.fromImage(to_qimage(small))), label)
                item.setData(Qt.UserRole, ids[i])
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if used else Qt.Unchecked)
                item.setToolTip("Untick to leave this frame out (for example a blank frame from a stuck shutter). "
                                "At least two frames must stay in use.")
                self.frame_list.addItem(item)
            self.frame_list.setCurrentRow(self.selected)
        self.frame_list.blockSignals(False)
        self._thumbs_busy = False

    def _frame_use_changed(self, item):
        if getattr(self, "_thumbs_busy", False):
            return
        sid = item.data(Qt.UserRole)
        p = self.session.project
        skip = [x for x in p.skip if x != sid]
        if item.checkState() != Qt.Checked:
            skip.append(sid)
        if len(set(p.source_ids()) - set(skip)) < 2:
            self.statusBar().showMessage("At least two frames must stay in use.", 6000)
            QTimer.singleShot(0, self._refresh_thumbs)
            return
        if skip == p.skip:
            return
        p.skip = skip
        QTimer.singleShot(0, self._refresh_thumbs)
        self._changed("align_est")

    @staticmethod
    def _id_label(sid: str) -> str:
        return {"TL": "top-left", "TR": "top-right", "BL": "bottom-left", "BR": "bottom-right"}.get(sid, f"file {sid}")

    def _order_from_list(self, *_):
        if getattr(self, "_thumbs_busy", False):
            return
        ids = [self.frame_list.item(i).data(Qt.UserRole) for i in range(self.frame_list.count())]
        if len(ids) == 4 and ids != self.session.project.split.order:
            self.session.project.split.order = ids
            QTimer.singleShot(0, lambda: self._changed("split"))

    def _reverse_order(self):
        if not self.session.has_sources:
            return
        self.session.project.split.order = self.session.project.split.order[::-1]
        self._changed("split")

    def _default_order(self):
        if not self.session.has_sources:
            return
        self.session.project.split.order = list(DEFAULT_ORDER) if self.session.scan is not None else ["1", "2", "3", "4"]
        self._changed("split")

    def _select_frame(self, i: int):
        if i is None or i < 0 or i > 3:
            return
        self.selected = i
        if self.frame_list.currentRow() != i:
            self.frame_list.blockSignals(True)
            self.frame_list.setCurrentRow(i)
            self.frame_list.blockSignals(False)
        b = self.cmp_group.button(i)
        if b and not b.isChecked():
            b.blockSignals(True)
            b.setChecked(True)
            b.blockSignals(False)
        self._sync_manual_controls()
        self._update_diag()
        self.schedule_refresh()

    # ================================================================== alignment job
    def start_alignment(self, force=False):
        s = self.session
        if not s.has_sources or not s.project.align.enabled:
            self.schedule_refresh()
            return
        try:
            key, frames, settings = s.alignment_inputs()
        except ValueError as exc:
            self.error(str(exc))
            return
        if force:
            s._align_results.pop(key, None)
        elif key in s._align_results:
            self.schedule_refresh()
            return
        if self._align_job is not None:
            self._align_job.cancel()
        job = workers.Job(al.estimate_all, frames, settings)
        job.signals.progress.connect(self._job_progress)
        job.signals.finished.connect(lambda res, k=key, j=job: self._alignment_done(k, res, j))
        job.signals.failed.connect(lambda msg, j=job: self._job_failed("Alignment failed", msg, j))
        job.signals.cancelled.connect(lambda j=job: self._job_ended(j))
        self._align_job = job
        self._show_progress("Aligning frames…")
        workers.start(job)

    def _alignment_done(self, key, results, job):
        self.session.store_alignment(key, results)
        self._job_ended(job)
        low = [i + 1 for i, r in enumerate(results) if r.confidence < 0.5]
        msg = "Alignment done."
        if low:
            msg += f" Low confidence for frame(s) {', '.join(map(str, low))}: check them in the Align view."
        self.statusBar().showMessage(msg, 8000)
        self.schedule_refresh()

    def _job_ended(self, job):
        if job is self._align_job:
            self._align_job = None
        if job is self._export_job:
            self._export_job = None
        if self._align_job is None and self._export_job is None:
            self.progress.hide()
            self.cancel_btn.hide()

    def _job_failed(self, title, msg, job):
        self._job_ended(job)
        self.error(f"{title}: {msg}")

    def _job_progress(self, v):
        self.progress.setValue(int(v * 1000))

    def _show_progress(self, text):
        self.statusBar().showMessage(text)
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_btn.show()

    def _cancel_jobs(self):
        for j in (self._align_job, self._export_job, getattr(self, "_fill_job", None)):
            if j is not None:
                j.cancel()
        self.statusBar().showMessage("Cancelling…", 3000)

    # ================================================================== rendering
    def schedule_refresh(self):
        self._refresh_timer.start()

    def refresh(self):
        s = self.session
        self._update_enabled()
        if not s.has_sources:
            for v in (self.split_view, self.align_view, self.preview_view):
                v.set_image(None)
            self.diag.setText("")
            return
        tab = self.tabs.currentIndex()
        try:
            if tab == 0:
                self._render_split()
            elif tab == 1:
                self._render_align()
            else:
                self._render_preview()
            self._update_crop_info()
        except ValueError as exc:
            self.statusBar().showMessage(str(exc), 8000)
        self._update_diag()

    def _update_crop_info(self):
        s = self.session
        mats = s.matrices()
        rect = s.crop_rect(mats)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        cov = s.coverage(mats, rect)
        area = float(np.mean([fw * fh for fw, fh in s.frame_sizes()]))
        recon = s.project.recon.enabled
        kept = min(100.0, w * h * (1.0 if recon else cov) / area * 100)
        txt = f"Output: <b>{w} × {h}px</b> · keeps {kept:.0f}% of a frame's area"
        if cov < 0.999 and recon:
            txt += f" · <span style='color:#7cd67c'>{(1 - cov) * 100:.1f}% of the canvas is reconstructed in some frames</span>"
        elif cov < 0.999:
            txt += f" · <span style='color:#f0b030'>{(1 - cov) * 100:.1f}% of the canvas is empty in some frames</span>"
        else:
            txt += " · fully covered (stable edges)"
        if s.project.align.enabled and not s.alignment_ready():
            txt += " · <i>alignment pending</i>"
        self.crop_info.setText(txt)

    def _update_diag(self):
        s = self.session
        if not s.has_sources:
            return
        res = s.align_results() if s.project.align.enabled else None
        i = self.selected
        mats = s.matrices()
        p = al.decompose(mats[i], s.ref_size())
        L = max(s.ref_size())
        lines = [f"<b>Frame {i + 1}</b> ({self._id_label(s.project.source_ids()[i])}), {s.frame_sizes()[i][0]}×{s.frame_sizes()[i][1]}px"]
        if i == s.fixed_ref():
            lines.append("Reference frame (stays still)")
        lines.append(f"Shift {p.tx * L:+.1f}, {p.ty * L:+.1f}px · rotation {p.rotation:+.2f}°")
        lines.append(f"Scale {p.sx * 100:.2f}% × {p.sy * 100:.2f}%" + (f" · shear {p.shear:+.3f}" if abs(p.shear) > 1e-4 else ""))
        if abs(p.px) + abs(p.py) > 1e-5:
            lines.append(f"Perspective {p.px:+.3f}, {p.py:+.3f}")
        if res is not None and i != s.ref_index():  # the measured frame has no match statistics
            r = res[i]
            col = "#7c7" if r.confidence > 0.75 else "#dc5" if r.confidence > 0.5 else "#e66"
            lines.append(f"Match confidence <span style='color:{col}'><b>{r.confidence * 100:.0f}%</b></span> · "
                         f"{r.inliers} of {r.matches} features agree")
            if r.note:
                lines.append(f"<i>{r.note}</i>")
        elif s.project.align.enabled and not s.alignment_ready():
            lines.append("<i>Alignment running…</i>")
        self.diag.setText("<br>".join(lines))

    # ---- split view
    def _render_split(self):
        s = self.session
        if s.scan is None:
            self.split_view.placeholder = "Four separate frames are loaded; there is nothing to split."
            self.split_view.set_image(None)
            return
        if getattr(self, "_split_img_src", None) is not s.scan:
            small, _ = downscale(s.scan, 1800)
            self._split_qimg = to_qimage(small)
            self._split_img_src = s.scan
        self.split_view.set_image(self._split_qimg, (s.scan.shape[1], s.scan.shape[0]))

    def _split_overlay(self, p, tw, scale):
        s = self.session
        if s.scan is None:
            return
        rects = s.quadrant_rects()
        order = s.project.split.order
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        p.setFont(f)
        for q, (x0, y0, x1, y1) in rects.items():
            idx = order.index(q) if q in order else -1
            col = FRAME_COLOURS[idx % 4] if idx >= 0 else QColor(200, 200, 200)
            p.setPen(QPen(col, 2))
            p.setBrush(Qt.NoBrush)
            a, b = tw(x0, y0), tw(x1, y1)
            p.drawRect(a.x(), a.y(), b.x() - a.x(), b.y() - a.y())
            p.fillRect(a.x() + 6, a.y() + 6, 34, 26, QColor(0, 0, 0, 160))
            p.drawText(a.x() + 6, a.y() + 6, 34, 26, Qt.AlignCenter, str(idx + 1))
        H, W = s.scan.shape[:2]
        sp = s.project.split
        p.setPen(QPen(QColor(255, 255, 255, 200), 1, Qt.DashLine))
        a, b = tw(sp.split_x * W, 0), tw(sp.split_x * W, H)
        p.drawLine(a, b)
        a, b = tw(0, sp.split_y * H), tw(W, sp.split_y * H)
        p.drawLine(a, b)

    def _split_hit(self, pt: QPointF):
        s = self.session
        H, W = s.scan.shape[:2]
        sp = s.project.split
        tol = 10 / max(self.split_view.view_scale(), 1e-6)
        if abs(pt.x() - sp.split_x * W) < tol + sp.gutter_x * W:
            return "x"
        if abs(pt.y() - sp.split_y * H) < tol + sp.gutter_y * H:
            return "y"
        return None

    def _split_hover(self, pt):
        if self.session.scan is None:
            return
        hit = self._split_hit(pt)
        self.split_view.setCursor(Qt.SplitHCursor if hit == "x" else Qt.SplitVCursor if hit == "y" else Qt.ArrowCursor)

    def _split_press(self, pt, mods):
        if self.session.scan is None:
            return
        self._drag = ("split", self._split_hit(pt))

    def _split_drag(self, pt, mods):
        if not self._drag or self._drag[0] != "split" or self._drag[1] is None:
            return
        H, W = self.session.scan.shape[:2]
        sp = self.session.project.split
        if self._drag[1] == "x":
            sp.split_x = float(np.clip(pt.x() / W, 0.3, 0.7))
        else:
            sp.split_y = float(np.clip(pt.y() / H, 0.3, 0.7))
        self._syncing = True
        self.split_x.setValue(sp.split_x * 100)
        self.split_y.setValue(sp.split_y * 100)
        self._syncing = False
        self.split_view.update()

    def _split_release(self):
        if self._drag and self._drag[0] == "split" and self._drag[1]:
            self._changed("split")
        self._drag = None

    # ---- align view
    def _cmp_mode_changed(self):
        if self.cmp_mode.currentData() == "flicker":
            self._flicker_timer.start()
        else:
            self._flicker_timer.stop()
        self.schedule_refresh()

    def _flicker(self):
        self._flicker_state = not self._flicker_state
        if self.tabs.currentIndex() == 1:
            self._render_align()

    def _align_images(self):
        """Reference and selected frame, both in reference coordinates at preview scale."""
        s = self.session
        frames, scales = s.preview_frames()
        r = s.ref_index()
        i = self.selected
        W, H = s.ref_size()
        ps = scales[r]
        size = (max(1, round(W * ps)), max(1, round(H * ps)))
        mats = s.matrices()
        Mi = np.eye(3) if self.cmp_unaligned.isChecked() else mats[i]
        Mr = np.eye(3) if self.cmp_unaligned.isChecked() else mats[r]
        ref = warp_rgba(frames[r], canvas_matrix(Mr, (0, 0), ps, scales[r]), size, "linear")
        mov = warp_rgba(frames[i], canvas_matrix(Mi, (0, 0), ps, scales[i]), size, "linear")
        return to_uint8(ref), to_uint8(mov)

    def _render_align(self):
        s = self.session
        ref, mov = self._align_images()
        mode = self.cmp_mode.currentData()
        W, H = s.ref_size()
        a_ref = ref[:, :, 3:4].astype(np.float32) / 255
        a_mov = mov[:, :, 3:4].astype(np.float32) / 255
        if mode == "difference":
            d = np.abs(ref[:, :, :3].astype(np.int16) - mov[:, :, :3].astype(np.int16)).astype(np.float32)
            d = np.clip(d * 3 * a_mov * a_ref, 0, 255).astype(np.uint8)
            img = np.dstack([d, np.full(d.shape[:2], 255, np.uint8)])
            logical = (W, H)
        elif mode == "side":
            img = np.hstack([ref, mov])
            logical = (2 * W, H)
        elif mode == "flicker":
            img = mov if self._flicker_state else ref
            logical = (W, H)
        else:
            o = self.cmp_opacity.value() / 100 * a_mov
            rgb = ref[:, :, :3] * (1 - o) + mov[:, :, :3] * o
            alpha = np.maximum(a_ref, a_mov) * 255
            img = np.dstack([rgb, alpha]).astype(np.uint8)
            logical = (W, H)
        self.align_view.set_image(img, logical)

    def _align_overlay(self, p, tw, scale):
        s = self.session
        if not s.has_sources or self.cmp_mode.currentData() == "side":
            return
        try:
            if self.cmp_crop.isChecked():
                x0, y0, x1, y1 = s.crop_rect()
                draw_dashed_rect(p, tw(x0, y0), tw(x1, y1))
        except ValueError:
            pass
        a = s.project.align.anchor
        if a:
            W, H = s.ref_size()
            draw_dashed_rect(p, tw(a[0] * W, a[1] * H), tw(a[2] * W, a[3] * H), QColor(80, 220, 255))
        if self._drag and self._drag[0] == "anchor" and self._drag[2] is not None:
            draw_dashed_rect(p, tw(*self._drag[1]), tw(*self._drag[2]), QColor(80, 220, 255))
        if self.cmp_features.isChecked() and not self.cmp_unaligned.isChecked():
            res = s.align_results()
            if res is not None and res[self.selected].keypoints:
                M = s.matrices()[self.selected]
                pts = al.project(M, np.array(res[self.selected].keypoints, float))
                p.setPen(QPen(QColor(0, 255, 120), 1.2))
                p.setBrush(Qt.NoBrush)
                for x, y in pts[:2000]:
                    q = tw(x, y)
                    p.drawEllipse(q, 3, 3)

    def _align_press(self, pt, mods):
        s = self.session
        if not s.has_sources or self.cmp_mode.currentData() == "side":
            return
        if self.anchor_btn.isChecked():
            self._drag = ("anchor", (pt.x(), pt.y()), None)
            return
        if self.selected == s.fixed_ref():
            self.statusBar().showMessage("The reference frame stays still; select another frame to move it, "
                                         "or change the reference.", 5000)
            self._drag = None
            return
        adj = s.project.adjust_for(s.project.source_ids()[self.selected])
        self._drag = ("align", pt, ManualAdjust(**adj.to_dict()), mods)

    def _align_drag(self, pt, mods):
        if not self._drag:
            return
        s = self.session
        if self._drag[0] == "anchor":
            self._drag = ("anchor", self._drag[1], (pt.x(), pt.y()))
            self.align_view.update()
            return
        if self._drag[0] != "align":
            return
        _, start, adj0, mods0 = self._drag
        adj = s.project.adjust_for(s.project.source_ids()[self.selected])
        W, H = s.ref_size()
        c = QPointF(W / 2 + adj0.dx, H / 2 + adj0.dy)
        if mods0 & Qt.ShiftModifier:
            a0 = math.atan2(start.y() - c.y(), start.x() - c.x())
            a1 = math.atan2(pt.y() - c.y(), pt.x() - c.x())
            adj.rotation = adj0.rotation + math.degrees(a1 - a0)
        elif mods0 & Qt.ControlModifier:
            d0 = math.hypot(start.x() - c.x(), start.y() - c.y())
            d1 = math.hypot(pt.x() - c.x(), pt.y() - c.y())
            if d0 > 5:
                adj.scale = float(np.clip(adj0.scale * d1 / d0, 0.5, 2.0))
        else:
            adj.dx = adj0.dx + (pt.x() - start.x())
            adj.dy = adj0.dy + (pt.y() - start.y())
        self._sync_manual_controls()
        self._render_align()

    def _align_release(self, pt, mods):
        if not self._drag:
            return
        kind = self._drag[0]
        if kind == "anchor" and self._drag[2] is not None:
            W, H = self.session.ref_size()
            (x0, y0), (x1, y1) = self._drag[1], self._drag[2]
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            if (x1 - x0) > 0.03 * W and (y1 - y0) > 0.03 * H:
                self.session.project.align.anchor = [float(np.clip(x0 / W, 0, 1)), float(np.clip(y0 / H, 0, 1)),
                                                     float(np.clip(x1 / W, 0, 1)), float(np.clip(y1 / H, 0, 1))]
                self._drag = None
                self.anchor_btn.setChecked(False)
                self._changed("align_est")
                return
        self._drag = None
        if kind == "align":
            self._changed("manual")

    def _anchor_mode(self, on):
        if on:
            self.tabs.setCurrentIndex(1)
            self.statusBar().showMessage("Drag a rectangle around part of the scene that should stay perfectly still.")

    def _clear_anchor(self):
        if self.session.project.align.anchor:
            self.session.project.align.anchor = None
            self._changed("align_est")

    # ---- preview / playback
    def _play_timeline(self):
        if self._play_tl is not None and self.show_interp.isChecked() and not self.show_original.isChecked():
            return self._play_tl
        return self.session.timeline()

    def _sync_slider(self):
        tl = self._play_timeline()
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setRange(0, len(tl) - 1)
        self._play_pos = min(self._play_pos, len(tl) - 1)
        self.timeline_slider.setValue(self._play_pos)
        self.timeline_slider.blockSignals(False)

    def _render_preview(self):
        s = self.session
        recon = s.project.recon.enabled
        interp = s.project.interpolation.enabled and s.project.interpolation.factor > 1
        frames, rect, scale = s.render_preview(1400 if not interp else 1100, fill=False)
        self._preview = frames
        self._disp_gen = None
        self._preview_rect = rect
        self._preview_scale = scale
        self._fill_maps = None
        self._fill_stats = None
        self._play_images = None
        self._play_tl = None
        raw, _ = s.preview_frames()
        self._raw_preview = raw
        self._sync_slider()
        self._show_play_frame()
        if recon or interp:
            self._start_fill(frames, rect, scale, recon, interp)
        else:
            self.fill_label.setText("")

    def _start_fill(self, frames, rect, scale, recon=True, interp=False):
        import copy
        if self._fill_job is not None:
            self._fill_job.cancel()
        fill_run = self.session.preview_fill_job(frames, rect, scale) if recon else None
        settings = copy.deepcopy(self.session.project.interpolation)
        sess = self.session

        def run(progress, cancelled):
            if fill_run is not None:
                f2, maps, stats = fill_run(cancelled=cancelled)
            else:
                f2, maps, stats = frames, None, None
            if interp:
                images, tl = sess.sequence(f2, cancelled=cancelled, settings=settings)
            else:
                images, tl = None, None
            return f2, maps, stats, images, tl

        job = workers.Job(run)
        token = object()
        self._fill_token = token
        job.signals.finished.connect(lambda res, t=token, j=job: self._fill_done(res, t, j))
        job.signals.failed.connect(lambda msg, j=job: (self._fill_end(j), self.statusBar().showMessage(
            f"Preview processing failed: {msg}", 8000)))
        job.signals.cancelled.connect(lambda j=job: self._fill_end(j))
        self._fill_job = job
        self.fill_label.setText("Reconstructing…" if recon else "Interpolating…")
        workers.start(job)

    def _fill_end(self, job):
        if job is self._fill_job:
            self._fill_job = None

    def _fill_done(self, res, token, job):
        self._fill_end(job)
        if token is not getattr(self, "_fill_token", None):
            return  # settings changed meanwhile; a newer job is on its way
        frames, maps, stats, images, tl = res
        self._preview = frames
        self._disp_gen = None
        self._fill_maps = maps
        self._fill_stats = stats
        self._play_images = images
        self._play_tl = tl
        if stats is None:
            self.fill_label.setText("")
        self._sync_slider()
        self._show_play_frame()
        self._update_diag()

    def _show_play_frame(self):
        if not self._preview:
            return
        tl = self._play_timeline()
        idx, ms = tl[self._play_pos % len(tl)]
        real = idx < 4
        if self.show_original.isChecked():
            self.preview_view.set_image(self._raw_preview[idx])
        else:
            self.preview_view.set_image(self._display_frame(idx))
        if real:
            sid = self.session.project.source_ids()[idx]
            self.frame_label.setText(f"Frame {idx + 1} ({self._id_label(sid)}) · {ms} ms")
        else:
            self.frame_label.setText(f"Generated frame · {ms} ms")
        if self._fill_stats is not None and real and self._fill_stats[idx] is not None:
            st = self._fill_stats[idx]
            self.fill_label.setText(f"Frame {idx + 1}: {st.donor * 100:.1f}% borrowed · {st.inpainted * 100:.1f}% "
                                    f"inpainted · {st.unresolved * 100:.1f}% empty")

    def _display_frame(self, idx):
        """The processed frame as shown (fill-map tint, flattened on the background). Cached, so
        playback runs at full speed once each frame has been shown."""
        show_map = (self.show_fillmap.isChecked() or bool(self.brush_mode.currentData())) \
            and self._fill_maps is not None
        bg = self.session.background()
        gen = (id(self._preview), id(self._play_images), id(self._fill_maps), show_map, bg,
               self.session.project.interpolation.factor)
        if getattr(self, "_disp_gen", None) != gen:
            self._disp_gen, self._disp_cache = gen, {}
        img = self._disp_cache.get(idx)
        if img is None:
            img = self._preview[idx] if idx < 4 else self._play_images[idx]
            if show_map:
                img = self._tint(img, idx)
            if bg is not None:  # show exactly what the export will contain
                img = flatten(img, bg)
            self._disp_cache[idx] = img
        return img

    def _tint(self, img, idx):
        """Fill-map colours, the same way the export applies them (generated frames blend the
        colours of the two real frames they sit between)."""
        if idx < 4:
            return apply_overlay(img, fill_overlay(self._fill_maps[idx]))
        it = self.session.project.interpolation
        keys = generated_keys(self.session.timeline(), it.factor, True)
        n = idx - 4
        if n >= len(keys):
            return img
        a, b, t = keys[n]
        oa, ob = fill_overlay(self._fill_maps[a]), fill_overlay(self._fill_maps[b])
        return apply_overlay(img, tuple(x * (1 - t) + y * t for x, y in zip(oa, ob)))

    def _fillmap_toggled(self, on, source):
        for w in (self.show_fillmap, self.export_fillmap):
            if w is not source and w.isChecked() != on:
                w.blockSignals(True)
                w.setChecked(on)
                w.blockSignals(False)
        if not self._syncing:
            self.session.project.export.fill_map = on
            self._undo_timer.start()
        self._show_play_frame()

    # ---- mask brush
    def _current_play_frame(self) -> int:
        """Real frame shown now (for a generated frame, the real frame it starts from)."""
        tl = self._play_timeline()
        idx = tl[self._play_pos % len(tl)][0]
        if idx >= 4:
            for k in range(self._play_pos, -1, -1):
                if tl[k][0] < 4:
                    return tl[k][0]
            return 0
        return idx

    def _brush_mode_changed(self):
        if self.brush_mode.currentData():
            if self._play_timer.isActive():
                self.toggle_play()
            if not self.session.project.recon.enabled:
                self.statusBar().showMessage("The mask brush controls reconstruction; turn on "
                                             "'Fill missing edges' to see its effect.", 6000)
        self._show_play_frame()  # the fill map is shown while brushing
        self.preview_view.setCursor(Qt.CrossCursor if self.brush_mode.currentData() else Qt.ArrowCursor)

    def _to_ref(self, pt: QPointF):
        rect, sc = self._preview_rect, self._preview_scale
        return pt.x() / sc + rect[0], pt.y() / sc + rect[1]

    def _brush_radius_ref(self) -> float:
        return self.brush_size.value() / 2 / max(self.preview_view.view_scale(), 1e-6) / self._preview_scale

    def _brush_press(self, pt, mods):
        mode = self.brush_mode.currentData()
        if not mode or not self._preview or self.show_original.isChecked():
            return
        if self._play_timer.isActive():
            self.toggle_play()
        value = {1: 1, 2: 2, 3: 0}[mode]
        self._brush_stroke = (self._current_play_frame(), value, [pt])
        self.preview_view.update()

    def _brush_drag(self, pt, mods):
        self._brush_hover_pt = pt
        if self._brush_stroke is None:
            return
        pts = self._brush_stroke[2]
        last = pts[-1]
        r_img = self.brush_size.value() / 2 / max(self.preview_view.view_scale(), 1e-6)
        if math.hypot(pt.x() - last.x(), pt.y() - last.y()) > r_img * 0.35:
            pts.append(pt)
        self.preview_view.update()

    def _brush_release(self, pt, mods):
        if self._brush_stroke is None:
            return
        idx, value, pts = self._brush_stroke
        self._brush_stroke = None
        sid = self.session.project.source_ids()[idx]
        r = self._brush_radius_ref()
        lst = self.session.project.recon.strokes.setdefault(sid, [])
        for p_ in pts:
            x, y = self._to_ref(p_)
            lst.append([round(x, 1), round(y, 1), round(r, 1), value])
        self._changed("recon")

    def _brush_hover(self, pt):
        self._brush_hover_pt = pt
        if self.brush_mode.currentData():
            self.preview_view.update()

    def _clear_strokes(self):
        if not self.session.has_sources or not self._preview:
            return
        sid = self.session.project.source_ids()[self._current_play_frame()]
        if self.session.project.recon.strokes.pop(sid, None) is not None:
            self._changed("recon")

    def _preview_overlay(self, p, tw, scale):
        if not self._preview or self.show_original.isChecked():
            return
        show = self.show_fillmap.isChecked() or self.brush_mode.currentData()
        rect, sc = self._preview_rect, self._preview_scale
        if show:
            sid = self.session.project.source_ids()[self._current_play_frame()]
            cols = {1: QColor(80, 140, 255, 90), 2: QColor(80, 255, 140, 90), 0: QColor(0, 0, 0, 0)}
            p.setPen(Qt.NoPen)
            for x, y, r, v in self.session.project.recon.strokes.get(sid, []):
                if v == 0:
                    continue
                p.setBrush(cols[v])
                c = tw((x - rect[0]) * sc, (y - rect[1]) * sc)
                rr = r * sc * scale
                p.drawEllipse(c, rr, rr)
        if self._brush_stroke is not None:
            idx, value, pts = self._brush_stroke
            col = {1: QColor(80, 140, 255, 140), 2: QColor(80, 255, 140, 140), 0: QColor(255, 255, 255, 90)}[value]
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            rr = self.brush_size.value() / 2
            for q in pts:
                p.drawEllipse(tw(q.x(), q.y()), rr, rr)
        if self.brush_mode.currentData() and self._brush_hover_pt is not None:
            p.setPen(QPen(QColor(255, 255, 255, 200), 1))
            p.setBrush(Qt.NoBrush)
            rr = self.brush_size.value() / 2
            p.drawEllipse(tw(self._brush_hover_pt.x(), self._brush_hover_pt.y()), rr, rr)

    def toggle_play(self):
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        else:
            if self.tabs.currentIndex() != 2:
                self.tabs.setCurrentIndex(2)
            self._update_timer()
            self._play_timer.start()
            self.btn_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))

    def _update_timer(self):
        if not self.session.has_sources:
            return
        tl = self._play_timeline()
        ms = tl[self._play_pos % len(tl)][1]
        speed = self.speed.currentData() or 1.0
        self._play_timer.setInterval(max(10, int(ms / speed)))

    def _advance(self):
        self._step(1)
        self._update_timer()

    def _step(self, d):
        if not self.session.has_sources:
            return
        n = len(self._play_timeline())
        self._play_pos = (self._play_pos + d) % n
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setValue(self._play_pos)
        self.timeline_slider.blockSignals(False)
        self._show_play_frame()

    def _seek(self, v):
        self._play_pos = v
        self._show_play_frame()

    # ================================================================== keyboard
    def keyPressEvent(self, ev):
        k = ev.key()
        if k == Qt.Key_Space:
            self.toggle_play()
            return
        if k in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4) and not (ev.modifiers() & Qt.ControlModifier):
            self._select_frame(k - Qt.Key_1)
            return
        if self.tabs.currentIndex() == 1 and self.session.has_sources and self.selected != self.session.fixed_ref():
            step = 10.0 if ev.modifiers() & Qt.ShiftModifier else 1.0
            adj = self.session.project.adjust_for(self.session.project.source_ids()[self.selected])
            moves = {Qt.Key_Left: (-step, 0), Qt.Key_Right: (step, 0), Qt.Key_Up: (0, -step), Qt.Key_Down: (0, step)}
            if k in moves:
                adj.dx += moves[k][0]
                adj.dy += moves[k][1]
            elif k == Qt.Key_BracketLeft:
                adj.rotation -= 0.1 * step
            elif k == Qt.Key_BracketRight:
                adj.rotation += 0.1 * step
            else:
                super().keyPressEvent(ev)
                return
            self._sync_manual_controls()
            self._changed("manual")
            return
        if self.tabs.currentIndex() == 2 and k in (Qt.Key_Left, Qt.Key_Right):
            self._step(-1 if k == Qt.Key_Left else 1)
            return
        super().keyPressEvent(ev)

    def show_shortcuts(self):
        QMessageBox.information(self, "Keyboard shortcuts", (
            "Space — play / pause\n1–4 — select frame\n"
            "Align view: arrows nudge 1 px (Shift: 10 px), [ ] rotate 0.1° (Shift: 1°)\n"
            "Align view: drag = move, Shift+drag = rotate, Ctrl+drag = scale\n"
            "Ctrl+wheel or wheel — zoom, middle-drag or Alt+drag — pan, double-click — fit\n"
            "Preview: ← → step frames\nCtrl+Z / Ctrl+Y — undo / redo\nCtrl+E — export"))

    # ================================================================== undo / redo
    def _snapshot(self) -> str:
        return json.dumps(self.session.project.settings_only(), sort_keys=True)

    def _reset_undo(self):
        self._undo = [self._snapshot()]
        self._undo_pos = 0
        self._update_enabled()

    def _push_undo(self):
        snap = self._snapshot()
        if self._undo_pos >= 0 and self._undo[self._undo_pos] == snap:
            return
        self._undo = self._undo[: self._undo_pos + 1] + [snap]
        self._undo = self._undo[-200:]
        self._undo_pos = len(self._undo) - 1
        self._update_enabled()

    def _apply_snapshot(self, snap: str):
        d = json.loads(snap)
        cache = self.session.project.cached_alignment
        old_split = self.session.project.split.to_dict()
        old_skip = list(self.session.project.skip)
        p = Project.from_dict(d)
        p.cached_alignment = cache
        self.session.project = p
        if p.split.to_dict() != old_split:
            self.session.invalidate()
            self._refresh_thumbs()
        elif p.skip != old_skip:
            self._refresh_thumbs()
        self.sync_ui_from_project()
        self._align_timer.start()
        self.schedule_refresh()

    def undo(self):
        self._undo_timer.stop()
        self._push_undo()
        if self._undo_pos > 0:
            self._undo_pos -= 1
            self._apply_snapshot(self._undo[self._undo_pos])
        self._update_enabled()

    def redo(self):
        if self._undo_pos < len(self._undo) - 1:
            self._undo_pos += 1
            self._apply_snapshot(self._undo[self._undo_pos])
        self._update_enabled()

    # ================================================================== file handling
    def _last_dir(self):
        return self.settings_store.value("last_dir", str(Path.home()))

    def _remember_dir(self, path):
        self.settings_store.setValue("last_dir", str(Path(path).parent))

    def open_scan(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open 2×2 scan", self._last_dir(), IMAGE_FILTER)
        if not path:
            return
        self._load(lambda: self.session.load_scan(path), path)

    def open_frames(self, paths=None):
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(self, "Open four frames (in order)", self._last_dir(), IMAGE_FILTER)
        if not paths:
            return
        if len(paths) != 4:
            self.error(f"Please select exactly four images; {len(paths)} were selected.")
            return
        paths = sorted(paths)
        self._load(lambda: self.session.load_frames(paths), paths[0])

    def _load(self, fn, path):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.session = Session(self._keep_settings())
            fn()
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.error(str(exc))
            return
        QApplication.restoreOverrideCursor()
        self._remember_dir(path)
        self.project_path = None
        self._after_load(Path(path).name)
        self.tabs.setCurrentIndex(0 if self.session.scan is not None else 1)

    def _keep_settings(self) -> Project:
        """New sources keep the user's processing settings (but not per-image ones)."""
        p = Project()
        apply_preset(p, make_preset(self.session.project))
        p.align.anchor = None
        return p

    def _after_load(self, name):
        self.selected = 1
        self._split_img_src = None
        self.sync_ui_from_project()
        self._refresh_thumbs()
        self._reset_undo()
        self.setWindowTitle(f"{name} — {APP_NAME}")
        h = self.session.frame_sizes()
        self.statusBar().showMessage(f"Loaded {name}: frames {h[0][0]}×{h[0][1]}px, "
                                     f"{'16' if self.frames_16bit() else '8'}-bit.", 6000)
        self._select_frame(1)
        self.start_alignment()

    def frames_16bit(self):
        f = self.session.frames()
        return bool(f and f[0].dtype == np.uint16)

    def open_project(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open project", self._last_dir(), PROJECT_FILTER)
        if not path:
            return
        try:
            p = Project.load(path)
            s = Session(p)
            s.reload_sources()
        except FileNotFoundError as exc:
            self.error(f"{exc}\n\nThe project refers to an image that has moved or been deleted.")
            return
        except Exception as exc:
            self.error(f"Could not open project: {exc}")
            return
        self.session = s
        self.project_path = path
        self._remember_dir(path)
        self._after_load(Path(path).name)

    def save_project(self, save_as=False):
        if not self.session.has_sources:
            return
        path = self.project_path
        if save_as or not path:
            base = self.session.project.scan_path or (self.session.project.frame_paths or [""])[0]
            suggestion = str(Path(base).with_suffix(".ffproj")) if base else self._last_dir()
            path, _ = QFileDialog.getSaveFileName(self, "Save project", suggestion, PROJECT_FILTER)
            if not path:
                return
            if not path.endswith(".ffproj"):
                path += ".ffproj"
        try:
            self.session.project.save(path)
        except Exception as exc:
            self.error(f"Could not save the project: {exc}")
            return
        self.project_path = path
        self.statusBar().showMessage(f"Saved {path}", 5000)

    def save_preset(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save preset", self._last_dir(), "Preset (*.ffpreset)")
        if not path:
            return
        if not path.endswith(".ffpreset"):
            path += ".ffpreset"
        Path(path).write_text(json.dumps(make_preset(self.session.project), indent=2), encoding="utf-8")
        self.statusBar().showMessage(f"Preset saved: {path}", 5000)

    def load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", self._last_dir(), "Preset (*.ffpreset)")
        if not path:
            return
        try:
            apply_preset(self.session.project, json.loads(Path(path).read_text(encoding="utf-8")))
        except Exception as exc:
            self.error(f"Could not load preset: {exc}")
            return
        self.sync_ui_from_project()
        self._changed("align_est")

    def reset_settings(self):
        p = self.session.project
        fresh = Project()
        fresh.source_mode, fresh.scan_path, fresh.frame_paths = p.source_mode, p.scan_path, p.frame_paths
        fresh.split = p.split
        fresh.cached_alignment = p.cached_alignment
        fresh.skip = list(p.skip)
        self.session.project = fresh
        self.sync_ui_from_project()
        self._changed("align_est")

    # ---- drag & drop
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        paths = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if len(paths) == 1 and paths[0].endswith(".ffproj"):
            self.open_project(paths[0])
        elif len(paths) == 1:
            self.open_scan(paths[0])
        elif len(paths) == 4:
            self.open_frames(paths)
        else:
            self.error("Drop one 2×2 scan, four separate frames, or a .ffproj project.")

    # ================================================================== export
    def export(self):
        s = self.session
        if not s.has_sources:
            return
        if self._export_job is not None:
            self.error("An export is already running.")
            return
        e = s.project.export
        ok, why = format_available(e.format)
        if not ok:
            self.error(why)
            return
        if self._needs_jxl([e.format]):
            return
        base = Path(s.project.scan_path or s.project.frame_paths[0])
        if e.format == "frames":
            folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the frames", str(base.parent))
            if not folder:
                return
            target = folder
        else:
            label, ext = FORMATS[e.format]
            target, _ = QFileDialog.getSaveFileName(self, "Export animation",
                                                    str(base.with_name(base.stem + "_animated" + ext)),
                                                    f"{label} (*{ext})")
            if not target:
                return
            if not target.lower().endswith(ext):
                target += ext
        from ..core.project import export_project
        stem = base.stem

        def run(progress, cancelled):
            return export_project(s, target, stem, progress, cancelled)

        job = workers.Job(run)
        job.signals.progress.connect(self._job_progress)
        job.signals.finished.connect(lambda res, j=job: self._export_done(res, j))
        job.signals.failed.connect(lambda msg, j=job: self._job_failed("Export failed", msg, j))
        job.signals.cancelled.connect(lambda j=job: (self._job_ended(j), self.statusBar().showMessage("Export cancelled", 4000)))
        self._export_job = job
        self._show_progress("Exporting at full resolution…")
        workers.start(job)

    def export_many(self):
        s = self.session
        if not s.has_sources:
            return
        if self._export_job is not None:
            self.error("An export is already running.")
            return
        base = Path(s.project.scan_path or s.project.frame_paths[0])
        dlg = QDialog(self)
        dlg.setWindowTitle("Export several formats")
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("The frames are rendered once, then written in each format you tick. "
                             "Each format uses its settings from the Export section."))
        checks = {}
        chosen = self.settings_store.value("export_many", ["mp4_h264", "gif"]) or []
        chosen = {chosen} if isinstance(chosen, str) else set(chosen)
        for k, (label, _) in FORMATS.items():
            ok, why = format_available(k)
            if k == "frames":
                label = f"{label}: {self.frame_format.currentText()}"
            cb = QCheckBox(label if ok else f"{label} (unavailable)")
            cb.setEnabled(ok)
            cb.setToolTip(why)
            cb.setChecked(ok and k in chosen)
            checks[k] = cb
            lay.addWidget(cb)
        folder = QLineEdit(str(self.settings_store.value("export_many_dir", str(base.parent))))
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: folder.setText(
            QFileDialog.getExistingDirectory(dlg, "Output folder", folder.text()) or folder.text()))
        name = QLineEdit(base.stem + "_animated")
        g = QGridLayout()
        g.addWidget(QLabel("Folder"), 0, 0)
        g.addWidget(folder, 0, 1)
        g.addWidget(browse, 0, 2)
        g.addWidget(QLabel("Name"), 1, 0)
        g.addWidget(name, 1, 1, 1, 2)
        lay.addLayout(g)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QDialog.Accepted:
            return
        formats = [k for k, cb in checks.items() if cb.isChecked()]
        if not formats:
            return
        self.settings_store.setValue("export_many", formats)
        self.settings_store.setValue("export_many_dir", folder.text())
        if self._needs_jxl(formats):
            return
        out_dir = Path(folder.text())
        stem = name.text().strip() or base.stem
        jobs, used = [], set()
        for k in formats:
            ext = FORMATS[k][1]
            if k == "frames":
                target = str(out_dir / f"{stem}_frames")
            else:
                target = str(out_dir / f"{stem}{ext}")
                if target in used:  # H.264 and H.265 are both .mp4
                    target = str(out_dir / f"{stem}_{k.split('_')[-1]}{ext}")
            used.add(target)
            jobs.append((k, target))
        from ..core.project import export_many

        def run(progress, cancelled):
            return export_many(s, jobs, progress, cancelled)

        job = workers.Job(run)
        job.signals.progress.connect(self._job_progress)
        job.signals.finished.connect(lambda res, j=job: self._export_many_done(res, j, str(out_dir)))
        job.signals.failed.connect(lambda msg, j=job: self._job_failed("Export failed", msg, j))
        job.signals.cancelled.connect(lambda j=job: (self._job_ended(j), self.statusBar().showMessage("Export cancelled", 4000)))
        self._export_job = job
        self._show_progress(f"Exporting {len(jobs)} formats…")
        workers.start(job)

    def _export_many_done(self, res, job, folder):
        self._job_ended(job)
        failed = [(FORMATS[f][0], err) for f, _, err in res if err]
        done = len(res) - len(failed)
        self.statusBar().showMessage(f"Exported {done} of {len(res)} formats to {folder}", 10000)
        if failed:
            self.error("Some formats failed:\n\n" + "\n".join(f"{n}: {e}" for n, e in failed))

    def _export_done(self, res, job):
        self._job_ended(job)
        where = res if isinstance(res, str) else (os.path.dirname(res[0]) if res else "")
        self.statusBar().showMessage(f"Exported: {where}", 10000)

    # ================================================================== misc
    def error(self, msg: str):
        QMessageBox.warning(self, APP_NAME, msg)

    def closeEvent(self, ev):
        self._cancel_jobs()
        from PySide6.QtCore import QThreadPool
        QThreadPool.globalInstance().waitForDone(5000)
        super().closeEvent(ev)
