"""Reusable Qt widgets: zoomable image view, collapsible sections, labelled sliders."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QImage, QPainter, QPixmap, QColor, QBrush, QPen
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QToolButton, QFrame, QSlider, QLabel,
                               QDoubleSpinBox, QSizePolicy)

from ..core.imageio import to_uint8


def to_qimage(img: np.ndarray) -> QImage:
    """RGB/RGBA numpy (8 or 16-bit) -> QImage (copy)."""
    a = to_uint8(img)
    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    if a.ndim == 2:
        return QImage(a.data, w, h, w, QImage.Format_Grayscale8).copy()
    if a.shape[2] == 4:
        return QImage(a.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
    return QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def checker_brush(size=10) -> QBrush:
    pm = QPixmap(size * 2, size * 2)
    pm.fill(QColor(60, 60, 60))
    p = QPainter(pm)
    p.fillRect(0, 0, size, size, QColor(85, 85, 85))
    p.fillRect(size, size, size, size, QColor(85, 85, 85))
    p.end()
    return QBrush(pm)


class ImageView(QWidget):
    """Shows an image fitted to the widget, with optional zoom (Ctrl+wheel) and pan (middle drag).

    Emits mouse events in image coordinates so tools (split lines, manual nudging, anchor
    selection) can work in pixel space. ``overlay`` is called with (painter, image->widget
    transform function, scale) after the image is drawn.
    """

    pressed = Signal(QPointF, object)   # image coords, Qt.KeyboardModifiers
    dragged = Signal(QPointF, object)
    released = Signal(QPointF, object)
    hovered = Signal(QPointF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._img: QImage | None = None
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._panning = None
        self._down = False
        self.overlay = None
        self.placeholder = ""
        self.checker = True
        self.image_size = None  # logical size of the image (may differ from the pixmap when previewing)
        self._brush = checker_brush()

    def set_image(self, img: np.ndarray | QImage | None, logical_size=None):
        if img is None:
            self._img = None
        elif isinstance(img, QImage):
            self._img = img
        else:
            self._img = to_qimage(img)
        self.image_size = logical_size or (None if self._img is None else (self._img.width(), self._img.height()))
        self.update()

    def reset_zoom(self):
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self.update()

    # -- geometry
    def _fit(self):
        if self.image_size is None:
            return 1.0, QPointF(0, 0)
        iw, ih = self.image_size
        s = min((self.width() - 8) / iw, (self.height() - 8) / ih) * self._zoom
        ox = (self.width() - iw * s) / 2 + self._pan.x()
        oy = (self.height() - ih * s) / 2 + self._pan.y()
        return s, QPointF(ox, oy)

    def to_widget(self, x, y) -> QPointF:
        s, o = self._fit()
        return QPointF(o.x() + x * s, o.y() + y * s)

    def to_image(self, p: QPointF) -> QPointF:
        s, o = self._fit()
        return QPointF((p.x() - o.x()) / s, (p.y() - o.y()) / s)

    def view_scale(self) -> float:
        return self._fit()[0]

    # -- painting
    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(32, 33, 36))
        if self._img is None:
            p.setPen(QColor(150, 150, 150))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.placeholder)
            p.end()
            return
        s, o = self._fit()
        iw, ih = self.image_size
        target = QRectF(o.x(), o.y(), iw * s, ih * s)
        if self.checker and self._img.hasAlphaChannel():
            p.fillRect(target, self._brush)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.drawImage(target, self._img)
        if self.overlay:
            p.setRenderHint(QPainter.Antialiasing, True)
            self.overlay(p, self.to_widget, s)
        p.end()

    # -- interaction
    def wheelEvent(self, ev):
        if self._img is None:
            return
        factor = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        before = self.to_image(ev.position())
        self._zoom = float(np.clip(self._zoom * factor, 0.25, 32))
        after = self.to_widget(before.x(), before.y())
        self._pan += ev.position() - after
        self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MiddleButton or (ev.button() == Qt.LeftButton and ev.modifiers() & Qt.AltModifier):
            self._panning = ev.position()
            return
        if ev.button() == Qt.LeftButton and self._img is not None:
            self._down = True
            self.pressed.emit(self.to_image(ev.position()), ev.modifiers())

    def mouseMoveEvent(self, ev):
        if self._panning is not None:
            self._pan += ev.position() - self._panning
            self._panning = ev.position()
            self.update()
            return
        if self._img is None:
            return
        ip = self.to_image(ev.position())
        if self._down:
            self.dragged.emit(ip, ev.modifiers())
        else:
            self.hovered.emit(ip)

    def mouseReleaseEvent(self, ev):
        if self._panning is not None:
            self._panning = None
            return
        if self._down:
            self._down = False
            self.released.emit(self.to_image(ev.position()), ev.modifiers())

    def mouseDoubleClickEvent(self, ev):
        self.reset_zoom()


class Section(QWidget):
    """Collapsible settings section."""

    def __init__(self, title: str, expanded=True, parent=None):
        super().__init__(parent)
        self.button = QToolButton(text=title, checkable=True, checked=expanded)
        self.button.setStyleSheet("QToolButton { border: none; font-weight: 600; padding: 6px 2px; }")
        self.button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.body = QFrame()
        self.body.setVisible(expanded)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(8, 0, 4, 8)
        self.body_layout.setSpacing(6)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.button)
        lay.addWidget(self.body)
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #444;")
        lay.addWidget(line)
        self.button.toggled.connect(self._toggle)

    def _toggle(self, on):
        self.button.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)

    def add(self, w):
        if isinstance(w, QWidget):
            self.body_layout.addWidget(w)
        else:
            self.body_layout.addLayout(w)
        return w


class SliderSpin(QWidget):
    """A slider paired with a numeric box, for float values."""

    valueChanged = Signal(float)

    def __init__(self, label, lo, hi, step, decimals=2, suffix="", tooltip="", parent=None):
        super().__init__(parent)
        self._scale = 10 ** decimals
        self.label = QLabel(label)
        self.label.setMinimumWidth(110)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(int(round(lo * self._scale)), int(round(hi * self._scale)))
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setSuffix(suffix)
        self.spin.setMinimumWidth(78)
        self.spin.setKeyboardTracking(False)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.label)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        if tooltip:
            for w in (self.label, self.slider, self.spin):
                w.setToolTip(tooltip)
        self.slider.valueChanged.connect(lambda v: self._from_slider(v))
        self.spin.valueChanged.connect(lambda v: self._from_spin(v))
        self._busy = False

    def _from_slider(self, v):
        if self._busy:
            return
        self._busy = True
        self.spin.setValue(v / self._scale)
        self._busy = False
        self.valueChanged.emit(self.spin.value())

    def _from_spin(self, v):
        if self._busy:
            return
        self._busy = True
        self.slider.setValue(int(round(v * self._scale)))
        self._busy = False
        self.valueChanged.emit(v)

    def value(self) -> float:
        return self.spin.value()

    def setValue(self, v: float):
        self._busy = True
        self.spin.setValue(v)
        self.slider.setValue(int(round(v * self._scale)))
        self._busy = False


def draw_dashed_rect(p: QPainter, tl: QPointF, br: QPointF, color=QColor(255, 200, 0)):
    pen = QPen(color, 1.5, Qt.DashLine)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawRect(QRectF(tl, br))
