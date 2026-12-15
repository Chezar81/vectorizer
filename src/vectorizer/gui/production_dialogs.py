"""Dialogs for the result check, cut contour, and color separations."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vectorizer.domain.document import VectorDocument
from vectorizer.gui.export_dialogs import PhysicalSizeWidget
from vectorizer.gui.i18n import t, tf
from vectorizer.svg.check import QualityReport
from vectorizer.svg.cutline import DEFAULT_CUT_COLOR
from vectorizer.svg.separate import CUT_KEY, ColorLayer

CUT_COLORS: tuple[tuple[str, str], ...] = (
    ("Magenta", DEFAULT_CUT_COLOR),
    ("Red", "#ff0000"),
    ("Blue", "#0000ff"),
    ("Black", "#000000"),
)
_SEVERITY_MARK = {"ok": "✓", "info": "ℹ", "warning": "⚠"}


def _swatch(color: str | None) -> QIcon:
    """Bordered color chip; None draws an outline only (for the cut contour)."""
    pixmap = QPixmap(16, 16)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setPen(QColor("#808080"))
    if color is not None:
        painter.setBrush(QColor(color))
    painter.drawRect(0, 0, 15, 15)
    painter.end()
    return QIcon(pixmap)


def _ok_cancel(dialog: QDialog) -> QDialogButtonBox:
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


class QualityReportDialog(QDialog):
    def __init__(self, parent: QWidget | None, report: QualityReport) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("Check result"))
        heat = report.heatmap
        image = QImage(
            heat.data, heat.shape[1], heat.shape[0], heat.strides[0], QImage.Format.Format_RGBA8888
        ).copy()
        self.heatmap = QLabel()
        self.heatmap.setPixmap(
            QPixmap.fromImage(image).scaled(
                520, 520, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        )
        self.heatmap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        legend = QLabel(t("Red marks areas where the result visibly differs from the original."))
        legend.setWordWrap(True)

        stats = QFormLayout()
        stats.addRow(t("Visible deviation"), QLabel(f"{report.deviation_share * 100.0:.1f}\u00a0%"))
        stats.addRow(t("Shapes"), QLabel(str(report.path_count)))
        stats.addRow(t("Nodes"), QLabel(str(report.node_count)))
        stats.addRow(t("Colors"), QLabel(str(report.color_count)))

        self.findings = QLabel(
            "<br>".join(
                f"{_SEVERITY_MARK.get(item.severity, '•')} {tf(item.template, **item.params)}"
                for item in report.findings
            )
        )
        self.findings.setWordWrap(True)
        self.findings.setTextFormat(Qt.TextFormat.RichText)

        side = QVBoxLayout()
        side.addLayout(stats)
        side.addSpacing(8)
        side.addWidget(self.findings)
        side.addStretch(1)
        left = QVBoxLayout()
        left.addWidget(self.heatmap, 1)
        left.addWidget(legend)
        body = QHBoxLayout()
        body.addLayout(left, 3)
        body.addLayout(side, 2)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(body)
        layout.addWidget(buttons)
        self.resize(900, 600)


class CutContourDialog(QDialog):
    def __init__(self, parent: QWidget | None, document: VectorDocument) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("Cut contour"))
        _vx, _vy, vw, vh = document.view_box or (0.0, 0.0, document.width, document.height)
        self.offset = QDoubleSpinBox()
        self.offset.setRange(0.0, max(1.0, max(vw, vh) / 4.0))
        self.offset.setDecimals(1)
        self.offset.setSuffix(" px")
        self.offset.setValue(round(max(vw, vh) * 0.02, 1))
        self.offset.setToolTip(t("Distance between the artwork and the cut line, in image pixels."))
        self.color = QComboBox()
        for name, value in CUT_COLORS:
            self.color.addItem(_swatch(value), t(name), value)
        hint = QLabel(
            t(
                "Each separate part of the motif gets one outer outline. Parts closer "
                "than twice the distance merge. Remove background shapes first."
            )
        )
        hint.setWordWrap(True)
        form = QFormLayout()
        form.addRow(t("Distance"), self.offset)
        form.addRow(t("Line color"), self.color)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(_ok_cancel(self))

    def values(self) -> tuple[float, str]:
        return float(self.offset.value()), str(self.color.currentData() or DEFAULT_CUT_COLOR)


class ColorSeparationDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None,
        document: VectorDocument,
        layers: list[ColorLayer],
        *,
        stacked: bool,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(t("Export colors separately"))
        self.layers = QListWidget()
        for layer in layers:
            if layer.key == CUT_KEY:
                label = t("Cut contour")
                icon = _swatch(None)
            else:
                label = layer.key
                icon = _swatch(layer.key) if QColor(layer.key).isValid() else QIcon()
            item = QListWidgetItem(icon, f"{label}  ({layer.shape_count})")
            item.setData(Qt.ItemDataRole.UserRole, layer.key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.layers.addItem(item)
        self.format = QComboBox()
        for label, value in (("SVG", "svg"), ("PDF", "pdf"), ("DXF", "dxf")):
            self.format.addItem(t(label), value)
        self.size_options = PhysicalSizeWidget(document)
        intro = QLabel(t("One file per color. All files share the same canvas so they stay in register."))
        intro.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(self.layers, 1)
        form = QFormLayout()
        form.addRow(t("Format"), self.format)
        layout.addLayout(form)
        layout.addWidget(self.size_options)
        if stacked:
            note = QLabel(
                t(
                    "Stacked layers overlap: lower colors continue under upper ones. "
                    "Trace with Cutout mosaic for colors without overlap."
                )
            )
            note.setWordWrap(True)
            layout.addWidget(note)
        self.buttons = _ok_cancel(self)
        layout.addWidget(self.buttons)
        self.layers.itemChanged.connect(self._sync_ok)
        self._sync_ok()

    def _sync_ok(self) -> None:
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(self.selected_keys()))

    def selected_keys(self) -> list[str]:
        keys: list[str] = []
        for row in range(self.layers.count()):
            item = self.layers.item(row)
            if item.checkState() == Qt.CheckState.Checked:
                keys.append(str(item.data(Qt.ItemDataRole.UserRole)))
        return keys

    def selected_format(self) -> str:
        return str(self.format.currentData() or "svg")
