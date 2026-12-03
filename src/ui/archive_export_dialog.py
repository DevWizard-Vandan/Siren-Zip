"""SIREN-VLC export settings and background conversion."""

from pathlib import Path
from threading import Event

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox)

from src.hybrid.archive_export import Cancelled, export_archive


class ExportSettings(QDialog):
    def __init__(self, source, parent):
        super().__init__(parent)
        self.source = Path(source)
        self.destination = None
        self.setWindowTitle("Export / Compress to .neura")
        self.setMinimumWidth(500)
        layout = QFormLayout(self)
        description = QLabel("Export the current video as AV1 in a .neura archive. Audio samples and frame timing "
                             "are verified before the archive is saved.")
        description.setWordWrap(True)
        layout.addRow(description)
        proposal = self.source.with_suffix(".neura")
        if proposal.exists():
            proposal = self.source.with_name(f"{self.source.stem}-export.neura")
        self.path = QLineEdit(str(proposal))
        field = QHBoxLayout()
        field.addWidget(self.path, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        field.addWidget(browse)
        layout.addRow("Output file", field)
        self.encoder = QComboBox()
        self.encoder.addItem("Automatic · NVIDIA when available", "auto")
        self.encoder.addItem("NVIDIA AV1 · Hardware", "nvidia")
        self.encoder.addItem("Software AV1 · libaom", "software")
        layout.addRow("Encoder", self.encoder)
        self.quality = QSpinBox()
        self.quality.setRange(1, 63)
        self.quality.setValue(34)
        layout.addRow("AV1 quality (lower uses more space)", self.quality)
        self.speed = QSpinBox()
        self.speed.setRange(0, 8)
        self.speed.setValue(8)
        layout.addRow("Software speed (higher is faster)", self.speed)
        self.encoder.currentIndexChanged.connect(lambda: self.speed.setEnabled(self.encoder.currentData() != "nvidia"))
        note = QLabel("Supports constant-rate 8-bit SDR with one AAC or Opus track, or silent video.")
        note.setWordWrap(True)
        layout.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("PrimaryAction")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def browse(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export .neura file", self.path.text(), "Siren-Zip (*.neura)")
        if path:
            self.path.setText(path)

    def accept(self):
        text = self.path.text().strip()
        if not text:
            return
        path = Path(text).expanduser().resolve()
        if not path.suffix:
            path = path.with_suffix(".neura")
        if path.suffix.lower() != ".neura" or path.exists() or not path.parent.is_dir():
            QMessageBox.warning(self, "Archive destination", "Choose a new .neura file in an existing folder.")
            return
        self.destination = path
        super().accept()


class ExportWorker(QThread):
    progress = Signal(int, str)
    completed = Signal(object, object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, source, destination, quality, speed, parent, *, encoder="auto"):
        super().__init__(parent)
        self.source, self.destination = source, destination
        self.quality, self.speed = quality, speed
        self.encoder = encoder
        self.stop_requested = Event()

    def run(self):
        try:
            size = export_archive(self.source, self.destination, self.quality, self.speed,
                                  self.stop_requested, self.progress.emit, encoder=self.encoder)
        except Cancelled:
            self.cancelled.emit()
        except FileNotFoundError as error:
            self.failed.emit(f"{error}\nFFmpeg with AV1 encoding must be available on PATH.")
        except Exception as error:
            self.failed.emit(str(error))
        else:
            self.completed.emit(self.destination, size)
