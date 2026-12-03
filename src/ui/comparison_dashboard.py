"""Live metadata, paint telemetry and export for a comparison session."""

from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import tempfile
import time

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QTabWidget, QVBoxLayout, QWidget)


def _size(size):
    return f"{size:,.0f} B" if abs(size) < 1024 else f"{size / 1_048_576:,.2f} MiB"


def _number(value, places=1, suffix=""):
    return "—" if value is None else f"{value:,.{places}f}{suffix}"


class Chart(QWidget):
    colors = ("#7bd2ff", "#b9f07c")

    def __init__(self, title, unit):
        super().__init__()
        self.title, self.unit = title, unit
        self.points = deque(maxlen=90)
        self.setMinimumHeight(120)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor("#e6edf3"))
        painter.drawText(12, 19, self.title)
        plot = QRectF(48, 29, max(1, self.width() - 62), max(1, self.height() - 52))
        points = list(self.points)
        ceiling = max(1., max((v for point in points for v in point[1:] if v is not None), default=0.))
        for fraction in (0., .5, 1.):
            y = plot.bottom() - fraction * plot.height()
            painter.setPen(QColor("#353e4b"))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor("#aab4c0"))
            painter.drawText(8, round(y + 4), f"{ceiling * fraction:.{1 if ceiling < 10 else 0}f}")
        if points:
            begin, end = points[0][0], points[-1][0]
            for side, color in enumerate(self.colors, start=1):
                pen = QPen(QColor(color), 2)
                if side == 2:
                    pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                line = QPolygonF()
                for point in points:
                    value = point[side]
                    if value is None:
                        painter.drawPolyline(line)
                        line.clear()
                        continue
                    x = plot.left() + (point[0] - begin) / max(1., end - begin) * plot.width()
                    y = plot.bottom() - value / ceiling * plot.height()
                    p = QPointF(x, y)
                    line.append(p)
                    painter.drawPoint(p)
                painter.drawPolyline(line)
        painter.setPen(QColor("#aab4c0"))
        painter.drawText(48, self.height() - 5, f"{self.unit} · elapsed session time →")
        painter.end()


class TrackStats:
    def __init__(self):
        self.frame = None
        self.played = self.dropped = self.count = 0
        self.decode = self.prepare = self.paint = 0.
        self.last_index = None
        self.high = self.low = None
        self.visible_seconds = 0.

    def record(self, frame, paint_ms, playing):
        self.frame = frame
        if not playing:
            self.skip(frame)
            return
        previous = self.last_index
        first = previous[1] + 1 if previous and previous[0] == frame.generation else 0
        self.dropped += max(0, frame.index - first)
        self.last_index = frame.generation, frame.index
        self.played += 1
        self.count += 1
        self.decode += frame.decode_ms
        self.prepare += frame.prepare_ms
        self.paint += paint_ms

    def skip(self, frame):
        self.last_index = frame.generation, frame.index

    def take(self, interval, visible):
        if visible:
            self.visible_seconds += interval
        fps = self.count / interval if visible else None
        if fps is not None and interval > .5:
            self.low = fps if self.low is None else min(self.low, fps)
            self.high = fps if self.high is None else max(self.high, fps)
        result = {"observed_fps": fps, "average_fps": self.played / self.visible_seconds if self.visible_seconds else None,
                  "minimum_window_fps": self.low, "maximum_window_fps": self.high,
                  "painted_frames": self.played, "dropped_frames": self.dropped,
                  "decode_ms": self.decode / self.count if self.count else None,
                  "prepare_ms": self.prepare / self.count if self.count else None,
                  "paint_ms": self.paint / self.count if self.count else None,
                  "pts_s": self.frame.pts if self.frame is not None else None}
        self.count = 0
        self.decode = self.prepare = self.paint = 0.
        return result


class ComparisonDashboard(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.infos = None
        self.stats = [TrackStats(), TrackStats()]
        self.log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="\n")
        self.started = self.last_sample = time.perf_counter()
        self.last_active = 0.
        self.metadata = {}
        self.current = {}
        self.view_mode = "split"
        cards = QHBoxLayout()
        cards.setSpacing(8)
        self.cards = {}
        for name, label in (("source", "Original size"), ("archive", ".neura size"),
                            ("saved", "Storage saved"), ("ratio", "Compression ratio")):
            card = QFrame()
            card.setObjectName("MetricCard")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(10, 5, 10, 5)
            layout.setSpacing(0)
            title = QLabel(label)
            title.setObjectName("MetricLabel")
            layout.addWidget(title)
            value = QLabel("—")
            value.setObjectName("StorageSaved" if name == "saved" else "MetricValue")
            layout.addWidget(value)
            cards.addWidget(card, 1)
            self.cards[name] = value
        self.sync = QLabel()
        self.sync.setObjectName("SessionStatus")
        self.sync.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.sync, 1)
        export = QPushButton("Save report…")
        export.clicked.connect(self.export)
        row.addWidget(export)
        tabs = QTabWidget()
        self.live = self._add_table(tabs, "Live metrics",
                                    ("Declared FPS", "Observed / average FPS", "Min / max window FPS",
                                     "Dropped / painted frames", "Decode / preparation / Qt paint"))
        self.details = self._add_table(tabs, "Media details",
                                       ("Video / audio", "Resolution", "Duration / bitrate", "Decoder"))
        charts = QWidget()
        charts_layout = QHBoxLayout(charts)
        charts_layout.setContentsMargins(0, 0, 0, 0)
        self.fps_chart = Chart("Observed FPS", "FPS")
        self.performance_chart = Chart("Decode + preparation + Qt paint", "ms per painted frame")
        charts_layout.addWidget(self.fps_chart)
        charts_layout.addWidget(self.performance_chart)
        tabs.addTab(charts, "Live graphs")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.addLayout(cards)
        layout.addLayout(row)
        layout.addWidget(tabs)

    def _add_table(self, tabs, caption, labels):
        table = QWidget()
        grid = QGridLayout(table)
        grid.setVerticalSpacing(4)
        grid.addWidget(QLabel("Original"), 0, 1)
        grid.addWidget(QLabel(".neura"), 0, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        cells = []
        for row, title in enumerate(labels, 1):
            grid.addWidget(QLabel(title), row, 0)
            values = QLabel("—"), QLabel("—")
            for col, label in enumerate(values, 1):
                label.setWordWrap(True)
                grid.addWidget(label, row, col)
            cells.append(values)
        tabs.addTab(table, caption)
        return cells

    def set_media(self, infos):
        self.infos = infos
        original, archive = infos
        source_bytes = original.bytes
        saved = source_bytes - archive.bytes
        ratio = source_bytes / archive.bytes
        media = [asdict(info) | {"average_container_bitrate_bps": info.bytes * 8 / info.duration if info.duration else None}
                 for info in infos]
        self.metadata = {"original": media[0], "archive": media[1],
                         "bytes_saved": saved, "source_to_archive_ratio": ratio,
                         "percentage_reduction": 100 * saved / source_bytes,
                         "method": "Observed FPS is unique Qt paints per visible active wall-clock second. "
                                   "Drops count decoded frames skipped between paints within the same seek generation. "
                                   "Decode and preparation are worker timings for painted frames. "
                                   "Drift compares painted video PTS. Qt paint excludes monitor scanout."}
        self.cards["source"].setText(_size(source_bytes))
        self.cards["source"].setToolTip(f"{source_bytes:,} bytes")
        self.cards["archive"].setText(_size(archive.bytes))
        self.cards["archive"].setToolTip(f"{archive.bytes:,} bytes")
        self.cards["saved"].setText(f"{100 * saved / source_bytes:.2f}%" if saved >= 0 else f"−{100 * abs(saved) / source_bytes:.2f}%")
        self.cards["saved"].setToolTip(f"{saved:,} bytes saved")
        self.cards["ratio"].setText(f"{ratio:.2f}:1")
        for slot, info in enumerate(infos):
            self.live[0][slot].setText(_number(info.fps, 3, " FPS"))
            self.live[0][slot].setToolTip(f"Reported frame rate {info.fps_ratio}" if info.fps_ratio else "")
            self.details[0][slot].setText(f"{info.video_codec} / {info.audio_codec}")
            self.details[1][slot].setText(f"{info.width} × {info.height}")
            total = media[slot]["average_container_bitrate_bps"]
            container_bitrate = _number(total / 1000 if total else None, 0, " kb/s")
            video_bitrate = _number(info.video_bitrate / 1000 if info.video_bitrate else None, 0, " kb/s")
            audio_bitrate = _number(info.audio_bitrate / 1000 if info.audio_bitrate else None, 0, " kb/s")
            self.details[2][slot].setText(f"{_number(info.duration, 2, ' s')}  /  {container_bitrate} total\n"
                                          f"{video_bitrate} video · {audio_bitrate} audio")
            self.details[3][slot].setText(info.decoder)

    def sample(self, position, active, *, force=False):
        if self.infos is None:
            return
        now = time.perf_counter()
        if not force and now - self.last_sample < 1:
            return
        interval = active - self.last_active
        if interval <= 0:
            return
        self.last_sample, self.last_active = now, active
        values = [item.take(interval, self.view_mode in ("split", side))
                  for item, side in zip(self.stats, ("original", "archive"))]
        left, right = (stats.frame for stats in self.stats)
        drift = (right.pts - left.pts) * 1000 if self.view_mode == "split" and left and right and left.generation == right.generation else None
        lag = (position - min(left.pts, right.pts)) * 1000 if drift is not None else None
        self.current = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                        "session_s": now - self.started, "timeline_s": position, "active_s": active,
                        "window_active_s": interval, "view": self.view_mode, "video_drift_ms": drift, "video_behind_clock_ms": lag,
                        "original": values[0], "archive": values[1]}
        self.log.seek(0, 2)
        self.log.write(json.dumps(self.current) + "\n")
        for slot, value in enumerate(values):
            self.live[1][slot].setText(f"{_number(value['observed_fps'])} / {_number(value['average_fps'])}")
            self.live[2][slot].setText(f"{_number(value['minimum_window_fps'])} / {_number(value['maximum_window_fps'])}")
            self.live[3][slot].setText(f"{value['dropped_frames']:,} / {value['painted_frames']:,}")
            self.live[4][slot].setText(" / ".join(_number(value[key], 2, " ms") for key in ("decode_ms", "prepare_ms", "paint_ms")))
        self.fps_chart.points.append((now, *(value["observed_fps"] for value in values)))
        self.performance_chart.points.append((now, *(sum(value[key] for key in ("decode_ms", "prepare_ms", "paint_ms"))
                                                      if value["paint_ms"] is not None else None for value in values)))
        self.fps_chart.update()
        self.performance_chart.update()

    def show_drift(self, drift, lag=None):
        if self.view_mode != "split":
            self.sync.setText("Single-pane view · press 1 for both videos and sync metrics")
            return
        self.sync.setText(f"Video PTS drift (.neura − original)  {_number(drift, 2, ' ms')}  ·  "
                          f"Video behind clock  {_number(lag, 1, ' ms')}  ·  Original (blue) / .neura (green)")

    def export(self):
        if self.infos is None:
            return
        filename, selected = QFileDialog.getSaveFileName(self, "Export comparison telemetry", "Siren-Comparison",
                                                         "JSON report (*.json);;CSV performance log (*.csv)")
        if not filename:
            return
        suffix = ".csv" if selected.startswith("CSV") else ".json"
        path = Path(filename)
        if path.suffix.lower() != suffix:
            path = path.with_suffix(suffix)
        try:
            self.write_report(path)
        except OSError as error:
            QMessageBox.warning(self, "Export comparison telemetry", str(error))

    def write_report(self, path):
        self.log.seek(0)
        # Stream the complete log so multi-hour sessions do not accumulate in RAM.
        with path.open("w", encoding="utf-8", newline="") as output:
            if path.suffix.lower() == ".csv":
                writer = None
                for line in self.log:
                    row = json.loads(line)
                    tracks = {side: row.pop(side) for side in ("original", "archive")}
                    row.update({f"{side}_{key}": value for side, stats in tracks.items() for key, value in stats.items()})
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            else:
                output.write('{"media":' + json.dumps(self.metadata) + ',"summary":' + json.dumps(self.current) + ',"samples":[')
                for index, line in enumerate(self.log):
                    output.write((",\n" if index else "\n") + line.rstrip())
                output.write("]}\n")

    def dispose(self):
        self.log.close()
