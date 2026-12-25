"""Offline Qt viewer for camera capture, recorded clips and local evidence review."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QInputDialog, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ._viewer_jobs import CaptureJob, ExportJob, RetrySaveJob
from ._viewer_widgets import Evidence, Preview, WrapPreview
from .bundle import CaptureReceipt
from .session import Result
from .settings import CONFIG_PATH, CaptureSettings, load_settings, save_settings

_STYLE = """
QWidget { font-size: 14px; color: #1e364b; }
QMainWindow, QWidget#shell { background: #f3f6f8; }
QFrame#card { background: white; border: 1px solid #d8e2e9; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#title { font-size: 23px; font-weight: 650; }
QLabel#lead { font-size: 16px; font-weight: 600; }
QLabel#hint { color: #50677a; font-size: 13px; }
QLabel#state { color: #075c51; background: #d5f3e9; padding: 7px 12px; border-radius: 6px; font-weight: 600; }
QLabel#warning { color: #8a3909; background: #fff0df; padding: 8px; border-radius: 4px; }
QPushButton, QComboBox, QSpinBox { background: white; border: 1px solid #afc0cb;
 border-radius: 6px; padding: 8px; min-height: 18px; }
QComboBox { padding-right: 20px; }
QPushButton:hover { background: #e6f2f7; }
QPushButton:checked { background: #d5f3e9; border-color: #096b60; color: #075c51; font-weight: 600; }
QPushButton#go { color: white; background: #096b60; border-color: #096b60; font-weight: 600; }
QPushButton#go:hover { background: #004d48; }
QPushButton#stop { color: #9e321c; border-color: #c56755; }
QPushButton:disabled, QPushButton#go:disabled, QPushButton#stop:disabled,
QComboBox:disabled, QSpinBox:disabled { color: #728596; background: #edf1f4; border-color: #dae3e9; }
QPushButton:focus, QComboBox:focus, QSpinBox:focus { border-color: #017cad; }
QTableWidget { background: white; color: #1e364b; border: 1px solid #d8e2e9;
 selection-background-color: #ceeae9; selection-color: #004d48; }
QPlainTextEdit, QComboBox QAbstractItemView, QInputDialog, QMessageBox { background: white; }
QHeaderView::section { background: #eaf0f4; color: #405669; padding: 6px; border: 0; }
QScrollArea { background: transparent; border: 0; }
QSplitter::handle { background: transparent; }
"""


def _label(text: str = "", kind: str = "", wrap: bool = True) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    label.setObjectName(kind)
    label.setText(text)
    return label


def _button(text, action, kind=""):
    button = QPushButton(text)
    button.setObjectName(kind)
    button.clicked.connect(action)
    return button


def _row(*widgets):
    row = QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    return row


def _card():
    card = QFrame()
    card.setObjectName("card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(10)
    return card, layout


def _split(parent, main, controls, widths):
    splitter = QSplitter()
    splitter.setHandleWidth(12)
    splitter.setChildrenCollapsible(False)
    splitter.addWidget(main)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setMinimumWidth(315)
    scroll.setWidget(controls)
    splitter.addWidget(scroll)
    splitter.setSizes(widths)
    layout = QVBoxLayout(parent)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(splitter)


def _message(parent, title, detail):
    dialog = QMessageBox(parent)
    dialog.setTextFormat(Qt.TextFormat.PlainText)
    dialog.setWindowTitle(title)
    dialog.setText(title)
    dialog.setInformativeText(detail)
    dialog.exec()


_VIDEO = "Video (*.mp4 *.mov *.avi *.mkv *.m4v *.webm);;All files (*)"
_PHOTO = "Cap photograph (*.png *.jpg *.jpeg *.bmp *.tiff);;All files (*)"


class StorageDialog(QDialog):
    def __init__(self, parent, settings: CaptureSettings | None):
        super().__init__(parent)
        self.setWindowTitle("Camera storage")
        self.setMinimumWidth(480)
        self.folder = settings.output if settings else None
        self.settings = settings
        layout = QVBoxLayout(self)
        layout.addWidget(_label("Save each camera recording", "lead"))
        self.mode = QComboBox()
        self.mode.addItem("MP4 and every recorded frame as PNG", "frames")
        self.mode.addItem("MP4 and selected tube evidence as PNG", "evidence")
        self.mode.addItem("Temporary only • save manually in review", "temporary")
        if settings is not None:
            self.mode.setCurrentIndex(self.mode.findData(settings.images if self.folder else "temporary"))
        layout.addWidget(self.mode)
        self.choose = _button("Choose folder…", self._choose)
        layout.addWidget(self.choose)
        self.path = _label("", "lead")
        self.path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.path)
        self.note = _label("", "hint")
        layout.addWidget(self.note)
        layout.addWidget(_label(f"Configuration file\n{CONFIG_PATH}", "hint"))
        self.apply = _button("Save settings", self._save, "go")
        layout.addLayout(_row(_button("Cancel", self.reject), self.apply))
        self.mode.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def _refresh(self):
        mode = self.mode.currentData()
        self.choose.setEnabled(mode in {"frames", "evidence"})
        self.path.setVisible(mode != "temporary")
        self.path.setText(str(self.folder) if self.folder else "No folder chosen")
        self.apply.setEnabled(mode == "temporary" or (mode is not None and self.folder is not None))
        self.note.setText({
            "frames": "Saves a full image for each video frame, including background. "
                      "This can use substantial disk space. Use a private folder.",
            "evidence": "Saves the MP4, selected tube views, crops and panorama when available. "
                        "If no tube is detected, you may get only the MP4.",
            "temporary": "No automatic saves. Save the recording in review to keep it.",
        }[mode])

    def _choose(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose a private camera folder")
        if folder:
            self.folder = Path(folder)
            self._refresh()

    def _save(self):
        mode = self.mode.currentData()
        try:
            if mode == "temporary":
                self.settings = save_settings(None, "evidence")
            else:
                self.settings = save_settings(self.folder, mode)
        except (ValueError, RuntimeError, OSError) as exc:
            _message(self, "Cannot save camera settings", str(exc))
            return
        self.accept()


class CapturePane(QWidget):
    def __init__(self, owner: Window):
        super().__init__()
        self.owner = owner
        self.profile: Path | None = None
        image, left = _card()
        self.preview = Preview()
        self.preview.guide_changed.connect(self._guide_changed)
        self.reset_guide = _button("Reset guide", self.preview.reset_guide)
        self.reset_guide.setMaximumWidth(130)
        self.mirror = QPushButton("Mirror preview")
        self.mirror.setCheckable(True)
        self.mirror.setToolTip("Flip the preview left to right. Saved images, video and OCR stay unchanged.")
        self.mirror.toggled.connect(self.preview.set_mirrored)
        self.mirror.toggled.connect(
            lambda checked: self.mirror.setText("Unmirror preview" if checked else "Mirror preview"))
        self.mirror.setMaximumWidth(165)
        self.guide_hint = _label("Drag inside the box to move it. Drag an edge or corner to resize.", "hint")
        self.strip = WrapPreview()
        self.recording = _label("", "lead", False)
        self.recording.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.recording.setStyleSheet(
            "color: #9c221c; background: #fff0ee; padding: 7px; border-radius: 5px;")
        self.progress = _label("Readable sidewall", "lead")
        self.gaps = _label("", "hint")
        left.addWidget(self.recording)
        left.addWidget(self.preview, 1)
        left.addLayout(_row(self.guide_hint, self.reset_guide, self.mirror))
        left.addWidget(self.progress)
        left.addWidget(self.strip)
        left.addWidget(self.gaps)

        panel, right = _card()
        self.settings = QWidget()
        config = QVBoxLayout(self.settings)
        config.setContentsMargins(0, 0, 0, 0)
        config.addWidget(_label("Capture source", "lead"))
        self.camera = QSpinBox()
        self.camera.setRange(0, 2147483647)
        self.camera.setValue(0)
        form = QFormLayout()
        form.addRow("Camera index", self.camera)
        config.addLayout(form)
        self.storage: CaptureSettings | None = None
        self.storage_label = _label("", "hint")
        self.storage_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        config.addWidget(_button("Camera storage…", self._configure))
        config.addWidget(self.storage_label)
        self.marked = QCheckBox("The cap has markings")
        self.marked.setToolTip("Require a separate, readable top view of this same tube.")
        self.retain = QCheckBox("Include video in scan export")
        self._load_storage()
        config.addWidget(self.marked)
        config.addWidget(self.retain)
        self.retain.setToolTip("Add a copy to the reviewed scan bundle. Camera storage is separate.")
        self.profile_name = _label("No calibration profile selected", "hint")
        self.clear_profile = _button("Clear", self._clear_profile)
        self.clear_profile.setEnabled(False)
        config.addLayout(_row(_button("Choose profile…", self._profile), self.clear_profile))
        config.addWidget(self.profile_name)
        right.addWidget(self.settings)
        self.cue = _label("", "lead")
        right.addWidget(self.cue)
        self.record_help = _label("", "hint")
        right.addWidget(self.record_help)
        self.confirm = QCheckBox("Same tube, top markings in focus")
        right.addWidget(self.confirm)
        self.open = _button("Open camera preview", self._open, "go")
        self.file = _button("Process video file…", self._file)
        self.photo = _button("Inspect a single photo…", self._photo)
        self.photo.setToolTip("Read the visible side and estimate fill. A photo is always a partial view.")
        self.record = _button("Start recording", self._record, "go")
        self.top = _button("Capture top", self._top, "go")
        self.confirm.toggled.connect(self.top.setEnabled)
        self.stop = _button("Stop and review", self._stop, "stop")
        self.cancel = _button("Cancel and discard", self._cancel)
        for widget in (self.open, self.file, self.photo, self.record, self.top, self.stop, self.cancel):
            right.addWidget(widget)
        right.addStretch(1)
        _split(self, image, panel, [735, 350])
        self.reset()

    def reset(self):
        self.preview.reset()
        self.strip.clear()
        self.count = self.elapsed_ms = 0
        self.progress.setText("Readable sidewall  0%")
        self.gaps.setText("Amber marks missing areas. Keep rotating until every gap closes.")
        self.set_stage("idle", "Use a plain contrasting background. You can move and resize "
                               "the camera guide to fit your tube.")

    def _profile(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select tube profile", "", "JSON (*.json)")
        if path:
            self.profile = Path(path)
            self.profile_name.setText(self.profile.name)
            self.clear_profile.setEnabled(True)

    def _clear_profile(self):
        self.profile = None
        self.profile_name.setText("No calibration profile selected")
        self.clear_profile.setEnabled(False)

    def _load_storage(self):
        try:
            self.storage = load_settings()
        except (ValueError, RuntimeError) as exc:
            self.storage = None
            self.storage_label.setText(str(exc))
            return
        self._show_storage()

    def _show_storage(self):
        if self.storage is None:
            text = "Configure storage before using the camera."
        elif self.storage.output is None:
            text = "Temporary only. Save manually in review."
        else:
            mode = "every frame" if self.storage.images == "frames" else "selected evidence"
            text = f"Auto-save MP4 and {mode} to\n{self.storage.output}"
        self.storage_label.setText(text)
        self.retain.setText("Also copy video into scan export" if self.storage and self.storage.output
                            else "Include video in scan export")

    def _configure(self):
        dialog = StorageDialog(self, self.storage)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.storage = dialog.settings
            self._show_storage()

    def _open(self):
        if self.storage is None:
            self._configure()
        if self.storage is None:
            return
        self.owner.start(self.camera.value(), None)

    def _file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select tube video", "", _VIDEO)
        if path:
            self.owner.start(None, Path(path))

    def _record(self):
        guide = self.preview.guide_box()
        if guide is None:
            return
        self.owner.job.set_guide(guide)
        self.record.setEnabled(False)
        self.owner.job.record_requested.set()

    def _guide_changed(self, box):
        if self.owner.job is not None and self.stage in {"preview", "recording"}:
            self.owner.job.set_guide(box)

    def _photo(self):
        path, _ = QFileDialog.getOpenFileName(self, "Inspect one tube photo", "",
                                              "Image (*.png *.jpg *.jpeg *.bmp *.tiff)")
        if path:
            self.owner.start(None, None, photo=Path(path))

    def _top(self):
        if self.stage == "still":
            path, _ = QFileDialog.getOpenFileName(self, "Select the same tube’s cap", "", _PHOTO)
            if not path:
                return
            still = Path(path)
        else:
            still = None
        self.confirm.setChecked(False)
        self.owner.job.capture_top(still)

    def _stop(self):
        self.owner.job.stop_capture(False)
        self.set_stage("stopping", "Closing the source and finishing the recording.")

    def _cancel(self):
        self.owner.job.stop_capture(True)
        self.set_stage("closing", "Discarding the attempt and closing the source.")

    def set_stage(self, stage, cue):
        self.stage = stage
        camera = self.owner.job is not None and self.owner.job.camera is not None
        editing = camera and stage in {"preview", "recording"}
        self.preview.set_guide_visible(camera)
        self.preview.set_editable(editing)
        self.guide_hint.setVisible(editing)
        self.reset_guide.setVisible(editing)
        self.mirror.setVisible(stage in {"preview", "recording", "top"})
        self.owner.state.setText({
            "idle": "Ready", "opening": "Opening source", "preview": "Preview only",
            "recording": "Starting recording" if camera else "Reading video",
            "top": "Paused for cap", "still": "Cap photo", "analysis": "Analyzing",
            "closing": "Discarding", "stopping": "Stopping", "saving": "Saving capture",
        }[stage])
        self._update_recording(camera)
        self.settings.setVisible(stage == "idle")
        self.settings.setEnabled(stage == "idle")
        self.open.setVisible(stage == "idle")
        self.file.setVisible(stage == "idle")
        self.photo.setVisible(stage == "idle")
        self.record.setVisible(stage == "preview")
        self.record.setEnabled(stage == "preview" and self.preview.guide_box() is not None)
        self.top.setVisible(stage in {"top", "still"})
        self.confirm.setVisible(stage in {"top", "still"})
        self.confirm.setChecked(False)
        self.top.setEnabled(False)
        self.top.setText("Choose cap photo…" if stage == "still" else "Capture top")
        self.stop.setVisible(stage in {"recording", "top", "still"})
        self.cancel.setVisible(stage not in {"idle", "closing", "stopping", "saving"}
                               and not (camera and stage == "analysis"))
        if stage == "top":
            cue += " Keep the same tube in frame during the turn."
        self.cue.setText(cue)
        help_text = ""
        if camera and stage in {"preview", "recording", "top"}:
            auto = self.storage.output is not None
            self.stop.setText("Stop and save" if auto else "Stop and review")
            help_text = self.storage_label.text()
            if stage == "preview":
                help_text += "\nPreview only. Choose Start recording to begin."
            else:
                help_text += "\nYou can stop at 0% coverage. Cancel discards the clip."
        elif not camera:
            self.stop.setText("Stop and review")
        self.record_help.setText(help_text)
        self.record_help.setVisible(bool(help_text))

    @staticmethod
    def elapsed(ms: int) -> str:
        minutes, seconds = divmod(ms // 1000, 60)
        return f"{minutes:02d}:{seconds:02d}.{ms % 1000 // 100}"

    def _update_recording(self, camera):
        active = camera and self.stage == "recording" and self.count > 0
        self.recording.setVisible(active)
        if active:
            self.owner.state.setText("Recording")
            self.recording.setText(
                f"● REC     {self.elapsed(self.elapsed_ms)}     {self.count:,} frames")

    def refresh(self):
        latest = self.owner.job.take_preview()
        if latest is None:
            return
        image, status, top, self.count, self.elapsed_ms = latest
        self._update_recording(self.owner.job.camera is not None and not top)
        self.preview.show_frame(image, status.box if status else None, top)
        if self.stage == "preview" and not self.owner.job.record_requested.is_set():
            self.record.setEnabled(True)
        if status is None or top:
            return
        if self.stage == "recording":
            self.cue.setText(status.cue)
        self.strip.set_progress(status)
        self.progress.setText(f"Readable sidewall  {status.coverage:.1%}")
        if status.gaps:
            gaps = ", ".join(f"{a:.0f}°–{b:.0f}°" for a, b in status.gaps[:4])
            more = f" and {len(status.gaps) - 4} more" if len(status.gaps) > 4 else ""
            self.gaps.setText(f"Missing angles in amber   {gaps}{more}")
        elif not status.seam:
            self.gaps.setText("Waiting for a match to the start of the turn.")
        else:
            self.gaps.setText("The starting view matches the final strip.")

def _display(value) -> str:
    if value is None:
        return "—"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


class ReviewPane(QWidget):
    def __init__(self, owner: Window, result: Result):
        super().__init__()
        self.owner = owner
        self.result = result
        complete = result.state == "complete"
        self.choice = QComboBox()
        self.choice.setMinimumContentsLength(10)
        self.choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.canvas = Evidence()
        self.focus = _button("Show region", self.canvas.focus_region)
        self.focus.setEnabled(False)
        self.save = _button("Accept and export…" if complete else "Export incomplete scan…",
                            owner.export, "go")
        self.edit = _button("Record correction…", self._correct)
        self.edit.setEnabled(False)
        left, body = _card()
        self.partial = None if complete else result.metadata.get("partial_label")
        if (self.partial is not None and "panorama" in result.images
                and result.progress.seam and result.progress.coverage >= 1.0):
            # A complete wrap can be waiting only on its marked-cap view.
            self.partial = None
        self.partial_names: dict[str, str] = {}
        self.partial_links: dict[int, tuple[str, int]] = {}
        if self.partial is None:
            body.addWidget(_label("Source evidence", "lead"))
            body.addWidget(self.choice)
        else:
            self._partial_header(body)
        body.addWidget(self.canvas, 1)
        body.addLayout(_row(_button("Fit", self.canvas.fit), self.focus,
                            _button("−", lambda: self.canvas.zoom(0.8)),
                            _button("+", lambda: self.canvas.zoom(1.25))))
        body.addWidget(_label("Drag to pan. Scroll to zoom. Highlighted boxes mark source pixels.", "hint"))

        right, controls = _card()
        controls.addWidget(_label("Tube scan complete" if complete else "Tube scan incomplete", "lead"))
        self.video_path: Path | None = None
        self.save_video = _button("Save video…", owner.save_video, "go")
        self.video_location = _label("Temporary recording. Save it before leaving review.", "warning")
        self.video_location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.show_folder = _button("Open video folder", self._open_video_folder)
        self.show_folder.hide()
        self.retry_save = _button("Retry saving video and images…", owner.retry_save, "go")
        self.save_failure = _label("", "warning")
        self.retry_save.hide()
        self.save_failure.hide()
        self.retain = QCheckBox("Include video in export")
        if result.has_recording:
            count = result.metadata.get("frames")
            elapsed_ms = result.metadata.get("last_elapsed_ms")
            parts = ["Recording available"]
            if elapsed_ms is not None:
                parts.append(CapturePane.elapsed(elapsed_ms))
            if count is not None:
                parts.append(f"{count:,} frames")
            controls.addWidget(_label("   •   ".join(parts), "state"))
            self.retain.setChecked(result.include_recording)
            self.retain.toggled.connect(result.set_include_recording)
        controls.addWidget(self.save_failure)
        controls.addWidget(self.retry_save)
        controls.addWidget(self.video_location)
        controls.addWidget(self.save_video)
        controls.addWidget(self.show_folder)
        self.video_location.setVisible(result.has_recording)
        self.save_video.setVisible(result.has_recording)
        if owner.job.receipt is not None:
            self.capture_saved(owner.job.receipt)
        elif owner.job.save_error:
            self.capture_failed(owner.job.save_error)
        controls.addWidget(self.retain)
        self.retain.setVisible(result.has_recording)
        controls.addWidget(self.save)
        controls.addLayout(_row(_button("Retake", owner.retake),
                                _button("Discard", owner.discard)))
        self.location = _label("", "hint")
        self.location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.location.hide()
        controls.addWidget(self.location)
        if not complete:
            controls.addWidget(_label(result.reason or "Required views are missing.", "warning"))
        if self.partial is None and result.metadata.get("label_only_views"):
            controls.addWidget(_label(
                "Partial label evidence available. Select a reading to see its source. "
                "These views cannot establish fill or a complete turn.", "hint"))
        if result.errors:
            controls.addWidget(_label("\n".join(f"{name} — {message}"
                                                for name, message in result.errors.items()), "warning"))
        controls.addWidget(_label(
            "Compare each reading to the original. Tube and specimen suggestions require human review.", "hint"))
        readings = result.observations
        self.table = QTableWidget(len(readings), 3)
        self.table.setHorizontalHeaderLabels(["Field", "Reading", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(64)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(170)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for i, item in enumerate(readings):
            for j, value in enumerate((item.name, _display(item.value), item.status)):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                self.table.setItem(i, j, cell)
        controls.addWidget(self.table, 1)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(110)
        self.details.setPlainText("Select a field to inspect its source." if readings else "No readings returned.")
        controls.addWidget(self.details)
        controls.addWidget(self.edit)
        _split(self, left, right, [650, 435])
        self.choice.currentIndexChanged.connect(self._show_source)
        self.table.currentCellChanged.connect(self._select)
        self._list_images([])

    def _partial_header(self, body):
        status = self.partial["status"]
        heading = {
            "stitched": "Partial flattened label",
            "insufficient_overlap": "No label sections matched",
            "insufficient_views": "Too few views to join the label",
            "unavailable": "Flattened label unavailable",
        }[status]
        body.addWidget(_label(heading, "lead"))
        detail = self.partial["reason"]
        if status == "stitched":
            detail += " Dark gaps are missing pixels. A partial label cannot complete the scan."
        elif self.result.metadata.get("label_only_views"):
            detail += " Inspect the individual label stills below."
        body.addWidget(_label(detail, "warning"))
        self.jump = _button("", self._jump_view)
        self.jump.hide()
        body.addLayout(_row(self.choice, self.jump))
        for number, section in enumerate(self.partial["sections"], 1):
            self.partial_names[section["image"]] = f"Flattened section {number}"
            for n, source in enumerate(section["sources"], 1):
                self.partial_names[source["image"]] = f"Section {number} • still {n}"
        self.original_stills = [
            key for key in self.result.metadata.get("label_only_views", [])
            if key in self.result.images and key not in self.partial_names
        ]
        for n, key in enumerate(self.original_stills, 1):
            self.partial_names[key] = f"Original label still {n}"

    def _jump_view(self):
        link = self.partial_links.get(self.choice.currentIndex())
        if link is not None:
            self.choice.setCurrentIndex(link[1])

    def _add_partial_views(self):
        # Keep the reconstruction's largest-first order. A source's box is in the
        # original video frame, so it must not be drawn on the already cropped still.
        self.partial_links.clear()
        for number, section in enumerate(self.partial["sections"], 1):
            key = section["image"]
            section_index = self.choice.count()
            self.choice.addItem(self.partial_names[key], (key, None))
            for n, source in enumerate(section["sources"], 1):
                index = self.choice.count()
                name = f"Section {number} • still {n} • frame {source['frame']}"
                if source["time_ms"] is not None:
                    name += f" • {source['time_ms'] / 1000:.3f} s"
                self.choice.addItem(name, (source["image"], None))
                self.partial_links[index] = (f"Back to section {number}", section_index)
                if n == 1:
                    self.partial_links[section_index] = ("Show source stills", index)
        for key in self.original_stills:
            self.choice.addItem(self.partial_names[key], (key, None))

    def capture_failed(self, error: str):
        self.save_failure.setText(f"Automatic save failed. {error}\nChoose a folder to retry before leaving review.")
        self.save_failure.show()
        self.retry_save.show()

    def capture_saved(self, receipt: CaptureReceipt):
        self.save_failure.hide()
        self.retry_save.hide()
        self.video_saved(receipt.video)
        self.show_folder.setText("Open capture folder")
        self.retain.setText("Also copy video into scan export")
        self.video_location.setText(f"Saved MP4 and {receipt.image_count:,} PNG images\n{receipt.video.parent}")

    def video_saved(self, path: Path):
        self.video_path = path
        self.video_location.setStyleSheet("color: #075c51; background: #d5f3e9;")
        self.video_location.setText(f"Video saved to {path}")
        self.video_location.setToolTip(str(path))
        self.save_video.hide()
        self.show_folder.show()

    def _open_video_folder(self):
        folder = self.video_path.parent
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            _message(self, "Could not open the video folder", str(folder))

    def _list_images(self, regions):
        self.choice.blockSignals(True)
        self.choice.clear()
        # Panorama coordinates and source-frame coordinates are separate spaces.
        # Show the contributing source strips as well as the stitched region.
        sources = list(regions)
        for region in regions:
            if region.image == "panorama":
                x, y, w, h = region.box
                for patch in self.result.patches:
                    left, top, width, height = patch.box
                    if (left < x + w and left + width > x and top < y + h and top + height > y
                            and patch.source not in sources):
                        sources.append(patch.source)
        for region in sources:
            if region.image not in self.result.images:
                continue
            name = self.partial_names.get(region.image, region.image)
            if region.frame is not None:
                name += f" • frame {region.frame}"
            if region.time_ms is not None:
                name += f" • {region.time_ms / 1000:.3f} s"
            self.choice.addItem(name, (region.image, region.box))
        if self.partial is not None:
            self._add_partial_views()
        for name in sorted(self.result.images, key=lambda key: (key != "panorama", key)):
            if name not in self.partial_names:
                self.choice.addItem(name, (name, None))
        self.choice.blockSignals(False)
        if self.choice.count():
            self._show_source(0)
        else:
            self.choice.setPlaceholderText("No view available")

    def _show_source(self, index):
        if index < 0:
            return
        if self.partial is not None:
            link = self.partial_links.get(index)
            self.jump.setVisible(link is not None)
            if link is not None:
                self.jump.setText(link[0])
        key, box = self.choice.itemData(index)
        self.canvas.show_image(self.result.images[key], box)
        self.focus.setEnabled(box is not None)

    def _select(self, index, *args):
        if index < 0:
            return
        item = self.result.observations[index]
        lines = [item.name, f"Original   {_display(item.value)} {item.unit or ''}".rstrip(),
                 f"Method   {item.method}"]
        if item.reference:
            lines.append(f"Reference   {item.reference}")
        if item.confidence is not None:
            lines.append(f"Confidence   {item.confidence:.1%}")
        if item.reason:
            lines.append(item.reason)
        if item.details:
            lines.append(json.dumps(item.details, indent=2, ensure_ascii=False))
        if index in self.result.corrections:
            lines.append(f"Correction   {self.result.corrections[index]}")
        if not item.evidence:
            lines.append("No linked region. Available views are shown for context.")
        self.details.setPlainText("\n".join(lines))
        self.edit.setEnabled(self.save.isEnabled())
        self._list_images(item.evidence)

    def _correct(self):
        index = self.table.currentRow()
        if index < 0:
            return
        item = self.result.observations[index]
        value, ok = QInputDialog.getMultiLineText(
            self, "Record correction", f"Operator value for {item.name}. The original is preserved.",
            self.result.corrections.get(index, _display(item.value) if item.value is not None else ""))
        if ok:
            try:
                self.result.correct(index, value)
            except (ValueError, RuntimeError) as exc:
                _message(self, "Correction unavailable", str(exc))
                return
            self.table.item(index, 2).setText("Corrected")
            self._select(index)


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tube capture • Adjustable guide")
        self.resize(1160, 770)
        self.setStyleSheet(_STYLE)
        self.job: CaptureJob | None = None
        self.writer: ExportJob | RetrySaveJob | None = None
        self.review: ReviewPane | None = None
        self.closing = False
        self.saved = False
        main = QWidget()
        main.setObjectName("shell")
        self.setCentralWidget(main)
        layout = QVBoxLayout(main)
        layout.setContentsMargins(22, 18, 22, 22)
        layout.setSpacing(14)
        header = QHBoxLayout()
        header.addWidget(_label("Tube capture", "title", False))
        header.addStretch(1)
        header.addWidget(_label("Local processing", "hint", False))
        self.state = _label("", "state", False)
        header.addWidget(self.state)
        layout.addLayout(header)
        self.pages = QStackedWidget()
        self.capture = CapturePane(self)
        self.pages.addWidget(self.capture)
        layout.addWidget(self.pages, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.capture.refresh)

    def start(self, camera: int | None, video: Path | None, photo: Path | None = None):
        if self.job is not None:
            return
        self.saved = False
        self.job = CaptureJob(camera, video, self.capture.marked.isChecked(),
                              self.capture.retain.isChecked(), self.capture.profile, photo,
                              self.capture.storage if camera is not None else None)
        self.capture.set_stage("opening", "Opening your selected source…")
        try:
            self.job.prepare()
        except Exception as exc:
            self.job.error = str(exc) or type(exc).__name__
            self._finished()
            return
        self.job.stage_changed.connect(self._stage_changed)
        self.job.frame_saved.connect(self._frame_saved)
        self.job.finished.connect(self._finished)
        self.timer.start(33)
        self.job.start()

    def _stage_changed(self, stage, cue):
        if self.job is not None and not self.job.discard_requested.is_set():
            self.capture.set_stage(stage, cue)

    def _frame_saved(self, count, total):
        self.state.setText(f"Saving frames   {count:,} / {total:,}")

    def _finished(self):
        self.timer.stop()
        self.capture.refresh()
        job = self.job
        if job.error:
            _message(self, "Capture ended", job.error)
        if job.result is None or job.discard_requested.is_set():
            if job.result is not None and job.session is not None and job.session.state != "cancelled":
                try:
                    job.session.cancel()
                except Exception as exc:
                    _message(self, "Could not clear the attempt", str(exc))
            job.deleteLater()
            self.job = None
            self.capture.reset()
            if self.closing:
                self.close()
            return
        self.review = ReviewPane(self, job.result)
        self.pages.addWidget(self.review)
        self.pages.setCurrentWidget(self.review)
        self.state.setText("Complete • review" if job.result.state == "complete" else "Incomplete")

    def export(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose the parent folder for a new export")
        if directory:
            self._write(ExportJob(self.job.result, Path(directory)))

    def save_video(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose a private folder for the MP4")
        if not directory:
            return
        self._write(ExportJob(self.job.result, Path(directory), video_only=True))

    def retry_save(self):
        directory = QFileDialog.getExistingDirectory(self, "Choose a folder for this capture only")
        if directory:
            self._write(RetrySaveJob(self.job, Path(directory)))

    def _write(self, writer: ExportJob | RetrySaveJob):
        self.review.setEnabled(False)
        self.writer = writer
        self._before_save = self.state.text()
        self.state.setText("Saving locally")
        self.writer.finished.connect(self._exported)
        self.writer.start()

    def _exported(self):
        self.review.setEnabled(True)
        if isinstance(self.writer, RetrySaveJob):
            self.state.setText(self._before_save)
            if self.writer.error:
                self.closing = False
                self.review.capture_failed(self.writer.error)
            else:
                self.review.capture_saved(self.job.receipt)
        elif self.writer.error:
            self.closing = False
            self.state.setText(self._before_save)
            title = "Could not save video" if self.writer.video_only else "Could not export scan"
            _message(self, title, self.writer.error)
        elif self.writer.video_only:
            self.state.setText(self._before_save)
            self.review.video_saved(self.writer.path)
        else:
            self.saved = True
            self.state.setText("Accepted" if self.job.result.state == "complete" else "Saved incomplete")
            self.review.save.setEnabled(False)
            self.review.edit.setEnabled(False)
            self.review.retain.setEnabled(False)
            destination = self.writer.path.absolute()
            if self.review.retain.isChecked() and self.review.video_path is None:
                self.review.video_saved(destination / "capture.mp4")
            message = f"Scan saved to {destination}"
            if self.job.result.has_recording and not self.review.retain.isChecked():
                message += "\nThis scan export excludes the video."
            self.review.location.setText(message)
            self.review.location.setToolTip(message)
            self.review.location.show()
        self.writer.deleteLater()
        self.writer = None
        if self.closing:
            self.close()

    def _clear_attempt(self) -> bool:
        review = self.review
        temporary = review and review.result.has_recording and review.video_path is None
        if review and (not self.saved or temporary or self.job.save_error):
            unsaved = []
            if not self.saved:
                unsaved.append("The scan readings have not been exported.")
            if self.job.save_error:
                unsaved.append("Automatic saving failed. Cancel to retry saving the video and images.")
            if temporary:
                unsaved.append("The temporary video will be lost. To keep it, choose Cancel, then Save video.")
            elif review.video_path is not None:
                unsaved.append(f"Your saved video will stay at {review.video_path}.")
            choice = QMessageBox.question(
                self, "Discard unsaved work?", "\n".join(unsaved),
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if choice != QMessageBox.StandardButton.Discard:
                return False
        if self.job is not None:
            if self.job.session is not None and not self.job.discard_requested.is_set():
                try:
                    self.job.session.cancel()
                except Exception as exc:
                    _message(self, "Could not clear the attempt", str(exc))
                    return False
            self.job.deleteLater()
            self.job = None
        if self.review:
            self.pages.removeWidget(self.review)
            self.review.deleteLater()
            self.review = None
        self.capture.reset()
        return True

    def discard(self):
        if self._clear_attempt():
            self.pages.setCurrentWidget(self.capture)

    def retake(self):
        # Return to source selection. Opening a camera still requires an explicit action.
        self.discard()

    def closeEvent(self, event):
        if (self.job is not None and self.review is None and self.job.record_requested.is_set()
                and not self.job.discard_requested.is_set()):
            # A window close during a recording is a request to stop, not a discard.
            self.job.stop_capture(False)
            if self.capture.stage in {"preview", "recording", "top"}:
                self.capture.set_stage("stopping", "Stopping the camera for review.")
            event.ignore()
            return
        if self.writer is not None or (self.job is not None and self.review is None):
            self.closing = True
            if self.writer is None:
                self.job.stop_capture(True)
                self.capture.set_stage("closing", "Closing source…")
            event.ignore()
            return
        if not self._clear_attempt():
            self.closing = False
            event.ignore()
            return
        event.accept()


def launch() -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = Window()
    window.show()
    if window.capture.storage is None:
        QTimer.singleShot(0, window.capture._configure)
    return app.exec()
