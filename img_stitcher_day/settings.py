"""Explicit local viewer configuration. Saving settings never creates a capture folder."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal


CONFIG_PATH = Path.home() / ".config" / "img_stitcher_day" / "viewer.json"


@dataclass(frozen=True, slots=True)
class CaptureSettings:
    output: Path | None
    images: Literal["frames", "evidence"]


def _settings(output: Path | None, images: str) -> CaptureSettings:
    if output is not None:
        if not isinstance(output, Path) or not output.is_absolute():
            raise ValueError(f"Specify an absolute capture folder path. Received {output!s}.")
        if not output.is_dir():
            raise ValueError(f"Capture folder does not exist or is not a directory: {output}")
    if images not in ("frames", "evidence"):
        raise ValueError("Image mode must be 'frames' or 'evidence'.")
    return CaptureSettings(output=output, images=images)


def _unique_keys(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate field {key!r}.")
        fields[key] = value
    return fields


def load_settings() -> CaptureSettings | None:
    """Return None only for first-run setup. Explicit temporary mode has output=None."""
    try:
        raw = CONFIG_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"Cannot read {CONFIG_PATH}: {exc}") from exc
    try:
        data = json.loads(raw, object_pairs_hook=_unique_keys)
        if not isinstance(data, dict) or set(data) != {"output", "images"}:
            raise ValueError("Expected exactly the fields 'output' and 'images'.")
        output = data["output"]
        if output is not None and not isinstance(output, str):
            raise ValueError("Output must be an absolute folder path or null for temporary capture.")
        return _settings(None if output is None else Path(output), data["images"])
    except (ValueError, OSError) as exc:
        raise ValueError(f"Invalid viewer settings in {CONFIG_PATH}: {exc}") from exc


def save_settings(output: Path | None, images: str) -> CaptureSettings:
    """Atomically replace the private settings file after an explicit operator choice."""
    settings = _settings(output, images)
    data = {"output": None if output is None else str(output), "images": images}
    folder = CONFIG_PATH.parent
    temporary = None
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        # NamedTemporaryFile creates a private file in the same filesystem as its target.
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder,
                                prefix=".viewer-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2)
            stream.write("\n")
        temporary.replace(CONFIG_PATH)
        temporary = None
    except OSError as exc:
        raise RuntimeError(f"Cannot save viewer settings to {CONFIG_PATH}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return settings
