"""Local command line. Scans produce unreviewed drafts, never accession decisions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2

from .aws import register_commands
from .session import Session, inspect_photo
from .settings import CONFIG_PATH, save_settings
from .sources import Source, load_photo


def _view(_args) -> int:
    try:
        from .viewer import launch
    except ImportError as exc:
        raise RuntimeError("The desktop viewer requires the viewer dependencies.") from exc
    return launch()


def _configure(args) -> int:
    if args.temporary:
        if args.images is not None:
            raise ValueError("--temporary cannot be combined with --images.")
        # Temporary mode saves neither frames nor evidence automatically.
        settings = save_settings(None, "evidence")
    else:
        if args.images is None:
            raise ValueError("--output requires --images frames or --images evidence.")
        settings = save_settings(args.output, args.images)
    print(json.dumps({"config": str(CONFIG_PATH), "temporary": settings.output is None,
                      "output": str(settings.output) if settings.output is not None else None,
                      "images": settings.images if settings.output is not None else None}))
    return 0


def _profile(args):
    if not args.output.is_dir():
        raise ValueError("--output must name an existing private directory.")
    profile = None
    if args.profile_json:
        profile = json.loads(args.profile_json.read_text(encoding="utf-8"))
        if not isinstance(profile, dict):
            raise ValueError("Expected a JSON profile object.")
    return profile


def _photo(args) -> int:
    profile = _profile(args)
    result = inspect_photo(load_photo(args.image), profile=profile)
    directory = result.export(args.output)
    print(json.dumps({"attempt": result.attempt, "capture": result.state,
                      "manifest": str((directory / "result.json").resolve()),
                      "failed_channels": sorted(result.errors)}))
    return 5 if result.errors else 0


def _scan(args) -> int:
    if args.cap_image and not args.marked_cap:
        raise ValueError("Declare --marked-cap when supplying --cap-image.")
    with Session(profile=_profile(args), marked_cap=args.marked_cap,
                 retain_video=args.retain_video, mode=args.mode, auto_start=args.auto_start,
                 absence_seconds=args.absence_seconds) as session:
        cue = None
        with Source(camera=args.camera, video=args.video) as source:
            session.start(source="camera" if args.camera is not None else "file", fps=source.fps)
            while session.state in {"armed", "recording"}:
                try:
                    pair = source.read()
                except (OSError, ValueError, cv2.error) as exc:
                    if session.state == "armed":
                        raise
                    session.stop(f"Source read failed ({type(exc).__name__})")
                    break
                if pair is None:
                    session.stop("End of recording")
                    break
                progress = session.submit(*pair, guide=tuple(args.guide) if args.guide else None)
                message = f"{progress.coverage:.0%} sidewall. {progress.cue}"
                if message != cue:
                    print(message, file=sys.stderr)
                    cue = message

        if session.state == "cancelled":
            print(json.dumps({"capture": "not_started", "reason": "No tube detected."}))
            return 4
        if session.state == "awaiting_cap":
            if args.cap_image:
                progress = session.capture_cap(load_photo(args.cap_image), None)
                if not progress.complete:
                    session.stop(progress.cue)
            else:
                session.stop("No same-tube cap image provided")
        result = session.result()
        directory = result.export(args.output)
        print(json.dumps({"attempt": result.attempt, "capture": result.state,
                          "manifest": str((directory / "result.json").resolve()),
                          "failed_channels": sorted(result.errors)}))
        if result.state != "complete":
            return 4
        return 5 if result.errors else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tube-scan", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("view", help="Open the local capture and review window").set_defaults(handler=_view)
    configure = sub.add_parser("configure", allow_abbrev=False,
                               help="Set viewer autosave options or choose temporary capture")
    configure.set_defaults(handler=_configure)
    destination = configure.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output", type=Path, help="Existing absolute folder for video and images")
    destination.add_argument("--temporary", action="store_true", help="Disable automatic saving")
    configure.add_argument("--images", choices=("frames", "evidence"),
                           help="Save every frame or selected evidence images with the video")
    scan = sub.add_parser("scan", help="Record one guided turn or analyze one local clip")
    scan.set_defaults(handler=_scan)
    source = scan.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int, help="Explicit local camera index")
    source.add_argument("--video", type=Path, help="Path to one local clip")
    scan.add_argument("--output", required=True, type=Path, help="Existing private output directory")
    scan.add_argument("--profile-json", type=Path, help="Tube calibration profile")
    scan.add_argument("--marked-cap", action="store_true", help="Require a separate cap-top image")
    scan.add_argument("--cap-image", type=Path, help="Operator-confirmed photo of this tube's top")
    scan.add_argument("--retain-video", action="store_true", help="Include the silent recording")
    scan.add_argument("--mode", choices=("video", "stills"), default="video",
                      help="Record a video or sample overlapping tube stills without an MP4")
    scan.add_argument("--auto-start", action="store_true", help="Arm stills until a tube appears")
    scan.add_argument("--absence-seconds", type=float, default=4.0,
                      help="End still capture after continuous absence (default 4 seconds)")
    scan.add_argument("--guide", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                      help="Search region in original image pixels")
    photo = sub.add_parser("photo", help="Inspect one view without claiming a full turn")
    photo.set_defaults(handler=_photo)
    photo.add_argument("--image", required=True, type=Path)
    photo.add_argument("--output", required=True, type=Path, help="Existing private output directory")
    photo.add_argument("--profile-json", type=Path, help="Tube calibration profile")
    register_commands(sub)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
    except Exception as exc:
        print(f"Capture or export failed ({type(exc).__name__}).", file=sys.stderr)
    return 1

