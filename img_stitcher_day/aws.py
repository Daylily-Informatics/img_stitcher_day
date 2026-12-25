"""Explicit AWS OCR sidecars. Importing this module never creates an AWS session.

The caller authorizes each operation. Image pixels are submitted directly to
Textract. Rekognition reads a specific existing video version in S3. Neither
provider drives the capture state machine or changes local results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import Image, Observation, Region


class AwsError(RuntimeError):
    """A provider or input error safe for display without the raw payload."""


def _require_text(*values: str) -> None:
    if not all(isinstance(v, str) and v.strip() for v in values):
        raise AwsError("Supply nonempty input identifiers and explicit AWS settings.")


def _require_permission(granted: bool, scope: str) -> None:
    if granted is not True:
        raise AwsError(f"Explicit permission for {scope} is required.")


@dataclass(frozen=True)
class VideoJob:
    """Local resume receipt. Its bucket and key may be sensitive."""

    attempt: str
    region: str
    bucket: str
    key: str
    version: str
    job_id: str
    request_id: str
    token: str

    def __post_init__(self) -> None:
        _require_text(*asdict(self).values())
        if self.version == "null":
            raise AwsError("Rekognition requires a specific, immutable S3 version here.")


@dataclass(frozen=True)
class AwsResult:
    """Provider evidence for the given attempt. Keep it separate from corrections."""

    attempt: str
    region: str
    method: str
    status: str
    source: dict[str, Any]
    request_ids: list[str]
    observations: list[Observation] = field(default_factory=list)
    model_version: str | None = None
    job_id: str | None = None
    schema: str = "img_stitcher_day.aws/1"


def _reading(
    kind: str, text: str, item: dict, *, method: str, image: str,
    width: int, height: int, time_ms: int | None = None,
) -> Observation:
    geometry = item["Geometry"]
    box = geometry["BoundingBox"]
    left = max(0, math.floor(box["Left"] * width))
    top = max(0, math.floor(box["Top"] * height))
    right = min(width, math.ceil((box["Left"] + box["Width"]) * width))
    bottom = min(height, math.ceil((box["Top"] + box["Height"]) * height))
    region = Region(image, (left, top, right - left, bottom - top), time_ms=time_ms)
    details = {"geometry_normalized": geometry, "provider_id": item.get("Id")}
    if time_ms is not None:
        # Rekognition timestamps cannot establish a particular source frame.
        details["timestamp_approximate"] = True
        details["parent_id"] = item.get("ParentId")
    elif "Relationships" in item:
        details["relationships"] = item["Relationships"]
    confidence = item.get("Confidence")
    return Observation(
        name=f"ocr_{kind.lower()}", value=text, status="observed", method=method,
        evidence=[region], confidence=None if confidence is None else confidence / 100,
        details=details,
    )


def _unreadable(method: str) -> Observation:
    return Observation("ocr_text", None, "unknown", method, reason="No text detected.")


@dataclass(frozen=True)
class AwsAnalysis:
    """Use only a named, directly configured profile in an explicit region."""

    profile: str
    region: str

    def __post_init__(self) -> None:
        _require_text(self.profile, self.region)
        if self.profile.strip().casefold() == "lsmc":
            raise AwsError("The protected root profile is not allowed.")

    def _client(self, service: str):
        try:
            import boto3
            from botocore.config import Config
            from botocore.session import Session
        except ImportError:
            raise AwsError("Install the optional 'aws' dependency group first.") from None

        try:
            # Inspect the named profile before asking the SDK to resolve credentials.
            # Disallow chains (including indirect use of protected credentials),
            # external commands, ambient roles and custom endpoints for label data.
            session = Session(profile=self.profile)
            config = session.get_scoped_config()
            if any(k in config for k in (
                "source_profile", "credential_source", "credential_process",
                "web_identity_token_file", "role_arn",
            )):
                raise AwsError("Select a direct named profile without a credential chain.")
            if not (config.get("sso_session") or config.get("sso_start_url") or
                    (config.get("aws_access_key_id") and config.get("aws_secret_access_key"))):
                raise AwsError("Configure SSO or credentials directly in the selected profile.")
            sdk = boto3.Session(botocore_session=session, region_name=self.region)
            return sdk.client(service, config=Config(ignore_configured_endpoint_urls=True))
        except AwsError:
            raise
        except Exception as exc:
            raise AwsError(f"AWS profile or region error ({type(exc).__name__}).") from None

    @staticmethod
    def _call(operation, **kwargs) -> dict:
        try:
            return operation(**kwargs)
        except Exception as exc:
            # Provider messages can include object names. Expose the code only.
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            message = f"AWS request failed ({code or type(exc).__name__})."
            if "ClientRequestToken" in kwargs and not code:
                message += " Submission may be uncertain. Preserve the attempt and input version."
            raise AwsError(message) from None

    def read_image(
        self, image: Image, *, attempt: str, evidence_key: str, allow_image: bool,
    ) -> AwsResult:
        """Send only the explicitly selected BGR pixels, without file metadata."""
        _require_permission(allow_image, "image OCR")
        _require_text(attempt, evidence_key)
        if "/" in evidence_key or "\\" in evidence_key:
            raise AwsError("Use a local evidence key, not a file path.")
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise AwsError("Expected a nonempty BGR uint8 image.")
        height, width = image.shape[:2]
        ok, data = cv2.imencode(".png", image)
        if not ok:
            raise AwsError("Unable to encode the selected image.")
        client = self._client("textract")
        response = self._call(client.detect_document_text, Document={"Bytes": data.tobytes()})
        method = "textract.detect_document_text"
        readings = [
            _reading(block["BlockType"], block["Text"], block, method=method,
                     image=evidence_key, width=width, height=height)
            for block in response["Blocks"] if block["BlockType"] in {"LINE", "WORD"}
        ]
        return AwsResult(
            attempt, self.region, method, "SUCCEEDED",
            {"image": evidence_key, "width_px": width, "height_px": height},
            [response["ResponseMetadata"]["RequestId"]],
            readings or [_unreadable(method)],
            model_version=response.get("DetectDocumentTextModelVersion"),
        )

    def start_video(
        self, *, attempt: str, bucket: str, key: str, version: str, allow_video: bool,
    ) -> VideoJob:
        """Start a job for a pre-authorized stored clip. Never upload local media."""
        _require_permission(allow_video, "stored video")
        _require_text(attempt, bucket, key, version)
        if version == "null":
            raise AwsError("Supply a versioned S3 object, not a null version.")
        # Identity of a request, not a digest of the video. No attempt name is sent.
        identity = json.dumps([attempt, self.region, bucket, key, version], separators=(",", ":"))
        token = hashlib.sha256(identity.encode()).hexdigest()
        client = self._client("rekognition")
        response = self._call(
            client.start_text_detection,
            Video={"S3Object": {"Bucket": bucket, "Name": key, "Version": version}},
            ClientRequestToken=token,
        )
        return VideoJob(
            attempt, self.region, bucket, key, version, response["JobId"],
            response["ResponseMetadata"]["RequestId"], token,
        )

    def get_video(self, job: VideoJob, *, allow_video: bool) -> AwsResult:
        """Get current state once. For success, consume all result pages."""
        _require_permission(allow_video, "stored video")
        if job.region != self.region:
            raise AwsError("Select the job's original AWS region.")
        client = self._client("rekognition")
        method = "rekognition.get_text_detection"
        source = {"bucket": job.bucket, "key": job.key, "version": job.version}
        pages = [job.request_id]
        readings = []
        params = {"JobId": job.job_id}
        model_version = None
        while True:
            page = self._call(client.get_text_detection, **params)
            pages.append(page["ResponseMetadata"]["RequestId"])
            status = page["JobStatus"]
            if status != "SUCCEEDED":
                return AwsResult(job.attempt, self.region, method, status, source,
                                 pages, job_id=job.job_id)
            if "NextToken" not in params:
                metadata = page["VideoMetadata"]
                width, height = metadata["FrameWidth"], metadata["FrameHeight"]
                source.update(width_px=width, height_px=height)
                model_version = page.get("TextModelVersion")
            for detection in page.get("TextDetections", []):
                item = detection["TextDetection"]
                readings.append(_reading(
                    item["Type"], item["DetectedText"], item, method=method,
                    image="video", width=width, height=height, time_ms=detection["Timestamp"],
                ))
            if not page.get("NextToken"):
                break
            params["NextToken"] = page["NextToken"]
        return AwsResult(job.attempt, self.region, method, status, source, pages,
                         readings or [_unreadable(method)], model_version, job.job_id)


def _image(api: AwsAnalysis, args: argparse.Namespace) -> AwsResult:
    data = np.frombuffer(args.image.read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise AwsError("The selected file cannot be decoded as an image.")
    return api.read_image(image, attempt=args.attempt, evidence_key=args.evidence_key,
                          allow_image=args.allow_image)


def _start(api: AwsAnalysis, args: argparse.Namespace) -> VideoJob:
    return api.start_video(attempt=args.attempt, bucket=args.bucket, key=args.key,
                           version=args.version, allow_video=args.allow_video)


def _get(api: AwsAnalysis, args: argparse.Namespace) -> AwsResult:
    try:
        job = VideoJob(**json.loads(args.job_file.read_text(encoding="utf-8")))
    except (ValueError, TypeError):
        raise AwsError("Supply the original aws-video-start job JSON.") from None
    return api.get_video(job, allow_video=args.allow_video)


def _run(args: argparse.Namespace) -> int:
    try:
        api = AwsAnalysis(profile=args.profile, region=args.region)
        # Reserve a private output before asking the provider to do billable work.
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        keep = False
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                result = args.aws_action(api, args)
                if isinstance(result, AwsResult) and result.status == "IN_PROGRESS":
                    print("IN_PROGRESS. Keep the job JSON and retrieve later.", file=sys.stderr)
                    return 3
                json.dump(asdict(result), stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            keep = True
        finally:
            if not keep:
                # Only this invocation's exclusive output, after closing the handle.
                args.output.unlink()
        if isinstance(result, VideoJob):
            print("Job receipt saved. Use aws-video-get with this receipt.")
            return 0
        print(result.status)
        return 0 if result.status == "SUCCEEDED" else 1
    except AwsError as exc:
        print(str(exc), file=sys.stderr)
    except FileExistsError:
        print("Output already exists. Choose a new destination.", file=sys.stderr)
    except (OSError, cv2.error) as exc:
        print(f"Local input or output error ({type(exc).__name__}).", file=sys.stderr)
    return 1


def register_commands(subparsers) -> None:
    """Add optional AWS commands without importing the SDK or using credentials."""
    def command(name, action, description):
        parser = subparsers.add_parser(name, help=description, description=description)
        parser.set_defaults(handler=_run, aws_action=action)
        parser.add_argument("--profile", required=True, help="Direct named AWS profile")
        parser.add_argument("--region", required=True)
        parser.add_argument("--output", type=Path, required=True, help="New private JSON file")
        if action is not _get:
            parser.add_argument("--attempt", required=True, help="Stable local capture ID")
        if action is not _image:
            parser.add_argument("--allow-video", required=True, action="store_true",
                                help="Confirm authority to process this stored clip")
        return parser

    image = command("aws-image", _image, "Send one authorized image to Amazon Textract")
    image.add_argument("--image", type=Path, required=True)
    image.add_argument("--evidence-key", required=True, help="Source image ID in the capture")
    image.add_argument("--allow-image", required=True, action="store_true",
                       help="Confirm authority to send this image for OCR")
    start = command("aws-video-start", _start, "Start text detection on a versioned S3 clip")
    start.add_argument("--bucket", required=True)
    start.add_argument("--key", required=True)
    start.add_argument("--version", required=True, help="S3 object version ID")
    get = command("aws-video-get", _get, "Read a Rekognition job without submitting again")
    get.add_argument("--job-file", type=Path, required=True, help="Saved job receipt")
