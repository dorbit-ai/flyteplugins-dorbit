"""Connector-side S3 capabilities for one Flyte task attempt."""

import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from flyteidl2.core.execution_pb2 import ErrorDocument
from flyteidl2.core.types_pb2 import BlobType
from flyteidl2.task import common_pb2
from google.protobuf.message import DecodeError

from .backend import TaskSpec
from .files import MAX_FILE_SIZE, require_secure_transport, safe_relative_name
from .runner import PATH_FLAGS, TASK_ENV


@dataclass(frozen=True)
class S3Path:
    bucket: str
    key: str

    @classmethod
    def parse(cls, uri: str):
        parts = urlsplit(uri)
        segments = parts.path.removeprefix("/").rstrip("/").split("/")
        if (
            parts.scheme != "s3"
            or not re.fullmatch(r"[a-z0-9][a-z0-9.-]+", parts.netloc)
            or not all(
                re.fullmatch(r"[\w.+=@,-]+", seg) and seg not in {".", ".."}
                for seg in segments
            )
            or parts.query
            or parts.fragment
            or uri != uri.strip()
        ):
            raise ValueError(
                "Expected a canonical S3 bucket URI with a nonempty object prefix"
            )
        return cls(parts.netloc, "/".join(segments))

    def under(self, root: "S3Path") -> bool:
        return self.bucket == root.bucket and self.key.startswith(root.key + "/")

    def child(self, name: str):
        return S3Path(self.bucket, self.key + "/" + name)

    def params(self):
        return {"Bucket": self.bucket, "Key": self.key}


# These are the flags of Flyte 2.13.2's standard single-process function launcher.
# All storage locations are replaced by local paths before a0 starts.
_ID_FLAGS = {
    "--version",
    "--name",
    "--run-name",
    "--run-start-time",
    "--project",
    "--domain",
    "--org",
    "--image-cache",
}
_RESOLVER = "flyte._internal.resolvers.default.DefaultTaskResolver"
_ERROR_LIMIT = 64 * 1024
_FALLBACK_ERROR = "Flyte task failed; see its error.pb for details."
# User exception strings can contain entire HTTP requests, headers, or credentials.
_SENSITIVE = re.compile(
    r"(?i)\b(?:[a-z][a-z0-9+.-]*://|bearer\s|basic\s|X-Amz-|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16})"
    r"|(?:secret|token|password|passwd|authorization|credential|api[ _-]?key|signature)"
    r"|-----BEGIN |[A-Za-z0-9_+/=-]{36,}"
)


def _function_options(argv: tuple[str, ...]):
    if argv[:1] != ("a0",) or "--resolver" not in argv:
        raise ValueError(
            "Expected a bundled native Flyte a0 function with the default resolver"
        )
    split = argv.index("--resolver")
    options = {}
    if split % 2 != 1:
        raise ValueError("Expected a0 option/value pairs")
    for flag, value in zip(argv[1:split:2], argv[2:split:2], strict=True):
        if flag in options or flag not in PATH_FLAGS.keys() | _ID_FLAGS:
            raise ValueError("Unsupported or duplicate Flyte a0 option")
        if value.startswith("-") or "\x00" in value:
            raise ValueError("Invalid Flyte a0 option value")
        options[flag] = value
    tail = argv[split + 1 :]
    if (
        len(tail) != 5
        or tail[0] != _RESOLVER
        or tail[1] != "mod"
        or tail[3] != "instance"
    ):
        raise ValueError("Only the native Flyte Python function resolver is supported")
    if (
        not all(part.isidentifier() for part in tail[2].split("."))
        or not tail[4].isidentifier()
    ):
        raise ValueError("Invalid Flyte resolver module or task name")
    if (
        not {"--inputs", "--outputs-path", "--tgz", "--dest", "--version"}
        <= options.keys()
    ):
        raise ValueError("Expected a Flyte task bundle, inputs, outputs and version")
    return options


class ArtifactStore:
    def __init__(
        self, s3, data_root: str, control_root: str, code_root: str | None = None
    ):
        self.s3 = s3
        self.data = S3Path.parse(data_root)
        self.control = S3Path.parse(control_root)
        if (
            self.data == self.control
            or self.data.under(self.control)
            or self.control.under(self.data)
        ):
            raise ValueError(
                "Flyte data and connector control prefixes must not overlap"
            )
        self.code = S3Path.parse(code_root) if code_root else None
        if self.code:
            for root in (self.data, self.control):
                if self.code == root or self.code.under(root) or root.under(self.code):
                    raise ValueError(
                        "An operator-managed code bundle directory must be separate from data and controls"
                    )

    @classmethod
    def from_env(cls):
        s3 = boto3.client("s3", config=Config(signature_version="s3v4"))
        require_secure_transport(s3.meta.endpoint_url)
        return cls(
            s3,
            os.environ["DORBIT_FLYTE_S3_ROOT"],
            os.environ["DORBIT_FLYTE_CONTROL_S3_ROOT"],
            os.getenv("DORBIT_FLYTE_CODE_S3_ROOT"),
        )

    def _control_dir(self, spec: TaskSpec) -> S3Path:
        return self.control.child(str(UUID(spec.lease_id)))

    def task_paths(self, spec: TaskSpec):
        options = _function_options(spec.argv)
        output = S3Path.parse(options["--outputs-path"])
        inputs = S3Path.parse(options["--inputs"])
        bundle = S3Path.parse(options["--tgz"])
        if not output.under(self.data) or output != S3Path.parse(spec.output_prefix):
            raise ValueError(
                "Flyte result location outside its configured data directory or attempt"
            )
        if inputs != output.child("inputs.pb"):
            raise ValueError("Expected inputs.pb in the Flyte attempt directory")
        attempt_bundle = bundle.under(output.child("code_bundle"))
        shared_bundle = self.code is not None and bundle.under(self.code)
        if not (attempt_bundle or shared_bundle) or not bundle.key.endswith(
            (".tar.gz", ".tgz")
        ):
            raise ValueError(
                "Expected a Flyte code archive in the attempt or the approved code bundle directory"
            )

        return output, inputs, bundle

    def directory_sources(self, spec, inputs):
        with self.s3.get_object(**inputs.params())["Body"] as stream:
            values = common_pb2.Inputs.FromString(stream.read())
        named = {entry.name: entry.value for entry in values.literals}
        sources = {}
        for name in spec.directory_inputs:
            literal = named.get(name)
            if (
                literal is None
                or not literal.scalar.HasField("blob")
                or literal.scalar.blob.metadata.type.dimensionality
                != BlobType.MULTIPART
            ):
                raise ValueError("Expected a Flyte Dir input")
            uri = literal.scalar.blob.uri
            data_prefix = f"s3://{self.data.bucket}/{self.data.key}/"
            if not uri.startswith(data_prefix):
                raise ValueError(
                    "Directory input outside the trusted Flyte data prefix"
                )
            directory = uri[len(data_prefix) :].removesuffix("/")
            safe_relative_name(directory)
            if any(char in directory for char in "?#%"):
                raise ValueError("Expected a canonical S3 directory URI")
            sources[name] = (uri, self.data.child(directory))
        return sources

    def _directory_indexes(self, spec, inputs, control, sign):
        indexes = {}
        for slot, (name, (uri, source)) in enumerate(
            self.directory_sources(spec, inputs).items()
        ):
            index = control.child(f"directory-{slot}.jsonl")
            prefix = source.key + "/"
            pages = self.s3.get_paginator("list_objects_v2").paginate(
                Bucket=source.bucket, Prefix=prefix
            )
            # Keep per-object read capabilities out of the launch manifest, even for large datasets.
            with tempfile.TemporaryFile() as listing:
                for page in pages:
                    for item in page.get("Contents", ()):
                        relative = item["Key"][len(prefix) :]
                        if not relative:
                            continue
                        safe_relative_name(relative.removesuffix("/"))
                        if relative.endswith("/"):
                            record = [relative, None, None]
                        else:
                            etag = item["ETag"]
                            record = [
                                relative,
                                sign(
                                    "get_object", source.child(relative), IfMatch=etag
                                ),
                                etag,
                            ]
                        listing.write(json.dumps(record).encode() + b"\n")
                listing.seek(0)
                self.s3.put_object(**index.params(), Body=listing)
            indexes[name] = {"source": uri, "index": sign("get_object", index)}
        return indexes

    def _file_root(self, spec):
        output = S3Path.parse(spec.output_prefix)
        if not output.under(self.data):
            raise ValueError("File outputs outside the configured Flyte data prefix")
        return output.child(f"dorbit-files/{UUID(spec.lease_id)}")

    def stage(self, spec: TaskSpec, expires_at: float) -> str:
        def remaining_seconds():
            ttl = math.floor(expires_at - time.time())
            if not 1 <= ttl <= 604800:
                raise ValueError(
                    "S3 capability expiry must be within the next seven days"
                )
            return ttl

        output, inputs, bundle = self.task_paths(spec)
        control = self._control_dir(spec)

        def sign(action, obj, **headers):
            return self.s3.generate_presigned_url(
                action,
                Params={**obj.params(), **headers},
                ExpiresIn=remaining_seconds(),
            )

        manifest = {
            "argv": spec.argv,
            "env": {k: v for k, v in spec.env.items() if k in TASK_ENV},
            "code": sign("get_object", bundle),
            "inputs": sign("get_object", inputs),
            "outputs.pb": sign("put_object", output.child("outputs.pb")),
            "error.pb": sign("put_object", output.child("error.pb")),
            "claim": sign("put_object", control.child("started"), IfNoneMatch="*"),
            "finished": sign("put_object", control.child("finished.json")),
        }
        if spec.directory_inputs:
            manifest["directories"] = self._directory_indexes(
                spec, inputs, control, sign
            )
        if spec.file_outputs:
            root = self._file_root(spec)
            uploads = {}
            for slot, name in enumerate(spec.file_outputs):
                folder = root.child(str(slot))
                # S3 constrains the form to this output slot; Flyte preserves the original basename.
                form = self.s3.generate_presigned_post(
                    Bucket=folder.bucket,
                    Key=folder.key + "/${filename}",
                    Conditions=[["content-length-range", 0, MAX_FILE_SIZE]],
                    ExpiresIn=remaining_seconds(),
                )
                uploads[name] = {
                    "prefix": f"s3://{folder.bucket}/{folder.key}/",
                    **form,
                }
            manifest["files"] = uploads
        manifest_key = control.child("manifest.json")
        self.s3.put_object(
            **manifest_key.params(), Body=json.dumps(manifest).encode("utf-8")
        )
        return sign("get_object", manifest_key)

    def started(self, spec: TaskSpec) -> bool:
        try:
            self.s3.head_object(**self._control_dir(spec).child("started").params())
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
                return False
            raise
        return True

    def outcome(self, spec: TaskSpec) -> str | None:
        try:
            response = self.s3.get_object(
                **self._control_dir(spec).child("finished.json").params()
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise
        with response["Body"] as stream:
            outcome = json.loads(stream.read(128))
        if outcome == "worker_failure":
            return outcome
        if outcome not in ("outputs.pb", "error.pb"):
            raise ValueError("Invalid Flyte runner result")
        output = S3Path.parse(spec.output_prefix)
        if not output.under(self.data):
            raise ValueError(
                "Flyte result location outside the configured data directory"
            )
        try:
            if outcome == "outputs.pb" and spec.file_outputs:
                with self.s3.get_object(**output.child(outcome).params())[
                    "Body"
                ] as stream:
                    values = common_pb2.Outputs.FromString(stream.read())
                files = {
                    entry.name: entry.value.scalar.blob for entry in values.literals
                }
                for slot, name in enumerate(spec.file_outputs):
                    folder = self._file_root(spec).child(str(slot))
                    prefix = f"s3://{folder.bucket}/{folder.key}/"
                    blob = files[name]
                    if (
                        blob.metadata.type.dimensionality != BlobType.SINGLE
                        or not blob.uri.startswith(prefix)
                    ):
                        return "worker_failure"
                    filename = blob.uri[len(prefix) :]
                    safe_relative_name(filename, basename=True)
                    self.s3.head_object(**folder.child(filename).params())
            else:
                self.s3.head_object(**output.child(outcome).params())
        except (DecodeError, KeyError, ValueError):
            return "worker_failure"
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
                return "worker_failure"
            raise
        return outcome

    def error_message(self, spec: TaskSpec) -> str:
        """Read the typed user exception, keeping capabilities and tracing detail out of status."""
        directory = S3Path.parse(spec.output_prefix)
        if not directory.under(self.data):
            return _FALLBACK_ERROR
        try:
            response = self.s3.get_object(**directory.child("error.pb").params())
            with response["Body"] as stream:
                data = stream.read(_ERROR_LIMIT + 1)
            if len(data) > _ERROR_LIMIT:
                return _FALLBACK_ERROR
            document = ErrorDocument.FromString(data)
        except (ClientError, BotoCoreError, OSError, DecodeError):
            return _FALLBACK_ERROR
        if not document.HasField("error"):
            return _FALLBACK_ERROR
        error = document.error
        code = error.code
        if not re.fullmatch(
            r"[A-Za-z][A-Za-z0-9_.|-]{0,79}", code
        ) or _SENSITIVE.search(code):
            code = "TaskError"
        if not error.message or _SENSITIVE.search(error.message):
            return f"{code} (details in Flyte error.pb)"
        # Keep a single display line; the original payload remains in Flyte storage.
        message = " ".join(
            "".join(ch if ch.isprintable() else " " for ch in error.message).split()
        )
        message = message.removeprefix(code + ":").lstrip()
        return f"{code}: {message[:400]}" if message else code

    def cleanup(self, spec: TaskSpec, *, discard_files: bool = False) -> None:
        directory = self._control_dir(spec)
        names = {
            directory.child(name).key
            for name in ("manifest.json", "started", "finished.json")
        }
        names.update(
            directory.child(f"directory-{i}.jsonl").key
            for i in range(len(spec.directory_inputs))
        )
        if discard_files and spec.file_outputs:
            self._delete_versions(self._file_root(spec), None)
        self._delete_versions(directory, names)

    def _delete_versions(self, directory, names):
        paginator = self.s3.get_paginator("list_object_versions")
        objects = [
            {"Key": obj["Key"], "VersionId": obj["VersionId"]}
            for page in paginator.paginate(
                Bucket=directory.bucket, Prefix=directory.key + "/"
            )
            for kind in ("Versions", "DeleteMarkers")
            for obj in page.get(kind, ())
            if names is None or obj["Key"] in names
        ]
        # Finish pagination before deleting keys that a continuation marker may reference.
        for start in range(0, len(objects), 1000):
            result = self.s3.delete_objects(
                Bucket=directory.bucket,
                Delete={"Objects": objects[start : start + 1000]},
            )
            if result.get("Errors"):
                raise RuntimeError(
                    "S3 did not confirm cleanup of Flyte connector controls"
                )
