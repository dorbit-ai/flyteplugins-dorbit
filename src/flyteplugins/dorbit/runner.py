"""Run a bundled Flyte leaf function with per-object S3 capabilities."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import httpx
from flyteidl2.task import common_pb2

from .files import materialize_directory, publish_file, require_secure_transport

PATH_FLAGS = {
    "--inputs": "inputs.pb",
    "--outputs-path": "output",
    "--tgz": "task.tar.gz",
    "--dest": "code",
    "--run-base-dir": "base",
    "--raw-data-path": "raw",
    "--checkpoint-path": "checkpoints",
    "--prev-checkpoint": "previous",
}
TASK_ENV = {
    "OMP_NUM_THREADS",
    "PYTHONUNBUFFERED",
    "TOKENIZERS_PARALLELISM",
    "ACTION_NAME",
    "RUN_NAME",
    "_U_ORG_NAME",
    "FLYTE_INTERNAL_EXECUTION_PROJECT",
    "FLYTE_INTERNAL_EXECUTION_DOMAIN",
    "FLYTE_INTERNAL_EXECUTION_ID",
    "FLYTE_ATTEMPT_NUMBER",
}
RUNTIME_ENV = {
    "PATH",
    "LD_LIBRARY_PATH",
    "LANG",
    "LC_ALL",
    "CUDA_HOME",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _request(url, *, data=None, headers=None):
    require_secure_transport(url)
    headers = dict(headers or {})
    if data is not None:
        headers["Content-Type"] = "application/octet-stream"
    req = Request(
        url, data=data, method="GET" if data is None else "PUT", headers=headers
    )
    return build_opener(_NoRedirect).open(req, timeout=60)


def _validate_literal(literal):
    kind = literal.WhichOneof("value")
    if literal.HasField("artifact_id") or kind == "offloaded_metadata":
        raise ValueError("Only inline Flyte literals are supported")
    if kind == "map":
        for value in literal.map.literals.values():
            _validate_literal(value)
    elif kind == "collection":
        for value in literal.collection.literals:
            _validate_literal(value)
    elif kind == "scalar":
        subtype = literal.scalar.WhichOneof("value")
        if subtype == "union":
            _validate_literal(literal.scalar.union.value)
        elif subtype not in {"primitive", "none_type", "binary", "generic"}:
            raise ValueError(
                "The Flyte runner supports inline values, without external file references"
            )
    else:
        raise ValueError("Unsupported Flyte literal")


def _stage_values(path: Path, *, outputs: bool, grants: dict, scratch: Path):
    envelope = common_pb2.Outputs() if outputs else common_pb2.Inputs()
    envelope.ParseFromString(path.read_bytes())
    if outputs and envelope.produced_artifacts:
        raise ValueError("Publishing Flyte artifacts is unsupported")
    handled = set()
    with httpx.Client(timeout=60, trust_env=False) as client:
        for index, named in enumerate(envelope.literals):
            if named.name not in grants:
                _validate_literal(named.value)
                continue
            if (
                named.name in handled
                or not named.value.scalar.HasField("blob")
                or named.value.HasField("artifact_id")
            ):
                raise ValueError("Missing or duplicate Flyte file reference")
            blob = named.value.scalar.blob
            if outputs:
                publish_file(
                    client,
                    blob,
                    grants[named.name],
                    scratch / "raw",
                )
            else:
                materialize_directory(
                    client,
                    blob,
                    grants[named.name],
                    scratch / f"input-{index}",
                )
            handled.add(named.name)
    if handled != grants.keys():
        raise ValueError("Incomplete Flyte file interface")
    if grants:
        path.write_bytes(envelope.SerializeToString())


def _execute(manifest, scratch: Path):
    argv = list(manifest["argv"])
    if not argv or argv[0] != "a0":
        raise ValueError("Expected the installed Flyte a0 executable")
    for flag, relative in PATH_FLAGS.items():
        if flag in argv:
            argv[argv.index(flag) + 1] = str(scratch / relative)
    if "--run-base-dir" not in argv:
        argv[1:1] = ["--run-base-dir", str(scratch / "base")]

    for directory in ("code", "output", "raw", "checkpoints", "base"):
        (scratch / directory).mkdir()
    for obj, target in (("code", "task.tar.gz"), ("inputs", "inputs.pb")):
        with (
            _request(manifest[obj]) as response,
            (scratch / target).open("wb") as stream,
        ):
            shutil.copyfileobj(response, stream)

    _stage_values(
        scratch / "inputs.pb",
        outputs=False,
        grants=manifest.get("directories", {}),
        scratch=scratch,
    )
    env = {k: v for k, v in os.environ.items() if k in RUNTIME_ENV}
    env.update({k: v for k, v in manifest["env"].items() if k in TASK_ENV})
    env.update(
        HOME=str(scratch),
        PYTHONPATH=str(scratch / "code"),
        AWS_EC2_METADATA_DISABLED="true",
    )
    if manifest.get("files"):
        # File.from_local copies into this fsspec filesystem from inside the task.
        # A plain path makes Flyte keep the original filename without staging it.
        raw_uri = "local://" + str(scratch / "raw")
        if "--raw-data-path" in argv:
            argv[argv.index("--raw-data-path") + 1] = raw_uri
        else:
            argv[1:1] = ["--raw-data-path", raw_uri]
        env["FSSPEC_LOCAL"] = '{"auto_mkdir":true}'
    process = subprocess.run(argv, cwd=scratch / "code", env=env, check=False)
    # The Flyte runtime can exit zero on a user exception and emit error.pb.
    for name in ("error.pb", "outputs.pb"):
        path = scratch / "output" / name
        if (
            not path.is_symlink()
            and path.is_file()
            and (name == "error.pb" or process.returncode == 0)
        ):
            if name == "outputs.pb":
                _stage_values(
                    path,
                    outputs=True,
                    grants=manifest.get("files", {}),
                    scratch=scratch,
                )
            with _request(manifest[name], data=path.read_bytes()):
                pass
            return name
    return "worker_failure"


def _run():
    url = os.environ.pop("FLYTE_DORBIT_MANIFEST")
    with _request(url) as response:
        manifest = json.loads(response.read(1024 * 1024 + 1))
    try:
        with _request(
            manifest["claim"], data=b"started", headers={"If-None-Match": "*"}
        ):
            pass
    except HTTPError as exc:
        if exc.code == 412:
            return  # A restarted container must never repeat the user's task.
        raise

    try:
        with tempfile.TemporaryDirectory(prefix="flyte-dorbit-") as directory:
            outcome = _execute(manifest, Path(directory))
    except Exception as exc:  # noqa: BLE001 - redact exception details at the process boundary
        # Transport exceptions may contain signed query strings.
        print(
            f"Flyte task runner failed ({type(exc).__name__})",
            file=sys.stderr,
            flush=True,
        )
        outcome = "worker_failure"

    with _request(manifest["finished"], data=json.dumps(outcome).encode("utf-8")):
        pass
    if outcome == "worker_failure":
        raise RuntimeError("Flyte task did not produce an outcome")


def main():
    try:
        _run()
    except Exception as exc:  # noqa: BLE001 - redact exception details at the process boundary
        print(
            f"Flyte capability exchange failed ({type(exc).__name__})",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
