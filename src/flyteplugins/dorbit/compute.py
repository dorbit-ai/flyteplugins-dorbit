"""Reconcile Flyte attempts through the public Dorbit Compute API."""

import argparse
import fcntl
import json
import os
import re
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from subprocess import TimeoutExpired
from uuid import UUID

import httpx
from botocore.exceptions import ClientError
from google.protobuf.message import DecodeError
from paramiko import SSHException

from dorbit import Client, DorbitError, RegistryAuth

from .artifacts import ArtifactStore
from .backend import Status, TaskSpec

# The manifest URL travels on SSH stdin. Neither process argv nor Flyte metadata
# contains the signed capability. The existing runner makes the atomic S3 claim.
_LAUNCH = """import os, subprocess, sys
url = sys.stdin.buffer.read().decode("utf-8")
try:
    subprocess.Popen(["flyteplugins-dorbit-runner"],
        env=dict(os.environ, FLYTE_DORBIT_MANIFEST=url),
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
except OSError:
    print("worker_launch_failed")
    sys.exit(1)
"""


def _requirements(spec):
    if not re.fullmatch(r"[^\s@]+@sha256:[a-f0-9]{64}", spec.image):
        raise ValueError("Pin the worker image by its sha256 digest")
    allowed_images = os.environ.get("DORBIT_FLYTE_ALLOWED_IMAGES")
    if allowed_images is not None and spec.image not in {
        item.strip() for item in allowed_images.split(",")
    }:
        raise ValueError("The Flyte cluster restricts this worker image")
    rate = os.environ.get("DORBIT_FLYTE_MAX_HOURLY_USD", "0.50")
    seconds = int(os.environ.get("DORBIT_FLYTE_TTL_SECONDS", "900"))
    if (
        not re.fullmatch(r"(0|[1-9][0-9]*)(\.[0-9]+)?", rate)
        or Decimal(rate) <= 0
        or not 1 <= seconds <= 604800
    ):
        raise ValueError(
            "Set a positive hourly USD limit and a 1–604800 second deadline"
        )
    disk_gib = int(os.environ.get("DORBIT_FLYTE_MIN_DISK_GIB", "50"))
    if disk_gib < 0:
        raise ValueError("DORBIT_FLYTE_MIN_DISK_GIB must be non-negative")
    models = [
        s.strip()
        for s in os.environ.get("DORBIT_FLYTE_GPU_MODELS", "").split(",")
        if s.strip()
    ]
    return {
        "gpu_count": spec.gpu_count,
        "runtime_image": spec.image,
        "models": models or None,
        "min_disk_gib": disk_gib,
        "max_hourly_usd": rate,
        "ttl_seconds": seconds,
    }


def _registry_auth(image: str) -> RegistryAuth | None:
    path = os.getenv("DORBIT_FLYTE_REGISTRY_AUTH_FILE")
    if not path:
        return None
    # Drop a tag (if present) but preserve the registry's port.
    repository = image.partition("@")[0]
    prefix, slash, name = repository.rpartition("/")
    repository = prefix + slash + name.partition(":")[0]
    try:
        entries = json.loads(Path(path).read_text())
        if not isinstance(entries, dict):
            raise ValueError
        if repository not in entries:
            return None
        entry = entries[repository]
        username, password = entry["username"], entry["password"]
        if not all(isinstance(value, str) and value for value in (username, password)):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(
            "Cannot read pull credentials from DORBIT_FLYTE_REGISTRY_AUTH_FILE"
        ) from None
    return RegistryAuth(username, password)


class ComputeBackend:
    def __init__(self):
        self.client = Client.from_env()
        self.artifacts = ArtifactStore.from_env()
        self.root = Path(
            os.getenv("DORBIT_FLYTE_STATE_DIR", "~/.local/state/flyteplugins-dorbit")
        ).expanduser()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.stat().st_mode & 0o077 or self.root.stat().st_uid != os.getuid():
            raise ValueError("DORBIT_FLYTE_STATE_DIR must be owner-only (mode 0700)")
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS actions (
                id TEXT PRIMARY KEY, spec TEXT NOT NULL, requirements TEXT NOT NULL,
                expires REAL NOT NULL, admitted INTEGER DEFAULT 0, claimed INTEGER DEFAULT 0,
                retry_launch_after REAL DEFAULT 0,
                intent TEXT, phase TEXT, message TEXT)""")
            legacy = self.root / "actions.sqlite"
            if legacy.is_file():
                db.execute(
                    "ATTACH DATABASE ? AS legacy",
                    (legacy.resolve().as_uri() + "?mode=ro",),
                )
                if db.execute(
                    "SELECT 1 FROM legacy.actions WHERE phase IS NULL LIMIT 1"
                ).fetchone():
                    raise RuntimeError(
                        "Finish open Flyte actions with the previous RunPod connector before upgrading"
                    )
                db.execute("""INSERT OR IGNORE INTO actions(id,spec,requirements,expires,phase,message)
                    SELECT id,spec,'{}',expires,phase,message FROM legacy.actions""")

    @contextmanager
    def _db(self):
        with (
            closing(
                sqlite3.connect(
                    self.root / "compute-actions.sqlite", timeout=30, uri=True
                )
            ) as db,
            db,
        ):
            db.row_factory = sqlite3.Row
            yield db

    @contextmanager
    def _lock(self, lease_id):
        with (self.root / f"compute-{UUID(lease_id)}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _row(self, lease_id):
        with self._db() as db:
            return db.execute(
                "SELECT * FROM actions WHERE id=?", (lease_id,)
            ).fetchone()

    def _update(self, lease_id, **fields):
        # Column names come exclusively from the call sites below.
        assignments = ", ".join(f"{name}=?" for name in fields)
        with self._db() as db:
            db.execute(
                f"UPDATE actions SET {assignments} WHERE id=?",
                (*fields.values(), lease_id),
            )

    def start(self, spec: TaskSpec):
        lease_id = spec.lease_id
        encoded = json.dumps(asdict(spec), sort_keys=True)
        with self._lock(lease_id):
            job = self._row(lease_id)
            if job is None:
                _, inputs, _ = self.artifacts.task_paths(spec)
                if spec.directory_inputs:
                    self.artifacts.directory_sources(spec, inputs)
                requirements = _requirements(spec)
                with self._db() as db:
                    db.execute(
                        "INSERT INTO actions(id,spec,requirements,expires) VALUES (?,?,?,?)",
                        (
                            lease_id,
                            encoded,
                            json.dumps(requirements),
                            time.time() + requirements["ttl_seconds"],
                        ),
                    )
                job = self._row(lease_id)
            # Older inline-only records predate the optional file interface.
            previous = TaskSpec(**json.loads(job["spec"]))
            if encoded != json.dumps(asdict(previous), sort_keys=True):
                raise ValueError(
                    "Flyte lease ID already belongs to another task specification"
                )
            if not job["phase"] and not job["intent"] and not job["admitted"]:
                if time.time() >= job["expires"]:
                    self._observe(job)
                else:
                    self._admit(job)

    def _admit(self, job):
        lease_id = job["id"]
        try:
            requirements = json.loads(job["requirements"])
            auth = _registry_auth(requirements["runtime_image"])
            if auth is not None:
                requirements["registry_auth"] = auth
            lease = self.client.acquire(lease_id, **requirements)
        except DorbitError as exc:
            if exc.status not in {400, 402, 403, 409, 410, 422}:
                raise
            # Never release an existing lease whose specification conflicted with ours.
            self._update(lease_id, phase="failed", message=exc.code)
            return None
        self._update(lease_id, admitted=1, expires=lease.expires_at.timestamp())
        return lease

    def _observe(self, job):
        lease_id = job["id"]
        try:
            lease = self.client.get(lease_id)
        except DorbitError as exc:
            if exc.status == 404 and not job["admitted"]:
                # create() may have died before submitting. Only a replay of create
                # may initiate procurement. Sweep can still recover a lost PUT reply.
                if time.time() >= job["expires"]:
                    self._update(
                        lease_id,
                        phase="failed",
                        message=job["intent"] or "deadline_exceeded",
                    )
                return None
            if exc.status == 410:
                self._update(lease_id, phase="failed", message=exc.code)
                return None
            raise
        if not job["admitted"]:
            # Check immutable requirements before treating the observed UUID as ours.
            return self._admit(job)
        return lease

    def _dispatch(self, spec, lease):
        if self.artifacts.started(spec):
            self._update(spec.lease_id, claimed=1)
            return
        try:
            manifest = self.artifacts.stage(spec, lease.expires_at.timestamp())
        except (ValueError, DecodeError):
            self._update(spec.lease_id, intent="invalid_task_artifacts")
            self.client.release(spec.lease_id)
            return
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in {
                "NoSuchKey",
                "404",
                "NotFound",
                "AccessDenied",
            }:
                raise
            self._update(spec.lease_id, intent="artifact_access_failed")
            self.client.release(spec.lease_id)
            return
        # A process can exit before claiming the task. Retry after its initial S3 reads.
        # Concurrent or delayed runners still contend for the same conditional S3 PUT.
        self._update(spec.lease_id, retry_launch_after=time.time() + 10)
        with self.client.connect(spec.lease_id) as node:
            result = node.run(
                ["python3", "-c", _LAUNCH],
                input=manifest.encode(),
                check=False,
                timeout=30,
            )
        if result.returncode in {126, 127} or (
            result.returncode == 1 and result.stdout.strip() == "worker_launch_failed"
        ):
            self._update(spec.lease_id, intent="worker_launch_failed")

    def _advance(self, lease_id, *, cancel=False, sweep=False):
        with self._lock(lease_id):
            job = self._row(lease_id)
            if job is None:
                raise LookupError("Unknown Flyte lease")
            if job["phase"]:
                return Status(job["phase"], job["message"])
            intent = job["intent"]
            if cancel and not intent:
                intent = "cancelled"
                self._update(lease_id, intent=intent)
                job = self._row(lease_id)
            lease = self._observe(job)
            if lease is None:
                job = self._row(lease_id)
                return Status(job["phase"] or "running", job["message"] or "")
            payload = json.loads(job["spec"])
            spec = TaskSpec(**(payload | {"argv": tuple(payload["argv"])}))
            if not intent:
                outcome = (
                    self.artifacts.outcome(spec)
                    if lease.state not in {"queued", "provisioning"}
                    else None
                )
                if outcome:
                    intent = outcome
                elif time.time() >= lease.expires_at.timestamp():
                    intent = "deadline_exceeded"
                if intent:
                    self._update(lease_id, intent=intent)
            if intent and lease.state in {"queued", "provisioning", "ready"}:
                lease = self.client.release(lease_id)
            if lease.state in {"released", "failed"} and lease.cleanup in {
                "confirmed",
                "not_required",
            }:
                success = (
                    intent == "outputs.pb"
                    and lease.state == "released"
                    and lease.cleanup == "confirmed"
                )
                message = (
                    self.artifacts.error_message(spec)
                    if intent == "error.pb"
                    else intent or lease.reason or lease.state
                )
                self.artifacts.cleanup(spec, discard_files=not success)
                phase = "succeeded" if success else "failed"
                self._update(lease_id, phase=phase, message=message)
                return Status(phase, message)
            if (
                lease.state == "ready"
                and not intent
                and not job["claimed"]
                and time.time() >= job["retry_launch_after"]
                and time.time() + 1 < lease.expires_at.timestamp()
                and not sweep
            ):
                self._dispatch(spec, lease)
            return Status("running", lease.state)

    def status(self, lease_id):
        try:
            return self._advance(lease_id)
        except (httpx.TransportError, SSHException, OSError, EOFError, TimeoutExpired):
            return Status("running", "Retrying connection")
        except DorbitError as exc:
            if exc.status in {408, 429, 502, 503, 504} or (
                exc.status == 409 and exc.code != "lease_spec_conflict"
            ):
                return Status("running", "Retrying lease observation")
            raise

    def cancel(self, lease_id):
        self._advance(lease_id, cancel=True)

    def sweep(self):
        with self._db() as db:
            ids = [
                row["id"]
                for row in db.execute(
                    "SELECT id FROM actions WHERE phase IS NULL ORDER BY expires"
                )
            ]
        failed = False
        for lease_id in ids:
            try:
                self._advance(lease_id, sweep=True)
            except Exception:  # noqa: BLE001 - reconcile the remaining attempts
                failed = True
        if failed:
            raise RuntimeError("Some Flyte lease reconciliations need another sweep")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconcile open Flyte GPU leases.")
    parser.add_argument(
        "--watch", action="store_true", help="keep reconciling every 10 seconds"
    )
    args = parser.parse_args()
    backend = ComputeBackend()
    while True:
        try:
            backend.sweep()
        except Exception as exc:  # noqa: BLE001 - redact exception details at the process boundary
            # Transport exceptions can contain signed URLs or authentication details.
            print(
                f"Lease reconciliation failed ({type(exc).__name__})", file=sys.stderr
            )
            if not args.watch:
                raise SystemExit(1) from None
        if not args.watch:
            return
        time.sleep(10)
