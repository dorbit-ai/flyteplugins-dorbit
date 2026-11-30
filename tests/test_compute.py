import asyncio
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
import pytest
from compute_service import compute_service
from dorbit import DorbitError, Lease
from flyteidl2.core.execution_pb2 import TaskExecution
from flyteidl2.core.tasks_pb2 import TaskTemplate
from flyteidl2.task import common_pb2
from test_artifacts import BUCKET, attempt, put_workload

from flyteplugins.dorbit import DorbitConnector
from flyteplugins.dorbit.backend import Status
from flyteplugins.dorbit.compute import ComputeBackend
from flyteplugins.dorbit.connector import LeaseMetadata


class Compute:
    def __init__(self):
        self.specs = {}
        self.leases = {}
        self.submissions = 0
        self.releases = 0
        self.launches = 0
        self.drop_launch_reply = False
        self.drop_put_reply = False

    def acquire(self, lease_id, **requirements):
        self.submissions += 1
        if self.specs.setdefault(lease_id, requirements) != requirements:
            raise DorbitError(409, "lease_spec_conflict", "Changed request")
        self.leases.setdefault(
            lease_id,
            Lease(
                UUID(lease_id),
                "queued",
                datetime.now(UTC) + timedelta(minutes=3),
                "not_required",
                None,
                None,
                self,
            ),
        )
        if self.drop_put_reply:
            self.drop_put_reply = False
            raise httpx.ReadError("missing PUT reply")
        return self.get(lease_id)

    def get(self, lease_id):
        if lease_id not in self.leases:
            raise DorbitError(404, "not_found", "Unknown lease")
        return self.leases[lease_id]

    def set_state(self, lease_id, state, cleanup):
        self.leases[lease_id] = replace(
            self.leases[lease_id], state=state, cleanup=cleanup
        )

    def release(self, lease_id):
        self.releases += 1
        if self.get(lease_id).state != "cleanup_blocked":
            self.set_state(lease_id, "releasing", "pending")
        return self.get(lease_id)


@pytest.fixture
def setup(s3, tmp_path, monkeypatch):
    api = Compute()
    image = "example/worker@sha256:" + "a" * 64
    for name, value in {
        "DORBIT_FLYTE_ALLOWED_IMAGES": image,
        "DORBIT_FLYTE_MAX_HOURLY_USD": "0.50",
        "DORBIT_FLYTE_TTL_SECONDS": "180",
        "DORBIT_FLYTE_STATE_DIR": str(tmp_path),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DORBIT_FLYTE_REGISTRY_AUTH_FILE", raising=False)
    monkeypatch.delenv("DORBIT_FLYTE_GPU_MODELS", raising=False)
    monkeypatch.delenv("DORBIT_FLYTE_MIN_DISK_GIB", raising=False)
    return api, replace(attempt(), image=image), s3


@pytest.fixture
def wire(setup, monkeypatch):
    api, _, _ = setup
    with compute_service(api) as (url, key):
        monkeypatch.setenv("DORBIT_COMPUTE_URL", url)
        monkeypatch.setenv("DORBIT_API_KEY", key)
        yield setup


@pytest.fixture
def backend_setup(setup, monkeypatch):
    api, _, _ = setup
    monkeypatch.setattr("flyteplugins.dorbit.compute.Client.from_env", lambda: api)
    return setup


def test_connector_uses_hosted_lease_api_by_default(setup, monkeypatch):
    monkeypatch.delenv("DORBIT_COMPUTE_URL", raising=False)
    monkeypatch.setenv("DORBIT_API_KEY", "test-key")
    assert DorbitConnector().backend.client.url == "https://dorbit.ai/api/compute/v1"


def test_pinned_image_uses_default_lease_limits(wire, monkeypatch):
    api, spec, _ = wire
    for key in (
        "DORBIT_FLYTE_ALLOWED_IMAGES",
        "DORBIT_FLYTE_MAX_HOURLY_USD",
        "DORBIT_FLYTE_TTL_SECONDS",
    ):
        monkeypatch.delenv(key)
    backend = ComputeBackend()
    backend.start(spec)
    lease = api.specs[spec.lease_id]
    assert lease["runtime_image"] == spec.image
    assert lease["max_hourly_usd"] == "0.50"
    assert lease["ttl_seconds"] == 900


def test_cluster_can_restrict_images_and_lease_limits(backend_setup, monkeypatch):
    api, spec, _ = backend_setup
    monkeypatch.setenv("DORBIT_FLYTE_ALLOWED_IMAGES", "")
    backend = ComputeBackend()
    with pytest.raises(ValueError, match="restricts"):
        backend.start(spec)
    assert api.submissions == 0
    monkeypatch.setenv("DORBIT_FLYTE_ALLOWED_IMAGES", spec.image)
    monkeypatch.setenv("DORBIT_FLYTE_MAX_HOURLY_USD", "0.25")
    backend.start(spec)
    lease = api.specs[spec.lease_id]
    assert lease["max_hourly_usd"] == "0.25"
    assert lease["ttl_seconds"] == 180


@pytest.mark.parametrize(
    "repository,authenticated",
    [
        ("registry.example:5000/team/worker:release", True),
        ("registry.example:5000/team/worker", True),
        ("registry.example:5000/team/other", False),
        ("other.example/team/worker", False),
    ],
)
def test_registry_credentials_only_reach_matching_lease_requests(
    wire, monkeypatch, tmp_path, repository, authenticated
):
    api, spec, _ = wire
    credentials = {"username": "pull-user", "password": "test-pull-token"}
    auth_file = tmp_path / "pull.json"
    auth_file.write_text(json.dumps({"registry.example:5000/team/worker": credentials}))
    monkeypatch.setenv("DORBIT_FLYTE_REGISTRY_AUTH_FILE", str(auth_file))
    monkeypatch.delenv("DORBIT_FLYTE_ALLOWED_IMAGES")
    spec = replace(spec, image=repository + "@sha256:" + "b" * 64)
    backend = ComputeBackend()
    backend.start(spec)
    request = api.specs[spec.lease_id]
    if authenticated:
        assert request["registry_auth"] == credentials
    else:
        assert "registry_auth" not in request
    assert "test-pull-token" not in repr(dict(backend._row(spec.lease_id)))


def test_invalid_credentials_do_not_expose_secrets_or_request_a_lease(
    backend_setup, monkeypatch, tmp_path
):
    api, spec, _ = backend_setup
    auth_file = tmp_path / "pull.json"
    auth_file.write_text('{"example/worker":{"password":"test-pull-token"}}')
    monkeypatch.setenv("DORBIT_FLYTE_REGISTRY_AUTH_FILE", str(auth_file))
    with pytest.raises(ValueError, match="DORBIT_FLYTE_REGISTRY_AUTH_FILE") as error:
        ComputeBackend().start(spec)
    assert "test-pull-token" not in str(error.value)
    assert api.submissions == 0


def test_requested_gpu_models_reach_the_lease_api(wire, monkeypatch):
    api, spec, _ = wire
    monkeypatch.setenv("DORBIT_FLYTE_GPU_MODELS", "A40_PCIE_48GB, L40S_PCIE_48GB")
    monkeypatch.setenv("DORBIT_FLYTE_MIN_DISK_GIB", "64")
    DorbitConnector().backend.start(spec)
    assert api.specs[spec.lease_id]["min_disk_gib"] == 64
    assert api.specs[spec.lease_id]["models"] == ["A40_PCIE_48GB", "L40S_PCIE_48GB"]


@pytest.mark.parametrize(
    "source,expected",
    [("return x * 2", "outputs.pb"), ("raise ValueError('child failed')", "error.pb")],
)
def test_default_backend_recovers_after_dispatch_and_reads_a0_outcome(
    wire, source, expected
):
    api, spec, s3 = wire
    inp = common_pb2.Inputs()
    inp.literals.add(name="x").value.scalar.primitive.integer = 21
    key = put_workload(
        s3,
        spec,
        f"""import flyte
env = flyte.TaskEnvironment(name='sample', image='ubuntu:latest')
@env.task
def check(x: int) -> int:
    {source}
""",
        inp,
    )
    connector = DorbitConnector()
    assert isinstance(connector.backend, ComputeBackend)
    template = TaskTemplate(custom={"gpu_count": 1})
    template.container.args.extend(spec.argv)
    template.container.image = spec.image

    def submit():
        return asyncio.run(connector.create(template, spec.output_prefix))

    metadata = submit()
    assert submit() == metadata
    lease_id = metadata.lease_id
    spec = replace(spec, lease_id=lease_id)
    assert api.specs[lease_id] == {
        "gpu_count": 1,
        "runtime_image": spec.image,
        "models": None,
        "min_disk_gib": 50,
        "max_hourly_usd": "0.50",
        "ttl_seconds": 180,
    }
    assert api.submissions == 1
    api.set_state(lease_id, "ready", "pending")
    api.drop_launch_reply = True
    assert asyncio.run(connector.get(metadata)).phase == TaskExecution.RUNNING

    # Recreate the default backend and RPC metadata, as in a connector restart.
    fresh = DorbitConnector()
    metadata = LeaseMetadata.decode(metadata.encode())
    deadline = time.monotonic() + 30
    while not fresh.backend.artifacts.started(spec) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert fresh.backend.artifacts.started(spec)
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert all(
            state.phase == "running"
            for state in pool.map(fresh.backend.status, [lease_id] * 3)
        )
    while not api.releases and time.monotonic() < deadline:
        assert asyncio.run(fresh.get(metadata)).phase == TaskExecution.RUNNING
        time.sleep(0.05)
    assert api.releases and api.launches == 1
    api.set_state(lease_id, "cleanup_blocked", "unconfirmed")
    assert asyncio.run(fresh.get(metadata)).phase == TaskExecution.RUNNING
    api.set_state(lease_id, "released", "confirmed")
    fresh.backend.sweep()
    state = asyncio.run(fresh.get(metadata))
    if expected == "outputs.pb":
        assert state.phase == TaskExecution.SUCCEEDED
        response = s3.get_object(Bucket=BUCKET, Key=key + "/outputs.pb")
        result = common_pb2.Outputs.FromString(response["Body"].read())
        assert result.literals[0].value.scalar.primitive.integer == 42
    else:
        assert (state.phase, state.message) == (
            TaskExecution.FAILED,
            "ValueError: child failed",
        )
    assert fresh.backend.artifacts.outcome(spec) is None


def test_lost_put_then_cancel_and_reconcile(backend_setup, monkeypatch):
    api, spec, _ = backend_setup
    backend = ComputeBackend()
    api.drop_put_reply = True
    with pytest.raises(httpx.ReadError):
        backend.start(spec)
    monkeypatch.setenv("DORBIT_FLYTE_MAX_HOURLY_USD", "0.01")
    fresh = ComputeBackend()
    fresh.cancel(spec.lease_id)
    assert api.submissions == 2 and len(api.leases) == 1
    assert api.releases == 1 and api.launches == 0
    api.set_state(spec.lease_id, "released", "not_required")
    fresh.cancel(spec.lease_id)
    assert fresh.status(spec.lease_id) == Status("failed", "cancelled")


def test_conflict_and_concurrent_replay(backend_setup):
    api, spec, _ = backend_setup
    backend = ComputeBackend()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(backend.start, [spec] * 4))
    assert api.submissions == 1
    with pytest.raises(ValueError, match="another task"):
        backend.start(replace(spec, gpu_count=2))
    other = replace(spec, lease_id=str(UUID(int=42)))
    api.specs[other.lease_id] = {"conflicting": True}
    backend.start(other)
    backend.cancel(other.lease_id)
    assert backend.status(other.lease_id) == Status("failed", "lease_spec_conflict")
    assert api.releases == 0


def test_invalid_image_rejected_before_put(backend_setup):
    api, spec, _ = backend_setup
    with pytest.raises(ValueError, match="sha256"):
        ComputeBackend().start(replace(spec, image="user/worker:latest"))
    assert api.submissions == 0


def test_worker_can_resume_if_ssh_disconnects_before_claim(backend_setup, monkeypatch):
    from contextlib import nullcontext
    from subprocess import CompletedProcess
    from types import SimpleNamespace

    api, spec, _ = backend_setup
    now = time.time()
    monkeypatch.setattr(
        "flyteplugins.dorbit.compute.time", SimpleNamespace(time=lambda: now)
    )
    replies = iter([(255, ""), (1, "worker_launch_failed\n")])

    def run(argv, **kwargs):
        api.launches += 1
        code, message = next(replies)
        return CompletedProcess(argv, code, message, "")

    monkeypatch.setattr(
        api, "connect", lambda _: nullcontext(SimpleNamespace(run=run)), raising=False
    )
    backend = ComputeBackend()
    backend.start(spec)
    api.set_state(spec.lease_id, "ready", "pending")
    assert backend.status(spec.lease_id).phase == "running"
    fresh = ComputeBackend()
    assert fresh.status(spec.lease_id).phase == "running"
    assert api.launches == 1 and api.releases == 0
    now += 11
    assert fresh.status(spec.lease_id).phase == "running"
    assert api.launches == 2
    fresh.sweep()
    assert api.releases == 1
    api.set_state(spec.lease_id, "released", "confirmed")
    assert fresh.status(spec.lease_id) == Status("failed", "worker_launch_failed")


def test_expired_submission_checks_for_a_lost_reply_before_finishing(
    backend_setup, monkeypatch
):
    api, spec, _ = backend_setup
    backend = ComputeBackend()
    with monkeypatch.context() as patch:

        def no_connection(*args, **kwargs):
            raise httpx.ConnectError("offline before admission")

        patch.setattr(api, "acquire", no_connection)
        with pytest.raises(httpx.ConnectError):
            backend.start(spec)
    backend._update(spec.lease_id, expires=time.time() - 1)
    backend.start(spec)
    assert backend.status(spec.lease_id) == Status("failed", "deadline_exceeded")
    assert api.submissions == 0


def test_upgrade_drains_legacy_work_and_retains_terminal_results(
    backend_setup, tmp_path
):
    api, spec, _ = backend_setup
    legacy_spec = asdict(spec)
    del legacy_spec["directory_inputs"], legacy_spec["file_outputs"]
    with sqlite3.connect(tmp_path / "actions.sqlite") as legacy:
        legacy.execute(
            "CREATE TABLE actions(id TEXT PRIMARY KEY,spec TEXT,expires INTEGER,phase TEXT,message TEXT)"
        )
        legacy.execute(
            "INSERT INTO actions VALUES (?,?,?,NULL,NULL)",
            (spec.lease_id, json.dumps(legacy_spec, sort_keys=True), time.time()),
        )
    with pytest.raises(RuntimeError, match="previous RunPod connector"):
        ComputeBackend()
    with sqlite3.connect(tmp_path / "actions.sqlite") as legacy:
        legacy.execute("UPDATE actions SET phase='succeeded',message='outputs.pb'")
    backend = ComputeBackend()
    backend.start(spec)
    assert backend.status(spec.lease_id) == Status("succeeded", "outputs.pb")
    backend.cancel(spec.lease_id)
    assert api.submissions == api.releases == 0


def test_directory_scope_checked_before_gpu_admission(backend_setup):
    from flyteidl2.core.types_pb2 import BlobType

    api, spec, s3 = backend_setup
    spec = replace(spec, directory_inputs=("dataset",))
    inputs = common_pb2.Inputs()
    blob = inputs.literals.add(name="dataset").value.scalar.blob
    blob.metadata.type.dimensionality = BlobType.MULTIPART
    blob.uri = f"s3://{BUCKET}/private"
    put_workload(s3, spec, "", inputs)
    with pytest.raises(ValueError, match="trusted"):
        ComputeBackend().start(spec)
    assert api.submissions == 0


def test_invalid_directory_entry_after_admission_releases_lease(backend_setup):
    from flyteidl2.core.types_pb2 import BlobType

    api, spec, s3 = backend_setup
    spec = replace(spec, directory_inputs=("dataset",))
    inputs = common_pb2.Inputs()
    blob = inputs.literals.add(name="dataset").value.scalar.blob
    blob.metadata.type.dimensionality = BlobType.MULTIPART
    blob.uri = f"s3://{BUCKET}/flyte/dataset"
    put_workload(s3, spec, "", inputs)
    s3.put_object(Bucket=BUCKET, Key="flyte/dataset/bad\\name", Body=b"invalid")
    backend = ComputeBackend()
    backend.start(spec)
    api.set_state(spec.lease_id, "ready", "pending")
    assert backend.status(spec.lease_id).phase == "running"
    assert api.launches == 0 and api.releases == 1
    api.set_state(spec.lease_id, "released", "confirmed")
    assert backend.status(spec.lease_id) == Status("failed", "invalid_task_artifacts")
