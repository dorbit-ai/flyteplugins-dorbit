import asyncio
from uuid import UUID

import flyte
import pytest
from flyte.connectors import ConnectorRegistry
from flyteidl2.connector.connector_pb2 import TaskExecutionMetadata
from flyteidl2.core.execution_pb2 import TaskExecution
from flyteidl2.core.tasks_pb2 import TaskTemplate

from flyteplugins.dorbit import Dorbit, DorbitConnector
from flyteplugins.dorbit.backend import Status
from flyteplugins.dorbit.connector import LeaseMetadata
from flyteplugins.dorbit.task import TASK_TYPE


def template(outputs="s3://artifacts/run-1/action/0"):
    tt = TaskTemplate(type=TASK_TYPE, custom={"gpu_count": 2})
    tt.container.image = "example/gpu-worker:v1"
    tt.container.args.extend(
        ("a0", "--inputs", "s3://artifacts/inputs.pb", "--outputs-path", outputs)
    )
    return tt


class InMemoryDriver:
    def __init__(self):
        self.jobs = {}
        self.states = {}
        self.cancels = []

    def start(self, spec):
        previous = self.jobs.setdefault(spec.lease_id, spec)
        if previous != spec:
            raise ValueError("Changed task spec for existing lease")
        self.states.setdefault(spec.lease_id, Status("running"))

    def status(self, lease_id):
        return self.states[lease_id]

    def cancel(self, lease_id):
        self.cancels.append(lease_id)


def test_flyte_routes_native_task_with_gpu_override():
    env = flyte.TaskEnvironment(
        name="dorbit-test", image=flyte.Image.from_base("example/worker:v1")
    )

    @env.task
    async def scale(value: int) -> int:
        return value * 2

    placed = scale.override(plugin_config=Dorbit(gpu_count=3))
    assert placed.task_type == TASK_TYPE
    assert placed.custom_config(None) == {"gpu_count": 3}
    assert placed.native_interface == scale.native_interface
    assert isinstance(ConnectorRegistry.get_connector(TASK_TYPE), DorbitConnector)


def test_roundtrip_replay_restart_and_retry():
    backend = InMemoryDriver()
    connector = DorbitConnector(backend=backend)
    tt = template()
    tt.container.env.add(key="OMP_NUM_THREADS", value="4")
    meta = TaskExecutionMetadata()
    run = meta.task_execution_id.node_execution_id.execution_id
    run.name, run.project, run.domain = "run-1", "demo", "development"
    meta.environment_variables.update(
        {"_U_RUN_BASE": "s3://artifacts/run-1", "PRIVATE_TOKEN": "ignored"}
    )

    def submit(instance):
        return asyncio.run(
            instance.create(
                tt, "s3://artifacts/run-1/action", task_execution_metadata=meta
            )
        )

    first = submit(connector)
    fresh = DorbitConnector(backend=backend)
    assert submit(fresh) == first
    assert len(backend.jobs) == 1
    assert UUID(first.lease_id).version == 5
    spec = backend.jobs[first.lease_id]
    assert spec.image == tt.container.image
    assert spec.argv == tuple(tt.container.args)
    assert spec.output_prefix == "s3://artifacts/run-1/action/0"
    assert spec.gpu_count == 2
    assert spec.env == {
        "OMP_NUM_THREADS": "4",
        "FLYTE_INTERNAL_EXECUTION_PROJECT": "demo",
        "FLYTE_INTERNAL_EXECUTION_DOMAIN": "development",
        "FLYTE_INTERNAL_EXECUTION_ID": "run-1",
        "FLYTE_ATTEMPT_NUMBER": "0",
        "_U_RUN_BASE": "s3://artifacts/run-1",
    }
    restored = LeaseMetadata.decode(first.encode())
    assert asyncio.run(fresh.get(restored)).phase == TaskExecution.RUNNING
    backend.states[first.lease_id] = Status("succeeded")
    assert asyncio.run(fresh.get(restored)).phase == TaskExecution.SUCCEEDED
    backend.states[first.lease_id] = Status("failed", "GPU task reported a child error")
    resource = asyncio.run(fresh.get(restored))
    assert (resource.phase, resource.message) == (
        TaskExecution.FAILED,
        "GPU task reported a child error",
    )
    asyncio.run(fresh.delete(restored))
    asyncio.run(fresh.delete(restored))
    assert backend.cancels == [first.lease_id] * 2
    tt.container.args[-1] = "s3://artifacts/run-1/action/replayed"
    with pytest.raises(ValueError, match="Changed task spec"):
        submit(fresh)
    assert len(backend.jobs) == 1
    meta.task_execution_id.retry_attempt = 1
    second = submit(fresh)
    assert second.lease_id != first.lease_id


def test_local_id_comes_from_rendered_attempt_outputs():
    backend = InMemoryDriver()
    connector = DorbitConnector(backend=backend)
    a = asyncio.run(connector.create(template("s3://demo/first"), "s3://demo/"))
    b = asyncio.run(connector.create(template("s3://demo/other"), "s3://demo/"))
    assert a.lease_id != b.lease_id


def test_reject_task_credentials_before_acquiring_a_lease():
    tt = template()
    tt.container.env.add(key="AWS_SECRET_ACCESS_KEY", value="never-expose-this")
    backend = InMemoryDriver()
    with pytest.raises(ValueError, match="environment setting") as exc:
        asyncio.run(DorbitConnector(backend=backend).create(tt, "s3://artifacts/run-1"))
    assert "never-expose-this" not in str(exc.value)
    assert not backend.jobs
    tt.ClearField("container")
    tt.container.CopyFrom(template().container)
    tt.security_context.secrets.add(key="cloud-credentials")
    with pytest.raises(ValueError, match="task secrets"):
        asyncio.run(DorbitConnector(backend=backend).create(tt, "s3://artifacts/run-1"))
    assert not backend.jobs


@pytest.mark.parametrize("count", [0, -2, True, "2", 1.5])
def test_reject_invalid_gpu_count(count):
    with pytest.raises(ValueError, match="positive integer"):
        Dorbit(gpu_count=count)


@pytest.mark.parametrize(
    "output",
    [
        "s3://another-bucket/allowed/0",
        "s3://bucket/allowed-sibling/0",
        "s3://bucket/allowed/%2e%2e/another-run/0",
        "s3://bucket/allowed/0?signed=secret",
    ],
)
def test_result_must_stay_within_assigned_prefix(output):
    backend = InMemoryDriver()
    with pytest.raises(ValueError, match="output"):
        asyncio.run(
            DorbitConnector(backend=backend).create(
                template(output), "s3://bucket/allowed"
            )
        )
    assert not backend.jobs


def test_connector_records_top_level_file_interface():
    from flyteidl2.core.types_pb2 import BlobType

    backend = InMemoryDriver()
    tt = template()
    tt.interface.inputs.variables.add(
        key="data"
    ).value.type.blob.dimensionality = BlobType.MULTIPART
    tt.interface.outputs.variables.add(
        key="weights"
    ).value.type.blob.dimensionality = BlobType.SINGLE
    pickle = tt.interface.outputs.variables.add(key="opaque").value.type.blob
    pickle.format = "PythonPickle"
    meta = asyncio.run(
        DorbitConnector(backend=backend).create(tt, "s3://artifacts/run-1")
    )
    assert backend.jobs[meta.lease_id].directory_inputs == ("data",)
    assert backend.jobs[meta.lease_id].file_outputs == ("weights",)
