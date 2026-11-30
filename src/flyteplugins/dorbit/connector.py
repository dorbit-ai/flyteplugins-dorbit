"""Flyte 2 connector for native function tasks executed on Dorbit leases."""

import asyncio
import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit
from uuid import NAMESPACE_URL, uuid5

from flyte.connectors import AsyncConnector, ConnectorRegistry, Resource, ResourceMeta
from flyteidl2.connector.connector_pb2 import TaskExecutionMetadata
from flyteidl2.core.execution_pb2 import TaskExecution
from flyteidl2.core.tasks_pb2 import TaskTemplate
from flyteidl2.core.types_pb2 import BlobType

from .backend import Backend, TaskSpec
from .task import TASK_TYPE, Dorbit


@dataclass
class LeaseMetadata(ResourceMeta):
    lease_id: str


# User literals are restricted to typed tuning flags. Identity and storage
# access come from the trusted platform and operator, respectively.
_TASK_ENV = {
    "OMP_NUM_THREADS": re.compile(r"[1-9][0-9]*"),
    "PYTHONUNBUFFERED": re.compile(r"[01]"),
    "TOKENIZERS_PARALLELISM": re.compile(r"true|false", re.IGNORECASE),
}
_PLATFORM_ENV = (
    "RUN_NAME",
    "ACTION_NAME",
    "_U_ORG_NAME",
    "_U_RUN_BASE",
    "_U_EP_OVERRIDE",
    "_U_INSECURE",
    "_U_USE_ACTIONS",
)
_PHASES = {
    "running": TaskExecution.RUNNING,
    "succeeded": TaskExecution.SUCCEEDED,
    "failed": TaskExecution.FAILED,
}


def _execution_env(
    template: TaskTemplate, metadata: TaskExecutionMetadata | None
) -> dict[str, str]:
    env = {}
    if template.security_context.secrets:
        raise ValueError("Flyte task secrets are unsupported by the Dorbit connector")
    for entry in template.container.env:
        allowed = _TASK_ENV.get(entry.key)
        if allowed is None or not allowed.fullmatch(entry.value):
            raise ValueError(
                f"Unsupported Dorbit task environment setting: {entry.key}"
            )
        env[entry.key] = entry.value

    if metadata is not None:
        if metadata.HasField("task_execution_id"):
            attempt = metadata.task_execution_id
            run = attempt.node_execution_id.execution_id
            identity = {
                "_U_ORG_NAME": run.org,
                "FLYTE_INTERNAL_EXECUTION_PROJECT": run.project,
                "FLYTE_INTERNAL_EXECUTION_DOMAIN": run.domain,
                "FLYTE_INTERNAL_EXECUTION_ID": run.name,
                "FLYTE_ATTEMPT_NUMBER": str(attempt.retry_attempt),
            }
            env.update((name, value) for name, value in identity.items() if value)
        for name in _PLATFORM_ENV:
            if name in metadata.environment_variables:
                env[name] = metadata.environment_variables[name]
    return env


def _result_prefix(argv: tuple[str, ...], output_prefix: str) -> str:
    if argv.count("--outputs-path") != 1:
        raise ValueError("Expected one --outputs-path in Flyte's a0 command")
    index = argv.index("--outputs-path") + 1
    if (
        index == len(argv)
        or not argv[index]
        or argv[index].startswith("-")
        or "{{" in argv[index]
    ):
        raise ValueError("Flyte must supply a resolved --outputs-path")

    # The local SDK puts the result in a generated child of the RPC prefix.
    # The platform supplies the attempt prefix when calling the gRPC service.
    result = argv[index].rstrip("/")
    parent = urlsplit(output_prefix)
    child = urlsplit(result)
    if (
        not output_prefix
        or not result
        or (child.scheme, child.netloc) != (parent.scheme, parent.netloc)
    ):
        raise ValueError("Flyte outputs must be within the assigned output prefix")
    for uri in (parent, child):
        path = unquote(uri.path)
        if (
            uri.query
            or uri.fragment
            or uri.username is not None
            or "\\" in path
            or ".." in path.split("/")
        ):
            raise ValueError("Invalid Flyte output prefix")
    boundary = parent.path.rstrip("/")
    if child.path != boundary and not child.path.startswith(boundary + "/"):
        raise ValueError("Flyte outputs must be within the assigned output prefix")
    return result


def _blob_names(variables, dimensionality):
    return tuple(
        sorted(
            entry.key
            for entry in variables
            if entry.value.type.HasField("blob")
            and entry.value.type.blob.dimensionality == dimensionality
            and entry.value.type.blob.format != "PythonPickle"
        )
    )


class DorbitConnector(AsyncConnector[LeaseMetadata]):
    name = "Dorbit GPU lease"
    task_type_name = TASK_TYPE
    metadata_type = LeaseMetadata

    def __init__(self, backend: Backend | None = None):
        self._backend = backend

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            from .compute import ComputeBackend

            self._backend = ComputeBackend()
        return self._backend

    async def create(
        self,
        task_template: TaskTemplate,
        output_prefix: str,
        inputs=None,
        task_execution_metadata: TaskExecutionMetadata | None = None,
        **kwargs,
    ) -> LeaseMetadata:
        container = task_template.container
        argv = (*container.command, *container.args)
        if not container.image or not argv or argv[0] != "a0":
            raise ValueError(
                "Dorbit requires a Flyte native function image and a0 command"
            )
        result_prefix = _result_prefix(argv, output_prefix)
        if "gpu_count" not in task_template.custom:
            raise ValueError("Dorbit task is missing gpu_count")
        count = task_template.custom["gpu_count"]
        if isinstance(count, float) and count.is_integer():
            count = int(count)
        config = Dorbit(gpu_count=count)

        attempt = b""
        if task_execution_metadata is not None and task_execution_metadata.HasField(
            "task_execution_id"
        ):
            attempt = task_execution_metadata.task_execution_id.SerializeToString(
                deterministic=True
            )
        # A replay with a changed payload must reach the same backend lease so
        # the backend can compare the spec. Local Flyte supplies no attempt ID.
        identity = f"cluster/{attempt.hex()}" if attempt else f"local/{result_prefix}"
        lease_id = str(uuid5(NAMESPACE_URL, f"flyteplugins-dorbit/{identity}"))
        spec = TaskSpec(
            lease_id=lease_id,
            image=container.image,
            argv=argv,
            env=_execution_env(task_template, task_execution_metadata),
            gpu_count=config.gpu_count,
            output_prefix=result_prefix,
            directory_inputs=_blob_names(
                task_template.interface.inputs.variables, BlobType.MULTIPART
            ),
            file_outputs=_blob_names(
                task_template.interface.outputs.variables, BlobType.SINGLE
            ),
        )
        await asyncio.to_thread(self.backend.start, spec)
        return LeaseMetadata(lease_id=lease_id)

    async def get(self, resource_meta: LeaseMetadata, **kwargs) -> Resource:
        state = await asyncio.to_thread(self.backend.status, resource_meta.lease_id)
        return Resource(phase=_PHASES[state.phase], message=state.message)

    async def delete(self, resource_meta: LeaseMetadata, **kwargs) -> None:
        await asyncio.to_thread(self.backend.cancel, resource_meta.lease_id)


ConnectorRegistry.register(DorbitConnector())
