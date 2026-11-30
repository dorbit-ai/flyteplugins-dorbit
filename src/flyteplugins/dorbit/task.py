"""Flyte task placement on a Dorbit GPU lease."""

from dataclasses import dataclass

from flyte.connectors import AsyncConnectorExecutorMixin
from flyte.extend import AsyncFunctionTaskTemplate, TaskPluginRegistry

TASK_TYPE = "dorbit-function"


@dataclass(frozen=True)
class Dorbit:
    """Run this native Flyte function on a lease with the requested GPU count."""

    gpu_count: int = 1

    def __post_init__(self) -> None:
        if type(self.gpu_count) is not int or self.gpu_count < 1:
            raise ValueError("gpu_count must be a positive integer")


class DorbitFunctionTask(AsyncConnectorExecutorMixin, AsyncFunctionTaskTemplate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_type = TASK_TYPE

    def custom_config(self, sctx):
        return {"gpu_count": self.plugin_config.gpu_count}


TaskPluginRegistry.register(Dorbit, DorbitFunctionTask)
