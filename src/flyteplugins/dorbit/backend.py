"""The interface between Flyte and the operator's durable GPU-lease backend."""

from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True)
class TaskSpec:
    lease_id: str
    image: str
    argv: tuple[str, ...]
    env: dict[str, str]
    gpu_count: int
    output_prefix: str
    directory_inputs: tuple[str, ...] = ()
    file_outputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Status:
    phase: Literal["running", "succeeded", "failed"]
    message: str = ""


class Backend(Protocol):
    def start(self, spec: TaskSpec) -> None: ...

    def status(self, lease_id: str) -> Status: ...

    def cancel(self, lease_id: str) -> None: ...
