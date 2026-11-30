"""Run the double task on a GPU leased from Dorbit."""

import os
from dataclasses import dataclass

import flyte

from flyteplugins.dorbit import Dorbit

env = flyte.TaskEnvironment(
    name="dorbit-example",
    image=flyte.Image.from_base(
        os.environ.get(
            "DORBIT_EXAMPLE_IMAGE",
            "public.ecr.aws/t6a2n2z3/dorbit/flyte-worker@"
            "sha256:5d94cdcdf9d1ff92948f41c0fb50ae7300a2424d6af4f9a4f12a554e5ee8282f",
        )
    ),
)


@dataclass
class Result:
    value: int
    device: str
    model: str


@env.task
async def double(value: int, device: str) -> Result:
    if device == "cpu":
        return Result(value * 2, "cpu", "CPU")
    if device != "cuda":
        raise ValueError("Expected cpu or cuda")
    import torch

    tensor = torch.tensor(value, device="cuda")
    return Result(
        int((tensor * 2).item()), tensor.device.type, torch.cuda.get_device_name(0)
    )


@env.task
async def pipeline(value: int = 21, device: str = "cuda") -> Result:
    remote_double = double.override(plugin_config=Dorbit(gpu_count=1))
    return await remote_double(value=value, device=device)
