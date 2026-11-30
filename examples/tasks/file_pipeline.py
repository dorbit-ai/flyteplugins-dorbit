"""Run prepare and evaluate on Flyte and train on a GPU leased by Dorbit.

Submit to your configured Flyte cluster with `python file_pipeline.py` or
`flyte run file_pipeline.py pipeline`.

Adapted from Flyte v2.13.2's examples/plugins/slurm/slurm_pipeline_example.py.
This version runs train on a GPU leased from Dorbit. See ../licenses/flyte-sdk.txt.
"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import flyte
from flyte.io import Dir, File

from flyteplugins.dorbit import Dorbit

image = flyte.Image.from_base(
    os.environ.get(
        "DORBIT_EXAMPLE_IMAGE",
        "public.ecr.aws/t6a2n2z3/dorbit/flyte-worker@"
        "sha256:693e655879c4d69d4d25b73aea6132329a134884e2f0aecc217642f3b72217ac",
    )
)
train_env = flyte.TaskEnvironment(
    name="file-pipeline-train",
    image=image,
    plugin_config=Dorbit(gpu_count=1),
)
cpu_env = flyte.TaskEnvironment(
    name="file-pipeline-cpu",
    image=image,
    resources=flyte.Resources(cpu="1", memory="1Gi"),
    depends_on=[train_env],
)


@cpu_env.task
async def prepare(rows: int = 1_000) -> Dir:
    with TemporaryDirectory() as work:
        dataset = Path(work) / "dataset"
        dataset.mkdir()
        (dataset / "train.csv").write_text(
            "".join(f"{i},{i * 2}\n" for i in range(rows))
        )
        (dataset / "MANIFEST").write_text(f"rows={rows}\n")
        return await Dir.from_local(dataset)


@train_env.task(cache="auto", retries=2)
async def train(dataset: Dir, steps: int = 100) -> File:
    local_dir = Path(await dataset.download())
    with (local_dir / "train.csv").open() as data:
        rows = sum(1 for _ in data)
    with TemporaryDirectory() as work:
        model = Path(work) / "model.txt"
        model.write_text(f"rows={rows} steps={steps} node={os.uname().nodename}\n")
        return await File.from_local(model)


@cpu_env.task
async def evaluate(model: File) -> dict[str, str]:
    async with model.open("rb") as data:
        summary = bytes(await data.read()).decode("utf-8").strip()
    return {"model_summary": summary, "evaluated_on": os.uname().nodename}


@cpu_env.task
async def pipeline(rows: int = 1_000, steps: int = 100) -> dict[str, str]:
    dataset = await prepare(rows=rows)
    model = await train(dataset=dataset, steps=steps)
    return await evaluate(model=model)


if __name__ == "__main__":
    flyte.init_from_config(root_dir=Path(__file__).resolve().parent)
    run = flyte.run(pipeline)
    print(run.url, flush=True)
    run.wait()
    print(run.outputs()[0])
