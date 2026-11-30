"""Run the workflow locally and its GPU tasks on GPUs leased from Dorbit."""

import os

import flyte
from example_cli import (
    TASKS,
    example_inputs,
    example_parser,
    load_example,
    print_result,
)
from flyte import storage


def main():
    parser = example_parser(__doc__)
    args = parser.parse_args()
    inputs = example_inputs(parser, args, "cuda")
    root = os.environ["DORBIT_FLYTE_S3_ROOT"].rstrip("/")
    example = load_example(args.example)

    flyte.init(
        root_dir=TASKS, storage=storage.S3.auto(region=os.environ.get("AWS_REGION"))
    )
    value = (
        flyte.with_runcontext(mode="local", raw_data_path=root + "/example")
        .run(example.pipeline, **inputs)
        .outputs()[0]
    )
    print_result(args.example, value)


if __name__ == "__main__":
    main()
