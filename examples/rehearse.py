"""Run a Flyte example entirely on this machine without leasing a GPU."""

import logging
import os
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import boto3
import flyte
from compute_service import compute_service
from example_cli import (
    TASKS,
    example_inputs,
    example_parser,
    load_example,
    print_result,
)
from flyte import storage
from flyte.connectors import ConnectorRegistry
from moto.server import ThreadedMotoServer

from flyteplugins.dorbit.connector import DorbitConnector


@dataclass
class LocalLease:
    expires_at: datetime
    state: str = "ready"
    cleanup: str = "pending"


class LocalLeases:
    """Simulate GPU leases for a local run."""

    def __init__(self):
        self.leases = {}
        self.launches = 0
        self.drop_launch_reply = False

    def acquire(self, lease_id, *, ttl_seconds, **requirements):
        deadline = datetime.now(UTC) + timedelta(seconds=ttl_seconds)
        return self.leases.setdefault(lease_id, LocalLease(deadline))

    def get(self, lease_id):
        return self.leases[lease_id]

    def release(self, lease_id):
        lease = self.get(lease_id)
        lease.state, lease.cleanup = "released", "confirmed"


@contextmanager
def local_compute(directory):
    api = LocalLeases()
    children = []
    runner = Path(sys.executable).parent / "flyteplugins-dorbit-runner"

    def launch(manifest):
        child = subprocess.Popen(
            [str(runner)],
            cwd=directory,
            start_new_session=True,
            env={
                "PATH": os.pathsep.join([str(runner.parent), os.defpath]),
                "HOME": directory,
                "FLYTE_DORBIT_MANIFEST": manifest,
            },
        )
        children.append(child)
        print("Started a task on the local worker", flush=True)
        return 0

    try:
        with compute_service(api, launch=launch) as (url, token):
            image = "rehearsal/worker@sha256:" + "0" * 64
            os.environ.update(
                DORBIT_COMPUTE_URL=url,
                DORBIT_API_KEY=token,
                DORBIT_EXAMPLE_IMAGE=image,
                DORBIT_FLYTE_ALLOWED_IMAGES=image,
                DORBIT_FLYTE_MAX_HOURLY_USD="0.50",
                DORBIT_FLYTE_TTL_SECONDS="300",
                DORBIT_FLYTE_STATE_DIR=directory,
            )
            yield api
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def main():
    parser = example_parser(__doc__, extra_examples=("file-pipeline",))
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument(
        "--exercise-failure",
        action="store_true",
        help="check that Flyte reports a task error in the smoke example",
    )
    args = parser.parse_args()
    if args.exercise_failure and args.example != "smoke":
        parser.error("--exercise-failure applies to the smoke example")
    if args.example == "smoke" and args.device != "cpu":
        parser.error("the local smoke example uses --device cpu")
    inputs = example_inputs(
        parser, args, "exercise-error" if args.exercise_failure else args.device
    )

    # These credentials belong only to the loopback server. Never use ambient AWS accounts.
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    try:
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        bucket = "flyte-dorbit-rehearsal"
        root = f"s3://{bucket}/flyte"
        os.environ.update(
            {
                "AWS_ENDPOINT_URL_S3": endpoint,
                "AWS_ACCESS_KEY_ID": "rehearsal",
                "AWS_SECRET_ACCESS_KEY": "rehearsal",
                "AWS_DEFAULT_REGION": "us-east-1",
                "AWS_EC2_METADATA_DISABLED": "true",
                "DORBIT_FLYTE_S3_ROOT": root,
                "DORBIT_FLYTE_CONTROL_S3_ROOT": f"s3://{bucket}/controls",
            }
        )
        for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN"):
            os.environ.pop(name, None)
        boto3.client("s3", endpoint_url=endpoint).create_bucket(Bucket=bucket)
        with (
            tempfile.TemporaryDirectory() as temporary,
            local_compute(temporary) as leases,
        ):
            ConnectorRegistry.register(DorbitConnector(), override=True)
            example = load_example(args.example)

            flyte.init(
                root_dir=TASKS,
                storage=storage.S3(
                    endpoint=endpoint,
                    access_key_id="rehearsal",
                    secret_access_key="rehearsal",
                    region="us-east-1",
                    addressing_style="path",
                    attach_execution_metadata=False,
                ),
            )
            try:
                run = flyte.with_runcontext(
                    mode="local", raw_data_path=root + "/demo"
                ).run(example.pipeline, **inputs)
                value = run.outputs()[0]
            except Exception as exc:
                if not args.exercise_failure or "Expected cpu or cuda" not in str(exc):
                    raise
                print("Flyte reported the expected task error.")
            else:
                if args.exercise_failure or (
                    args.example == "smoke"
                    and value != example.Result(42, "cpu", "CPU")
                ):
                    raise RuntimeError(f"Unexpected result: {value!r}")
                print_result(args.example, value)
            if args.example == "file-pipeline" and not value[
                "model_summary"
            ].startswith("rows=1000 steps=100 node="):
                raise RuntimeError("evaluate did not read the expected model file")
            expected_children = 1 if args.example in {"smoke", "file-pipeline"} else 2
            if (
                len(leases.leases) != expected_children
                or leases.launches != expected_children
                or any(lease.cleanup != "confirmed" for lease in leases.leases.values())
            ):
                raise RuntimeError(
                    f"Expected {expected_children} workers and confirmed leases, got {leases.leases}"
                )
    finally:
        server.stop()


if __name__ == "__main__":
    main()
