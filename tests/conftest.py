import os
import sys
from pathlib import Path

import boto3
import pytest
from botocore.config import Config
from moto.server import ThreadedMotoServer

BUCKET = "flyte-dorbit-test"
ROOT = f"s3://{BUCKET}/flyte"
CONTROL_ROOT = f"s3://{BUCKET}/private"


@pytest.fixture
def s3(monkeypatch):
    # A real HTTP endpoint lets the runner consume ordinary object-specific URLs.
    monkeypatch.setenv(
        "PATH", os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"]))
    )
    srv = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    srv.start()
    try:
        host, port = srv.get_host_and_port()
        for name, value in {
            "AWS_ACCESS_KEY_ID": "testing",
            "AWS_SECRET_ACCESS_KEY": "testing",
            "AWS_DEFAULT_REGION": "us-east-1",
            "AWS_ENDPOINT_URL_S3": f"http://{host}:{port}",
            "DORBIT_FLYTE_S3_ROOT": ROOT,
            "DORBIT_FLYTE_CONTROL_S3_ROOT": CONTROL_ROOT,
        }.items():
            monkeypatch.setenv(name, value)
        client = boto3.client("s3", config=Config(signature_version="s3v4"))
        client.create_bucket(Bucket=BUCKET)
        yield client
    finally:
        srv.stop()
