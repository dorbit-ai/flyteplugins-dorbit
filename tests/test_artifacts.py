import io
import json
import tarfile
import time
from dataclasses import replace
from uuid import uuid4

import pytest
from conftest import BUCKET, CONTROL_ROOT, ROOT
from flyteidl2.core.execution_pb2 import ContainerError, ErrorDocument
from flyteidl2.task import common_pb2

from flyteplugins.dorbit import runner
from flyteplugins.dorbit.artifacts import ArtifactStore
from flyteplugins.dorbit.backend import TaskSpec


def attempt():
    result = f"{ROOT}/run/{uuid4()}"
    argv = (
        "a0",
        "--inputs",
        result + "/inputs.pb",
        "--outputs-path",
        result,
        "--tgz",
        result + "/code_bundle/example.tar.gz",
        "--dest",
        "/opt/flyte",
        "--version",
        "test",
        "--name",
        "a0",
        "--run-name",
        "test",
        "--project",
        "project",
        "--domain",
        "dev",
        "--org",
        "org",
        "--raw-data-path",
        result + "/raw",
        "--checkpoint-path",
        result + "/ckpt",
        "--prev-checkpoint",
        result + "/previous",
        "--resolver",
        "flyte._internal.resolvers.default.DefaultTaskResolver",
        "mod",
        "workload",
        "instance",
        "check",
    )
    return TaskSpec(
        str(uuid4()),
        "image",
        argv,
        {"OMP_NUM_THREADS": "1", "AWS_SECRET_ACCESS_KEY": "must-not-forward"},
        1,
        result,
    )


def put_workload(s3, spec, source, inputs):
    key = spec.output_prefix.removeprefix(f"s3://{BUCKET}/")
    data = source.encode("utf-8")
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        entry = tarfile.TarInfo("workload.py")
        entry.size = len(data)
        tar.addfile(entry, io.BytesIO(data))
    s3.put_object(
        Bucket=BUCKET, Key=f"{key}/code_bundle/example.tar.gz", Body=stream.getvalue()
    )
    s3.put_object(
        Bucket=BUCKET, Key=f"{key}/inputs.pb", Body=inputs.SerializeToString()
    )
    return key


def test_scoped_a0_transport(s3, monkeypatch):
    monkeypatch.setenv("DORBIT_API_KEY", "connector-only")
    store = ArtifactStore.from_env()
    spec = attempt()
    source = """import os
import flyte
env = flyte.TaskEnvironment(name="test", image="ubuntu:latest")
@env.task
def check(x: int) -> int:
    assert os.environ['OMP_NUM_THREADS'] == '1'
    assert 'DORBIT_API_KEY' not in os.environ
    assert 'FLYTE_DORBIT_MANIFEST' not in os.environ and 'AWS_SECRET_ACCESS_KEY' not in os.environ
    return x * 2
"""
    inputs = common_pb2.Inputs()
    inputs.literals.add(name="x").value.scalar.primitive.integer = 21
    key = put_workload(s3, spec, source, inputs)
    signed = store.stage(spec, int(time.time()) + 180)
    assert store.outcome(spec) is None
    monkeypatch.setenv("FLYTE_DORBIT_MANIFEST", signed)
    runner.main()
    assert store.outcome(spec) == "outputs.pb"
    response = s3.get_object(Bucket=BUCKET, Key=f"{key}/outputs.pb")
    outputs = common_pb2.Outputs.FromString(response["Body"].read())
    assert outputs.literals[0].value.scalar.primitive.integer == 42
    # If the provider restarts the container, it must not rerun user code.
    monkeypatch.setattr(runner, "_execute", lambda *_: pytest.fail("repeated workload"))
    monkeypatch.setenv("FLYTE_DORBIT_MANIFEST", signed)
    runner.main()
    store.cleanup(spec)
    assert store.outcome(spec) is None
    assert s3.head_object(Bucket=BUCKET, Key=f"{key}/outputs.pb")["ContentLength"] > 0
    assert (
        s3.head_object(Bucket=BUCKET, Key=f"{key}/code_bundle/example.tar.gz")[
            "ContentLength"
        ]
        > 0
    )


def test_user_error_and_reference_input(s3, monkeypatch):
    store = ArtifactStore.from_env()
    spec = attempt()
    source = """import flyte
env = flyte.TaskEnvironment(name="test", image="ubuntu:latest")
@env.task
def check():
    raise ValueError('raised in user task')
"""
    key = put_workload(s3, spec, source, common_pb2.Inputs())
    monkeypatch.setenv(
        "FLYTE_DORBIT_MANIFEST", store.stage(spec, int(time.time()) + 180)
    )
    runner.main()
    assert store.outcome(spec) == "error.pb"
    assert store.error_message(spec) == "ValueError: raised in user task"
    assert s3.head_object(Bucket=BUCKET, Key=f"{key}/error.pb")["ContentLength"] > 0

    other = attempt()
    inputs = common_pb2.Inputs()
    inputs.literals.add(name="x").value.scalar.blob.uri = "s3://other/input"
    put_workload(s3, other, source, inputs)
    monkeypatch.setenv(
        "FLYTE_DORBIT_MANIFEST", store.stage(other, int(time.time()) + 180)
    )
    with pytest.raises(SystemExit):
        runner.main()
    assert store.outcome(other) == "worker_failure"


def test_limits_and_versioned_cleanup(s3):
    s3.put_bucket_versioning(
        Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"}
    )
    store = ArtifactStore.from_env()
    spec = attempt()
    expires = int(time.time()) + 120
    with pytest.raises(ValueError):
        ArtifactStore(s3, ROOT, ROOT + "/nested")
    with pytest.raises(ValueError):
        store.stage(spec, 0)
    for flag, value in (
        ("--inputs", ROOT + "/other/inputs.pb"),
        ("--tgz", CONTROL_ROOT + "/example.tar.gz"),
        ("--tgz", ROOT + "/other-run/code_bundle/example.tar.gz"),
        ("--tgz", ROOT + "/../private/example.tar.gz"),
        ("--outputs-path", ROOT + "-shadow/out"),
    ):
        argv = list(spec.argv)
        argv[argv.index(flag) + 1] = value
        with pytest.raises(ValueError):
            store.stage(replace(spec, argv=tuple(argv)), expires)
    trusted_root = f"s3://{BUCKET}/registered-code"
    approved = ArtifactStore(s3, ROOT, CONTROL_ROOT, code_root=trusted_root)
    registered = list(spec.argv)
    registered[registered.index("--tgz") + 1] = trusted_root + "/release/code.tgz"
    approved.stage(replace(spec, argv=tuple(registered)), expires)
    prefix = f"private/{spec.lease_id}/"
    store.stage(spec, expires)
    s3.delete_object(Bucket=BUCKET, Key=prefix + "manifest.json")
    store.stage(spec, expires)
    s3.put_object(Bucket=BUCKET, Key=prefix + "other", Body=b"user data")
    s3.put_object(
        Bucket=BUCKET,
        Key=prefix + "finished.json",
        Body=json.dumps("worker_failure").encode(),
    )
    store.cleanup(spec)
    store.cleanup(spec)
    versions = s3.list_object_versions(Bucket=BUCKET, Prefix=prefix)
    assert [v["Key"] for v in versions["Versions"]] == [prefix + "other"]
    assert not versions.get("DeleteMarkers")


def test_task_status_hides_capabilities_and_handles_missing_or_malformed_errors(s3):
    store = ArtifactStore.from_env()
    spec = attempt()
    key = spec.output_prefix.removeprefix(f"s3://{BUCKET}/") + "/error.pb"
    marker = f"private/{spec.lease_id}/finished.json"
    s3.put_object(Bucket=BUCKET, Key=marker, Body=json.dumps("outputs.pb").encode())
    assert store.outcome(spec) == "worker_failure"
    fallback = store.error_message(spec)
    assert "failed" in fallback
    s3.put_object(Bucket=BUCKET, Key=key, Body=b"\xff")
    assert store.error_message(spec) == fallback
    message = (
        "network error involving https://objects.example/data?X-Amz-Signature=redact-me"
    )
    doc = ErrorDocument(error=ContainerError(code="RemoteFailure", message=message))
    s3.put_object(Bucket=BUCKET, Key=key, Body=doc.SerializeToString())
    assert store.error_message(spec) == "RemoteFailure (details in Flyte error.pb)"
    doc.error.message = "invalid value\n" * 400
    s3.put_object(Bucket=BUCKET, Key=key, Body=doc.SerializeToString())
    summary = store.error_message(spec)
    assert len(summary) <= 415 and "\n" not in summary
    assert store.error_message(replace(spec, output_prefix=CONTROL_ROOT)) == fallback


def test_dir_to_file_survives_worker_and_control_cleanup(s3, monkeypatch):
    from flyteidl2.core.types_pb2 import BlobType

    store = ArtifactStore.from_env()
    spec = replace(attempt(), directory_inputs=("dataset",), file_outputs=("o0",))
    inputs = common_pb2.Inputs()
    blob = inputs.literals.add(name="dataset").value.scalar.blob
    blob.metadata.type.dimensionality = BlobType.MULTIPART
    blob.uri = ROOT + "/calibration set/"
    for name, data in [
        ("shards/part 1.csv", b"1,2\n"),
        ("empty", b""),
        ("extra/", b""),
    ]:
        s3.put_object(Bucket=BUCKET, Key="flyte/calibration set/" + name, Body=data)

    key = put_workload(
        s3,
        spec,
        """import os
from pathlib import Path
from tempfile import TemporaryDirectory
import flyte
from flyte.io import Dir, File
env = flyte.TaskEnvironment(name="files", image="ubuntu:latest")
@env.task
async def check(dataset: Dir) -> File:
    assert "AWS_ACCESS_KEY_ID" not in os.environ
    root = Path(await dataset.download())
    assert (root / "extra").is_dir()
    assert (root / "empty").read_bytes() == b""
    with TemporaryDirectory() as work:
        model = Path(work) / "trained model.bin"
        model.write_bytes((root / "shards/part 1.csv").read_bytes())
        return await File.from_local(model)
""",
        inputs,
    )
    monkeypatch.setenv("FLYTE_DORBIT_MANIFEST", store.stage(spec, time.time() + 180))
    runner.main()
    assert store.outcome(spec) == "outputs.pb"
    store.cleanup(spec)
    outputs = common_pb2.Outputs.FromString(
        s3.get_object(Bucket=BUCKET, Key=key + "/outputs.pb")["Body"].read()
    )
    output = outputs.literals[0].value.scalar.blob
    model_key = f"{key}/dorbit-files/{spec.lease_id}/0/trained model.bin"
    assert output.uri == f"s3://{BUCKET}/{model_key}"
    assert s3.get_object(Bucket=BUCKET, Key=model_key)["Body"].read() == b"1,2\n"
    assert (
        s3.list_object_versions(Bucket=BUCKET, Prefix=f"private/{spec.lease_id}/").get(
            "Versions", []
        )
        == []
    )


@pytest.mark.parametrize(
    "uri",
    [
        ROOT,
        CONTROL_ROOT + "/private-data",
        ROOT + "/sibling/../other",
        ROOT + "/sibling/%2e%2e",
    ],
)
def test_directory_scope_is_checked_before_signing_objects(s3, uri):
    from flyteidl2.core.types_pb2 import BlobType

    spec = replace(attempt(), directory_inputs=("dataset",))
    inputs = common_pb2.Inputs()
    blob = inputs.literals.add(name="dataset").value.scalar.blob
    blob.metadata.type.dimensionality = BlobType.MULTIPART
    blob.uri = uri
    put_workload(s3, spec, "", inputs)
    with pytest.raises(ValueError):
        ArtifactStore.from_env().stage(spec, time.time() + 180)


def test_unpublished_file_or_wrong_slot_fails_and_partial_versions_are_removed(s3):
    s3.put_bucket_versioning(
        Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"}
    )
    store = ArtifactStore.from_env()
    spec = replace(attempt(), file_outputs=("o0",))
    key = spec.output_prefix.removeprefix(f"s3://{BUCKET}/")
    folder = f"{key}/dorbit-files/{spec.lease_id}"
    s3.put_object(
        Bucket=BUCKET,
        Key=f"private/{spec.lease_id}/finished.json",
        Body=b'"outputs.pb"',
    )
    outputs = common_pb2.Outputs()
    output = outputs.literals.add(name="o0").value.scalar.blob
    for wrong in (
        f"{folder}/0/missing",
        f"{folder}/1/model",
        f"{folder}/0/../other",
        f"{folder}/0/a/b",
    ):
        output.uri = f"s3://{BUCKET}/{wrong}"
        s3.put_object(
            Bucket=BUCKET, Key=key + "/outputs.pb", Body=outputs.SerializeToString()
        )
        assert store.outcome(spec) == "worker_failure"
    for data in [b"first upload", b"retry"]:
        s3.put_object(Bucket=BUCKET, Key=folder + "/0/partial", Body=data)
    s3.put_object(Bucket=BUCKET, Key=folder + "-sibling/0/model", Body=b"unrelated")
    store.cleanup(spec, discard_files=True)
    store.cleanup(spec, discard_files=True)
    objects = s3.list_object_versions(Bucket=BUCKET, Prefix=folder)
    assert [obj["Key"] for obj in objects["Versions"]] == [folder + "-sibling/0/model"]
    assert not objects.get("DeleteMarkers")
