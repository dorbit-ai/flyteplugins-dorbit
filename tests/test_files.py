import os

import httpx
import pytest

from flyteplugins.dorbit.files import _download, _open_staged_file, safe_relative_name


@pytest.mark.parametrize(
    "name", ["/tmp/model", "a/../../model", "a//b", r"a\b", "a/.", "a\0b"]
)
def test_reject_invalid_directory_entry(name):
    with pytest.raises(ValueError):
        safe_relative_name(name)


def test_output_reader_rejects_references_outside_staging(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    other = tmp_path / "other"
    other.write_bytes(b"private")
    (raw / "link").symlink_to(other)
    (raw / "parent").symlink_to(tmp_path, target_is_directory=True)
    os.link(other, raw / "hardlink")
    os.mkfifo(raw / "fifo")
    for path in [
        other,
        raw / "link",
        raw / "parent" / "other",
        raw / "hardlink",
        raw / "fifo",
    ]:
        with (
            pytest.raises((OSError, ValueError)),
            _open_staged_file(raw, "local://" + str(path)),
        ):
            pytest.fail("unexpected output file access")


def test_interrupted_download_retries_from_byte_zero(tmp_path, monkeypatch):
    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            yield b"partial response"
            raise httpx.ReadError("interrupted")

    calls = []

    def serve(request):
        calls.append(request.url)
        if len(calls) == 1:
            return httpx.Response(200, stream=Interrupted())
        return httpx.Response(200, stream=httpx.ByteStream(b"complete"))

    monkeypatch.setattr("flyteplugins.dorbit.files.time.sleep", lambda _: None)
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        _download(client, "https://objects.test/input", tmp_path / "input")
    assert (tmp_path / "input").read_bytes() == b"complete"
    assert len(calls) == 2


def test_retry_rewinds_upload_and_preserves_filename(tmp_path, monkeypatch):
    from flyteidl2.core.literals_pb2 import Blob

    from flyteplugins.dorbit.files import publish_file

    raw = tmp_path / "raw"
    raw.mkdir()
    model = raw / "trained model.bin"
    model.write_bytes(b"complete model contents")
    blob = Blob(uri="local://" + str(model))
    grant = {
        "url": "https://objects.test/upload",
        "prefix": "s3://bucket/attempt/0/",
        "fields": {"key": "attempt/0/${filename}"},
    }
    bodies = []

    def serve(request):
        bodies.append(request.read())
        return httpx.Response(503 if len(bodies) == 1 else 204)

    monkeypatch.setattr("flyteplugins.dorbit.files.time.sleep", lambda _: None)
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        publish_file(client, blob, grant, raw)
    assert len(bodies) == 2
    for body in bodies:
        assert (
            b"complete model contents" in body
            and b"attempt/0/trained model.bin" in body
        )
    assert blob.uri == "s3://bucket/attempt/0/trained model.bin"
