"""Transfer Flyte directory inputs and file outputs with attempt-scoped S3 URLs."""

import json
import os
import stat
import time
from contextlib import ExitStack, contextmanager
from urllib.parse import urlsplit

import httpx
from flyteidl2.core.types_pb2 import BlobType

# S3's limit for one POST Object request.
MAX_FILE_SIZE = 5 * 1024**3


def require_secure_transport(url: str):
    parts = urlsplit(url)
    if (
        not parts.hostname
        or parts.username
        or parts.password
        or parts.fragment
        or (
            parts.scheme != "https"
            and not (
                parts.scheme == "http"
                and parts.hostname in {"127.0.0.1", "::1", "localhost"}
            )
        )
    ):
        raise ValueError("Object capabilities require HTTPS (or loopback HTTP)")


def safe_relative_name(name, *, basename=False):
    if (
        not name
        or "\\" in name
        or any(part in {"", ".", ".."} for part in name.split("/"))
        or any(ord(c) < 32 or ord(c) == 127 for c in name)
    ):
        raise ValueError("Invalid artifact path component")
    if basename and ("/" in name or any(char in name for char in "?#%")):
        raise ValueError("Invalid output filename")


def _transfer(operation):
    for attempt in range(3):
        try:
            return operation()
        except httpx.HTTPStatusError as exc:
            if (
                exc.response.status_code not in {408, 429, 500, 502, 503, 504}
                or attempt == 2
            ):
                raise
        except httpx.TransportError:
            if attempt == 2:
                raise
        time.sleep(2**attempt)


def _download(client, url, path, headers=None):
    require_secure_transport(url)

    def get():
        with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            with path.open("wb") as target:
                for chunk in response.iter_raw():
                    target.write(chunk)

    _transfer(get)


def materialize_directory(client, blob, grant, destination):
    if (
        blob.metadata.type.dimensionality != BlobType.MULTIPART
        or blob.uri != grant["source"]
    ):
        raise ValueError("Unexpected directory input")
    destination.mkdir()
    index = destination.with_suffix(".jsonl")
    _download(client, grant["index"], index)
    with index.open("rb") as listing:
        for line in listing:
            relative, url, etag = json.loads(line)
            name = relative.removesuffix("/")
            safe_relative_name(name)
            target = destination / name
            if relative.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                _download(client, url, target, {"If-Match": etag})
    index.unlink()
    blob.uri = str(destination)


@contextmanager
def _open_staged_file(root, uri):
    # a0 writes to fsspec's local:// filesystem. Open beneath our staging directory
    # by descriptor, without following links installed by the task.
    prefix = "local://" + str(root) + "/"
    if not uri.startswith(prefix):
        raise ValueError("Expected a File staged by Flyte under its raw data directory")
    relative = uri[len(prefix) :]
    safe_relative_name(relative)
    parts = relative.split("/")
    safe_relative_name(parts[-1], basename=True)
    with ExitStack() as stack:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory = os.open(root, flags)
        stack.callback(os.close, directory)
        for part in parts[:-1]:
            directory = os.open(part, flags, dir_fd=directory)
            stack.callback(os.close, directory)
        fd = os.open(
            parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Expected a regular staged output file")
            if info.st_size > MAX_FILE_SIZE:
                raise ValueError("Output exceeds the S3 single-object POST limit")
            yield parts[-1], stream


def publish_file(client, blob, grant, root):
    if (
        blob.metadata.type.dimensionality != BlobType.SINGLE
        or blob.metadata.type.format == "PythonPickle"
    ):
        raise ValueError("Expected a Flyte File output")
    require_secure_transport(grant["url"])
    with _open_staged_file(root, blob.uri) as (name, stream):
        # Fill in the signed key ourselves so quoted/unicode names survive multipart encoding.
        form = dict(grant["fields"])
        form["key"] = form["key"].removesuffix("${filename}") + name

        def post():
            stream.seek(0)
            response = client.post(
                grant["url"],
                data=form,
                files={"file": ("artifact", stream, "application/octet-stream")},
            )
            response.raise_for_status()

        _transfer(post)
    blob.uri = grant["prefix"] + name
