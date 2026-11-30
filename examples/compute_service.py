"""A local lease endpoint and certificate-only SSH worker for CPU rehearsals."""

import asyncio
import json
import os
import secrets
import shlex
import sys
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import asyncssh

from flyteplugins.dorbit.compute import _LAUNCH


@contextmanager
def compute_service(api, *, launch=None):
    ca = asyncssh.generate_private_key("ssh-ed25519")
    host_key = asyncssh.generate_private_key("ssh-ed25519")
    key = secrets.token_hex(24)

    class Worker(asyncssh.SSHServer):
        def public_key_auth_supported(self):
            return True

        def validate_ca_key(self, username, candidate):
            return username == "worker" and candidate == ca.convert_to_public()

    async def exec_launcher(session):
        argv = shlex.split(session.command)
        manifest = await session.stdin.read()
        if argv != ["python3", "-c", _LAUNCH] or not manifest.startswith(
            "http://127.0.0.1:"
        ):
            session.exit(1)
            return
        if launch is None:
            child = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                env={
                    "PATH": os.pathsep.join(
                        [os.path.dirname(sys.executable), os.defpath]
                    )
                },
            )
            await child.communicate(manifest.encode())
            returncode = child.returncode
        else:
            returncode = launch(manifest)
        api.launches += 1
        if api.drop_launch_reply:
            api.drop_launch_reply = False
            session.channel.get_connection().abort()
        else:
            session.exit(returncode)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    async def listen():
        return await asyncssh.create_server(
            Worker,
            "127.0.0.1",
            0,
            server_host_keys=[host_key],
            process_factory=exec_launcher,
        )

    ssh = asyncio.run_coroutine_threadsafe(listen(), loop).result(timeout=10)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Authorization") != "Bearer " + key:
                self.send_error(401)
                return
            parts = self.path.split("/")
            assert parts[:4] == ["", "compute", "v1", "leases"]
            lease_id = parts[4]
            data = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"null"
            )
            status = 200
            if self.command == "PUT":
                gpu = data.pop("gpu")
                api.acquire(
                    lease_id, gpu_count=gpu["count"], models=gpu.get("models"), **data
                )
                status = 201
            elif self.path.endswith("/release"):
                api.release(lease_id)
                status = 202
            lease = api.get(lease_id)
            response = {
                "id": lease_id,
                "state": lease.state,
                "expires_at": lease.expires_at.isoformat(),
                "cleanup": lease.cleanup,
            }
            if self.path.endswith("/access"):
                assert lease.state == "ready" and set(data) == {"public_key"}
                cert = ca.generate_user_certificate(
                    asyncssh.import_public_key(data["public_key"]),
                    lease_id,
                    principals=["worker"],
                    valid_before="+1m",
                )
                response = {
                    "host": "127.0.0.1",
                    "port": ssh.get_port(),
                    "username": "worker",
                    "host_public_key": host_key.export_public_key().decode().strip(),
                    "user_certificate": cert.export_certificate().decode().strip(),
                    "expires_at": (
                        datetime.now(UTC) + timedelta(minutes=1)
                    ).isoformat(),
                }
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        do_PUT = do_POST = do_GET

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http_thread = threading.Thread(target=http.serve_forever, daemon=True)
    http_thread.start()
    try:
        yield f"http://127.0.0.1:{http.server_port}", key
    finally:
        http.shutdown()
        http.server_close()
        http_thread.join()

        async def close():
            ssh.close()
            await ssh.wait_closed()

        asyncio.run_coroutine_threadsafe(close(), loop).result(timeout=10)
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()
