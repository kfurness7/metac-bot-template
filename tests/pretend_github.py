"""A small stand-in for GitHub's API, run on this machine."""

from __future__ import annotations

import io
import json
import threading
import zipfile
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

BOT = "github-actions[bot]"


def ago(**time: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(**time)).strftime("%Y-%m-%dT%H:%M:%SZ")


def zipped(**files: bytes) -> bytes:
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        for name, data in files.items():
            archive.writestr(name.replace("_enc", ".enc"), data)
    return packed.getvalue()


class PretendGitHub:
    def __init__(self) -> None:
        self.issues: list[dict] = []
        self.comments: dict[int, list[dict]] = {}
        self.issues_off = False
        self.runs: list[dict] = []
        self.workflows: list[dict] = []
        self.enabled: list[int] = []
        self.artifacts: list[dict] = []
        self.files: dict[int, bytes] = {}
        self.down = False
        self.leaked = False  # whether the storage site was shown our token
        self.repo = {"has_issues": True}
        self.storage = self._serve(self._storage)
        self.api = self._serve(self._api)

    # What the tests set up -------------------------------------------------

    def add_run(self, number: int, event: str = "workflow_dispatch", status: str = "completed",
                **time: float) -> None:  # fmt: skip
        self.runs.insert(0, {"id": number, "event": event, "status": status, "created_at": ago(**time)})

    def add_artifact(self, name: str, data: bytes = b"", outsider: bool = False, **time: float) -> int:
        number = len(self.artifacts) + 1
        run = {"id": number, "repository_id": 1, "head_repository_id": 2 if outsider else 1}
        self.artifacts.insert(0, {"id": number, "name": name, "expired": False,
                                  "created_at": ago(**time), "workflow_run": run})  # fmt: skip
        self.files[number] = data
        return number

    # The pretend servers ---------------------------------------------------

    def _serve(self, answer) -> HTTPServer:
        class Handler(BaseHTTPRequestHandler):
            def reply(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                status, content, headers = answer(self, self.command, self.path, body)
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(content if isinstance(content, bytes) else json.dumps(content).encode())

            do_GET = do_POST = do_PUT = reply

            def log_message(self, *_) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        return server

    def _storage(self, handler, method, path, body):
        self.leaked = self.leaked or "Authorization" in handler.headers
        return 200, self.files[int(path.strip("/"))], {}

    def _api(self, handler, method, path, body):
        assert handler.headers["Authorization"] == "Bearer pretend"
        if self.down:
            return 500, {"message": "down"}, {}
        parts = urlsplit(path)
        asked = {name: values[0] for name, values in parse_qs(parts.query).items()}
        place = parts.path.removeprefix("/repos/sam/forecast-bot")
        if place.startswith("/issues"):
            return self._issues(method, place, body)
        if place.startswith("/actions/artifacts/"):
            number = place.split("/")[3]
            port = self.storage.server_port
            return 302, b"", {"Location": f"http://localhost:{port}/{number}"}
        if place == "/actions/artifacts":
            found = [a for a in self.artifacts if a["name"] == asked["name"]]
            size, page = int(asked["per_page"]), int(asked["page"])
            return 200, {"artifacts": found[(page - 1) * size : page * size]}, {}
        if place == "/actions/workflows":
            return 200, {"workflows": self.workflows}, {}
        if place.endswith("/enable"):
            self.enabled.append(int(place.split("/")[3]))
            return 204, b"", {}
        if place.endswith("/runs"):
            found = [r for r in self.runs if all(r[k] == asked[k] for k in ("event", "status") if k in asked)]
            return 200, {"workflow_runs": found[: int(asked["per_page"])]}, {}
        return 200, self.repo, {}

    def _issues(self, method, place, body):
        if self.issues_off:
            return 410, {"message": "Issues are disabled for this repo"}, {}
        if place.endswith("/comments"):
            comments = self.comments.setdefault(int(place.split("/")[2]), [])
            if method == "POST":
                comments.append({**body, "user": {"login": BOT}})
            return 200, comments, {}
        if method == "POST":
            self.issues.insert(0, {**body, "number": len(self.issues) + 1, "state": "open",
                                   "closed_at": None, "user": {"login": BOT}})  # fmt: skip
        return 200, self.issues, {}

    def close(self) -> None:
        self.api.shutdown()
        self.storage.shutdown()
