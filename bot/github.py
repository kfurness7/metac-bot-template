"""
The few things the bot asks of GitHub itself. Only Python's standard library is used, so
alerts still go out when installing the bot is what broke.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit

# Everything that can go wrong when asking GitHub something. HTTPError is one of these.
TROUBLE = (urllib.error.URLError, OSError, KeyError, TypeError, ValueError)


class _KeepTokenHome(urllib.request.HTTPRedirectHandler):
    """GitHub passes downloads on to a storage site, which must not see our token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        onward = super().redirect_request(req, fp, code, msg, headers, newurl)
        if onward is not None and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
            onward.remove_header("Authorization")
        return onward


_opener = urllib.request.build_opener(_KeepTokenHome)


def repo() -> str:
    return os.environ["GITHUB_REPOSITORY"]


def owner() -> str:
    return repo().split("/")[0]


def _send(method: str, path: str, body: dict | None = None) -> bytes:
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    request = urllib.request.Request(
        f"{api}/repos/{repo()}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
        },
    )
    with _opener.open(request, timeout=60) as response:
        return response.read()


def call(method: str, path: str, body: dict | None = None):
    """One request about this repo. Raises urllib.error.HTTPError if GitHub refuses."""
    return json.loads(_send(method, path, body) or b"null")


def download(path: str) -> bytes:
    return _send("GET", path)


def artifacts(name: str, pages: int = 1) -> list[dict]:
    """
    Files that this repo's own runs saved under a name, newest first. Runs for other
    people's pull requests also land in this list, so those are left out.
    """
    found: list[dict] = []
    for page in range(1, pages + 1):
        listed = call("GET", f"/actions/artifacts?name={name}&per_page=100&page={page}")["artifacts"]
        for item in listed:
            run = item.get("workflow_run") or {}
            ours = run.get("repository_id") == run.get("head_repository_id")
            if ours and not item.get("expired"):
                found.append(item)
        if len(listed) < 100:
            break
    return found


def write_outputs(**values: str) -> None:
    """Hand values to the next job."""
    for name, value in values.items():
        value = " ".join(str(value).split())
        print(f"{name}: {value}")
        if path := os.environ.get("GITHUB_OUTPUT"):
            with open(path, "a") as file:
                file.write(f"{name}={value}\n")
