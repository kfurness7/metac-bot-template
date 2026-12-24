"""
Runs the model's Python code in a locked container.

The model reads untrusted web pages and then writes code, so the code is treated as
untrusted too. The container has:
  * no internet and no network at all
  * no keys: it gets none of this program's settings or secrets
  * a read-only disk, with only the data files this question fetched
  * limits on time, memory, processes and output

If the container can't start, there is no fallback to running the code outside it.
The model is told Python isn't available and gives percentiles by hand instead.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

SANDBOX_DIR = Path(__file__).resolve().parents[2] / "sandbox"
MARK = "@@FORECAST@@"
RUN_SECONDS = 60
MAX_OUTPUT_BYTES = 400_000
TRY_AGAIN_AFTER = 600  # seconds until a failed build is worth another go
SHOWN_CHARACTERS = 4_000


@dataclass
class BoxResult:
    text: str
    cdf: list[float] | None = None
    ok: bool = True


def _clean_environment() -> dict[str, str]:
    """What the docker command itself may see. No keys, just enough to find Docker."""
    allowed = ("PATH", "HOME", "DOCKER_HOST", "XDG_RUNTIME_DIR", "TMPDIR")
    return {name: os.environ[name] for name in allowed if name in os.environ}


def container_command(image: str, name: str, data_dir: Path | None) -> list[str]:
    command = [
        "docker", "run", "--rm", "--interactive", "--init",
        "--name", name,
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--user", "65534:65534",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--ipc", "none",
        "--pids-limit", "64",
        "--memory", "768m",
        "--memory-swap", "768m",
        "--cpus", "1",
        "--ulimit", "nofile=256:256",
        "--log-driver", "none",
        "--pull", "never",
    ]  # fmt: skip
    if data_dir is not None:
        command += ["--mount", f"type=bind,source={data_dir.resolve()},target=/data,readonly"]
    return [*command, image]


class PythonBox:
    def __init__(self, image: str = "forecast-sandbox", sandbox_dir: Path = SANDBOX_DIR):
        self.image = image
        self._dir = sandbox_dir
        self._ready: bool | None = None
        self._failed_at = 0.0
        self._lock = asyncio.Lock()
        self._at_once = asyncio.Semaphore(3)

    async def prepare(self) -> bool:
        """Build the container once. Returns False if it can't be used."""
        async with self._lock:
            waited = time.monotonic() - self._failed_at > TRY_AGAIN_AFTER
            if self._ready is None or (not self._ready and waited):
                self._ready = await self._build()
                self._failed_at = time.monotonic()
            return self._ready

    @property
    def broken(self) -> bool:
        return self._ready is False

    async def _build(self) -> bool:
        if shutil.which("docker") is None:
            logger.warning("Docker isn't installed, so Python is off for this run")
            return False
        code, _ = await self._command(["docker", "image", "inspect", self.image], 30)
        if code == 0:
            return True
        for attempt in range(2):
            code, output = await self._command(
                ["docker", "build", "--quiet", "--tag", self.image, str(self._dir)], 300
            )
            if code == 0:
                return True
            logger.warning("Building the Python box failed (try %d): %s", attempt + 1, output[-300:])
        return False

    @staticmethod
    async def _command(command: list[str], timeout: float) -> tuple[int, str]:
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                env=_clean_environment(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as error:
            return 1, type(error).__name__
        try:
            output, _ = await asyncio.wait_for(process.communicate(), timeout)
        except TimeoutError:
            process.kill()
            await process.wait()
            return 1, "took too long"
        return process.returncode or 0, output.decode(errors="replace")

    async def run(
        self,
        code: str,
        question: dict | None = None,
        data_dir: Path | None = None,
        seconds: float = RUN_SECONDS,
    ) -> BoxResult:
        if not await self.prepare():
            return BoxResult(
                "Python isn't available right now. Give your percentiles directly.", ok=False
            )
        name = f"forecast-{uuid.uuid4().hex}"
        job = json.dumps({"code": code, "question": question or {}}).encode()
        async with self._at_once:
            process = await asyncio.create_subprocess_exec(
                *container_command(self.image, name, data_dir),
                env=_clean_environment(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            problem = ""
            output = b""
            try:
                async with asyncio.timeout(seconds):
                    assert process.stdin and process.stdout
                    try:
                        process.stdin.write(job)
                        await process.stdin.drain()
                        process.stdin.close()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    while chunk := await process.stdout.read(65_536):
                        output += chunk
                        if len(output) > MAX_OUTPUT_BYTES:
                            problem = "Stopped: the code printed too much."
                            break
                    if not problem:
                        await process.wait()
            except TimeoutError:
                problem = f"Stopped: the code ran longer than {seconds:.0f} seconds."
            finally:
                if process.returncode is None:
                    # Hang up first: Docker can't stop a container while it's stuck
                    # handing us output. Docker then deletes the container itself.
                    await self._stop(process)
                    await self._command(["docker", "kill", name], 20)
        return self._read_output(output, problem, process.returncode)

    @staticmethod
    async def _stop(process: asyncio.subprocess.Process) -> None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        try:
            async with asyncio.timeout(10):
                if process.stdout is not None:
                    while await process.stdout.read(65_536):
                        pass
                await process.wait()
        except TimeoutError:
            logger.warning("A Python box took too long to stop")

    @staticmethod
    def _read_output(output: bytes, problem: str, code: int | None) -> BoxResult:
        cdf = None
        lines = []
        for line in output.decode(errors="replace").splitlines():
            if line.startswith(MARK):
                try:
                    values = json.loads(line[len(MARK) :])
                    cdf = [float(v) for v in values] if isinstance(values, list) else None
                except (ValueError, TypeError):
                    cdf = None
                continue
            lines.append(line)
        text = "\n".join(lines).strip()
        if len(text) > SHOWN_CHARACTERS:
            half = SHOWN_CHARACTERS // 2
            text = f"{text[:half]}\n[... {len(text) - 2 * half:,} characters cut ...]\n{text[-half:]}"
        if code == 137 and not problem:
            problem = "Stopped: the code used too much memory."
        ok = not problem and code == 0
        return BoxResult("\n".join(p for p in (text, problem) if p), cdf if ok else None, ok)
