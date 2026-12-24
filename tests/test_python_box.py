"""
Attacks on the locked Python box, with the real container.

Skipped where Docker isn't available, unless NEED_DOCKER is set, as it is on GitHub.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from bot.setup_check import BREAK_OUT
from bot.toolbox import ToolBox
from bot.tools.python_box import PythonBox, container_command

IMAGE = os.getenv("SANDBOX_IMAGE", "forecast-sandbox")


def docker_works() -> bool:
    return bool(shutil.which("docker")) and not subprocess.run(["docker", "info"], capture_output=True).returncode


needs_docker = pytest.mark.skipif(
    not os.getenv("NEED_DOCKER") and not docker_works(), reason="Docker isn't available here"
)


@pytest.fixture
def box() -> PythonBox:
    return PythonBox(IMAGE)


def test_the_box_is_started_with_every_lock_on(tmp_path):
    command = " ".join(container_command("image", "name", tmp_path))
    for lock in ("--network none", "--read-only", "--cap-drop ALL", "--user 65534:65534", "no-new-privileges",
                 "--pids-limit", "--memory 768m", "readonly", "--pull never"):  # fmt: skip
        assert lock in command
    for hole in ("--env", " -e ", "--privileged", "docker.sock", "--volume", " -v "):
        assert hole not in command


async def test_without_docker_code_is_never_run(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    result = await PythonBox().run(f"open('{tmp_path}/x', 'w')")
    assert not result.ok and "isn't available" in result.text
    assert not (tmp_path / "x").exists()


@needs_docker
async def test_there_is_no_way_out(box, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "must-stay-outside")
    assert (await box.run(BREAK_OUT)).text == "LOCKED"
    everything = await box.run("import os; print(dict(os.environ)); print(open('/proc/self/environ').read())")
    assert "must-stay-outside" not in everything.text


@needs_docker
@pytest.mark.parametrize(
    ("code", "says"),
    [
        ("while True: pass", "longer than"),
        ("x = bytearray(3_000_000_000); print(len(x))", ""),
        ("print('y' * 5_000_000)", "printed too much"),
        ("1/0", "ZeroDivisionError"),
        ("import subprocess\nfor _ in range(500): subprocess.Popen(['sleep', '50'])", ""),
    ],
)
async def test_bad_code_is_stopped(box, code, says):
    result = await box.run(code, seconds=3)
    assert not result.ok and says in result.text


@needs_docker
async def test_the_promised_helpers_need_no_import(box):
    code = "print(math.sqrt(49), np.mean([1, 3]), stats.norm.cdf(0), len(pd.Series([1, 2])))"
    assert (await box.run(code)).text == "7.0 2.0 0.5 2"


@needs_docker
async def test_the_model_can_build_a_forecast_from_data(stage, questions):
    question = questions["numeric"]
    async with stage(lambda *_: []) as s:
        s.services.python = PythonBox(IMAGE)
        tools = ToolBox(question, s.services)
        await tools.use("get_data", {"source": "fred", "id": "X"})
        code = (
            "s = load('X'); moves = changes(s, 30); print(len(s), round(float(np.std(moves)), 2))\n"
            "middle = (Q['lower'] + Q['upper']) / 2; width = (Q['upper'] - Q['lower']) / 12\n"
            "save_samples(np.random.default_rng(0).normal(middle, width, 20000))"
        )
        text = await tools.use("run_python", {"code": code})
        assert text.startswith("1000 ") and "Curve saved. Percentiles" in text, text
        assert len(tools.evidence.saved_curve) == question.cdf_size


async def test_a_failed_build_is_tried_again_later(monkeypatch):
    box, clock, builds = PythonBox(), [1000.0], []

    async def build() -> bool:
        builds.append(clock[0])
        return len(builds) > 1

    monkeypatch.setattr(box, "_build", build)
    monkeypatch.setattr("bot.tools.python_box.time.monotonic", lambda: clock[0])
    assert not await box.prepare() and box.broken
    clock[0] += 60
    assert not await box.prepare() and len(builds) == 1
    clock[0] += 600
    assert await box.prepare() and not box.broken
