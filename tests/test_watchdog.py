"""A stuck run has to end by itself, because new runs wait behind it. Tried in a separate program."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

STUCK_THREAD = """
import asyncio, time, main
main.watchdog.LAST_STEPS = 1

async def job():
    asyncio.get_running_loop().run_in_executor(None, time.sleep, 60)
    await asyncio.sleep(0.1)
    print("done", flush=True)
    return True

asyncio.run(main.finish(job()))
"""
STUCK_LOOP = """
import time
from bot import watchdog
watchdog.limit(1)
print("done", flush=True)
time.sleep(60)
"""
NOT_STUCK = """
import time
from bot import watchdog
for _ in range(4):
    watchdog.limit(1)
    time.sleep(0.4)
watchdog.call_off()
time.sleep(1.2)
print("done", flush=True)
"""


@pytest.mark.parametrize(("code", "result"), [(STUCK_THREAD, 1), (STUCK_LOOP, 1), (NOT_STUCK, 0)])
def test_only_a_stuck_program_is_ended(code, result):
    started = time.monotonic()
    ran = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent,
                         capture_output=True, text=True, timeout=45)  # fmt: skip
    assert ran.returncode == result and "done" in ran.stdout, ran.stderr[-500:]
    assert time.monotonic() - started < 40
