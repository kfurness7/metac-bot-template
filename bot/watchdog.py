"""
Ends the program if it gets stuck.

New runs step back while an older one is going, so a run that hangs could stop all
forecasting for hours. Python can't stop a stuck thread, but the whole program can go.
"""

from __future__ import annotations

import faulthandler
import sys

STUCK_AFTER = 40 * 60  # seconds without a new look at Metaculus, which normally takes 3 minutes
LAST_STEPS = 2 * 60  # to leave, once everything is done and saved


def limit(seconds: float) -> None:
    """End the program in this many seconds, unless this is called again or called off."""
    faulthandler.dump_traceback_later(seconds, exit=True, file=sys.__stderr__)


def call_off() -> None:
    faulthandler.cancel_dump_traceback_later()
