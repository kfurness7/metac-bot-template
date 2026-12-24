"""
The full record of every forecast, encrypted.

This repo is public, and so is anything its workflows save. So each run's record is
encrypted before it's saved, and only a workflow in this repo can open it: the key is
locked with the secrets already stored in GitHub's settings. Nothing extra to set up.
"""

from __future__ import annotations

import base64
import gzip
import json
import logging
import os
from collections.abc import Iterator, Mapping
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

logger = logging.getLogger(__name__)

SECRETS = ("METACULUS_TOKEN", "OPENROUTER_API_KEY")  # either one opens the log


class LogLocked(Exception):
    """None of the available secrets opens this log."""


def _lock(secret: str, salt: bytes) -> Fernet:
    key = HKDF(algorithm=SHA256(), length=32, salt=salt, info=b"forecast-log-v1").derive(
        secret.encode()
    )
    return Fernet(base64.urlsafe_b64encode(key))


class Logbook:
    """Adds records to one encrypted file. Without any secret it writes nothing."""

    def __init__(self, path: Path, secrets: Mapping[str, str] | None = None):
        given = os.environ if secrets is None else secrets
        usable = [given[name] for name in SECRETS if given.get(name)]
        self.path = path
        self._fernet: Fernet | None = None
        if not usable:
            logger.warning("No secret to encrypt with, so this run keeps no log")
            return
        key, salt = Fernet.generate_key(), os.urandom(16)
        self._fernet = Fernet(key)
        header = {
            "format": 1,
            "salt": base64.b64encode(salt).decode(),
            "keys": [_lock(secret, salt).encrypt(key).decode() for secret in usable],
        }
        self._first_line: str | None = json.dumps(header) + "\n"

    def add(self, record: dict) -> None:
        if self._fernet is None:
            return
        try:
            packed = gzip.compress(json.dumps(record, default=str, ensure_ascii=False).encode())
            if self._first_line:  # no file at all until there's something to keep
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(self._first_line)
                self._first_line = None
            with self.path.open("a") as file:
                file.write(self._fernet.encrypt(packed).decode() + "\n")
        except (OSError, TypeError, ValueError) as error:  # never lose a forecast over a log
            logger.error("Couldn't write the log: %s", type(error).__name__)


def read_log(path: Path, secrets: Mapping[str, str] | None = None) -> Iterator[dict]:
    given = os.environ if secrets is None else secrets
    lines = path.read_text().splitlines()
    if not lines:
        return
    header = json.loads(lines[0])
    salt = base64.b64decode(header["salt"])
    fernet = None
    for secret in (given[name] for name in SECRETS if given.get(name)):
        for locked in header["keys"]:
            try:
                fernet = Fernet(_lock(secret, salt).decrypt(locked.encode()))
                break
            except InvalidToken:
                continue
        if fernet:
            break
    if fernet is None:
        raise LogLocked(path.name)
    for line in lines[1:]:
        try:
            yield json.loads(gzip.decompress(fernet.decrypt(line.encode())))
        except (InvalidToken, OSError, json.JSONDecodeError):
            logger.warning("Skipped a damaged line in %s", path.name)
