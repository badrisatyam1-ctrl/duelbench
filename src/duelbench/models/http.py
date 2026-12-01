"""Shared HTTP plumbing for API-based models."""

from __future__ import annotations

import json
import os

import httpx

from .base import ModelError


def client(timeout: float, concurrency: int) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout, connect=30.0),
        limits=httpx.Limits(max_connections=max(4, concurrency * 2), max_keepalive_connections=max(2, concurrency)),
        follow_redirects=True,
    )


def env_key(options: dict, default_env: str | None) -> str | None:
    if options.get("api_key"):
        return str(options["api_key"])
    name = options.get("api_key_env") or default_env
    return os.environ.get(name) if name else None


def error_message(r: httpx.Response) -> str:
    try:
        data = r.json()
    except (json.JSONDecodeError, ValueError):
        return r.text[:600]
    if isinstance(data, dict):
        err = data.get("error", data)
        if isinstance(err, dict):
            return str(err.get("message") or err)[:600]
        return str(err)[:600]
    return str(data)[:600]


def check(r: httpx.Response, label: str) -> None:
    if r.status_code < 400:
        return
    msg = error_message(r)
    code = r.status_code
    if code in (408, 409, 425, 429) or code >= 500:
        err = ModelError(f"{label}: HTTP {code}: {msg}", retryable=True)
        ra = r.headers.get("retry-after")
        try:
            err.retry_after = float(ra) if ra else None  # type: ignore[attr-defined]
        except ValueError:
            err.retry_after = None  # type: ignore[attr-defined]
        raise err
    if code in (401, 403):
        raise ModelError(f"{label}: access refused (HTTP {code}): {msg}. Check the API key.", fatal=True)
    if code == 404:
        raise ModelError(f"{label}: not found (HTTP 404): {msg}", fatal=True)
    err = ModelError(f"{label}: HTTP {code}: {msg}")
    err.status = code  # type: ignore[attr-defined]
    err.body = msg  # type: ignore[attr-defined]
    raise err


async def post_json(http: httpx.AsyncClient, url: str, body: dict, headers: dict, label: str) -> dict:
    try:
        r = await http.post(url, json=body, headers=headers)
    except httpx.TimeoutException as e:
        raise ModelError(f"{label}: timeout ({type(e).__name__})", retryable=True) from e
    except httpx.TransportError as e:
        raise ModelError(f"{label}: connection error: {e}", retryable=True) from e
    check(r, label)
    try:
        return r.json()
    except (json.JSONDecodeError, ValueError) as e:
        raise ModelError(f"{label}: invalid JSON response: {r.text[:300]}", retryable=True) from e
