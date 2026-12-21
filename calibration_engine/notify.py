"""
calibration_engine/notify.py
Optional outbound webhook for operational events (circuit-breaker HALT,
new resolutions).

Set BLACK_ENTROPY_WEBHOOK to any endpoint that accepts a JSON POST
(ntfy.sh, a Slack incoming webhook, a custom receiver). Unset, every call
is a silent no-op. Delivery is fire-and-forget: a failed or missing
webhook must never break the pipeline, so errors are logged and swallowed.
"""
from __future__ import annotations
import logging
import os
from datetime import datetime, timezone

log = logging.getLogger(__name__)


def notify(title: str, message: str) -> bool:
    """POST {title, message, ts} to BLACK_ENTROPY_WEBHOOK. True on 2xx."""
    url = os.environ.get("BLACK_ENTROPY_WEBHOOK", "")
    if not url:
        return False
    try:
        import requests
        r = requests.post(url, json={
            "title":   title,
            "message": message,
            "ts":      datetime.now(timezone.utc).isoformat(),
        }, timeout=5)
        return 200 <= r.status_code < 300
    except Exception as e:
        log.warning(f"webhook notify failed: {e}")
        return False
