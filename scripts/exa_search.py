# SPDX-License-Identifier: Apache-2.0
"""Opt-in web retrieval for the Evidence experiment. Never fetch result URLs."""

import hashlib
import http.client
import json
import os
from urllib.parse import urlsplit

RESULTS = 5
MAX_RESPONSE = 512 * 1024


def excerpts(data):
    rows = data.get("results") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise TypeError("invalid Exa results")
    hits = []
    for row in rows[:RESULTS]:
        if not isinstance(row, dict):
            continue
        url, parts = row.get("url"), row.get("highlights")
        if not isinstance(url, str) or not isinstance(parts, list):
            continue
        if len(url) > 2048 or not url.isprintable() or " " in url or "\\" in url:
            continue
        try:
            link = urlsplit(url)
            if (
                link.scheme not in {"http", "https"}
                or not link.hostname
                or link.username is not None
            ):
                continue
        except ValueError:
            continue
        for number, part in enumerate(parts[:4]):
            if not isinstance(part, str) or not part.strip() or len(part) > 8192:
                continue
            if "\x00" in part:
                continue
            source = {
                "url": url,
                "highlight": number,
                "highlight_sha256": hashlib.sha256(part.encode()).hexdigest(),
            }
            # Do not combine disconnected highlights or lines into one quote.
            start = 0
            for line in part.splitlines(keepends=True):
                text = line.rstrip()
                if text.strip():
                    hits.append({"source": source, "text": text, "start": start})
                start += len(line.encode())
    return hits


def search(question):
    key = os.environ.get("EXA_API_KEY", "").strip()
    if not key:
        raise ValueError("set EXA_API_KEY for --exa")
    if not question.strip() or len(question) > 512:
        raise ValueError("use a question of 1 to 512 characters")
    body = json.dumps(
        {
            "query": question,
            "type": "auto",
            "numResults": RESULTS,
            "contents": {"highlights": True},
        }
    )
    conn = http.client.HTTPSConnection("api.exa.ai", timeout=15)
    try:
        conn.request(
            "POST", "/search", body, {"Content-Type": "application/json", "x-api-key": key}
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Exa search failed (HTTP {response.status})")
        raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise RuntimeError("Exa response too large")
        return excerpts(json.loads(raw))
    except (TypeError, ValueError, RecursionError, OSError, http.client.HTTPException):
        # Never echo request headers, query text or provider diagnostics.
        raise RuntimeError("Exa search failed or returned invalid data") from None
    finally:
        conn.close()
