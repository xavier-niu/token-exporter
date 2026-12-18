"""DeepSeek Harness session readers. Only usage aggregates leave this module."""

import io
import json
import logging
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import zstandard

from projects import project_from_cwd

logger = logging.getLogger("token-stats")
_LOG = re.compile(r"session(?:\.v([1-9][0-9]*))?\.jsonl(?:\.zstd)?")


def session_logs(root: Path):
    """DSH keeps older generations beside the current one after migrating."""
    latest = {}
    for path in root.glob("*/*/session*.jsonl*"):
        match = _LOG.fullmatch(path.name)
        if match and path.is_file():
            # Prefer plain text when both encodings exist for one generation.
            rank = (int(match[1] or 0), path.suffix == ".jsonl")
            if path.parent not in latest or rank > latest[path.parent][0]:
                latest[path.parent] = (rank, path)
    return (path for _, path in latest.values())


def _obj(value):
    return value if isinstance(value, dict) else {}


def _label(value):
    return value if isinstance(value, str) and "\0" not in value else ""


def _count(value):
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else 0


def _usage(data):
    if isinstance(data.get("usage"), dict):
        return data["usage"]
    # Older logs store individual chunks. Current messages and attempts
    # embed the whole stream, where only the last usage sample applies.
    stream = data.get("stream")
    for item in reversed(stream if isinstance(stream, list) else [data]):
        chunk = _obj(_obj(item).get("chunk"))
        if chunk.get("type") == "usage":
            return _obj(chunk.get("usage"))
    return {}


def _totals(events, since: str, tz: ZoneInfo, seeded=False):
    """Fold one ordered session into daily model totals, following DSH token-meter."""
    totals = {}
    model = ""
    pending = None

    def add(sample):
        _, day, name, counts = sample
        if day < since:
            return
        bucket = totals.setdefault(day, {}).setdefault(name, {})
        for field, count in counts.items():
            bucket[field] = bucket.get(field, 0) + count

    for kind, time_ms, data in events:
        if kind == "session/end-seed" and data.get("inherited") is True:
            # A fork of a fork can contain several markers. Only the suffix
            # after the last one belongs to this session.
            totals.clear()
            pending = None
            seeded = False
            continue
        if kind == "request/header":
            model = _label(_obj(_obj(data.get("header")).get("config")).get("model")) or model
            continue
        if kind == "model/selection":
            model = _label(data.get("model")) or model
            continue

        key = (data.get("turn"), data.get("step"))
        if kind == "llm/retry-started":
            if pending and pending[0] == key:
                add(pending)
                pending = None
            continue
        if kind not in ("assistant/message", "assistant/attempt", "assistant/chunk", "compaction/summary"):
            continue
        usage = _usage(data)
        if not usage or type(time_ms) is not int:
            continue
        try:
            day = datetime.fromtimestamp(time_ms / 1000, tz).date().isoformat()
        except (OSError, OverflowError, ValueError):
            continue
        source = _obj(_obj(data.get("message")).get("source"))
        name = _label(source.get("model")) or _label(data.get("model")) or model or "unknown"
        counts = {
            "inputTokens": _count(usage.get("inputTokens")),
            "outputTokens": _count(usage.get("outputTokens")),
            "cacheReadTokens": _count(usage.get("cacheReadTokens")),
            "cacheCreationTokens": _count(usage.get("cacheWriteTokens")),
        }
        if not any(counts.values()):
            continue
        if kind == "compaction/summary" or not all(type(i) is int for i in key):
            add((None, day, name, counts))
            continue
        if pending:
            if pending[0] == key:
                # Keep the day stable if a streamed response spans midnight.
                day = pending[1]
            else:
                add(pending)
        pending = (key, day, name, counts)
    if pending:
        add(pending)
    return {} if seeded else totals


def _log_events(lines, seed_length):
    for line in lines:
        try:
            event = _obj(json.loads(line))
        except (ValueError, RecursionError):
            continue  # Includes a partially written final line.
        if (event.get("type") in ("request/header", "model/selection")
                or _count(event.get("seq")) >= seed_length):
            yield event.get("type"), event.get("time"), _obj(event.get("data"))


def read_log(path: Path, since: str, tz: ZoneInfo) -> dict | None:
    try:
        with path.open("rb") as raw:
            # Each flush appends a new Zstandard frame.
            stream = zstandard.open(raw, "rb") if path.suffix == ".zstd" else raw
            with io.BufferedReader(stream) as lines:
                header = _obj(json.loads(lines.readline()))
                session = _label(header.get("id"))
                if header.get("type") != "session" or not session:
                    return {}
                project = project_from_cwd(_label(header.get("cwd")))
                # Legacy headers specify a numeric cut. Modern forks instead
                # require the last tagged end-seed marker in the log.
                cut = header.get("seedLength")
                events = _log_events(lines, _count(cut))
                needs_marker = header.get("isSeeded") is True and type(cut) is not int
                totals = _totals(events, since, tz, needs_marker)
                return {(session, project): totals} if totals else {}
    except (OSError, ValueError, RecursionError, zstandard.ZstdError) as exc:
        logger.warning("Cannot read DSH log %s: %s", path, exc)
        return None


# Use DSH's derived calls where available (including archived sessions).
# Attempts and messages with usage only in the stream require the event body.
# The inherited prefix appears in each fork's view and must be excluded.
_SQL = """
SELECT e.type, e.time, e.codec, CASE WHEN c.model IS NULL THEN e.data END, c.seq,
       c.model, c.turn, c.step, c.input_tokens, c.output_tokens,
       c.cache_read_tokens, c.cache_write_tokens
FROM session_events e
LEFT JOIN llm_calls c ON c.segment_id = e.segment_id AND c.seq = e.seq
WHERE e.session_id = ?
  AND (e.type IN ('request/header', 'model/selection')
       OR (e.seq >= ? AND e.time >= ?
           AND e.type IN ('assistant/message', 'assistant/attempt', 'assistant/chunk',
                          'compaction/summary', 'llm/retry-started')))
ORDER BY e.seq
"""


def _sqlite_events(rows):
    for kind, time_ms, codec, body, seq, model, turn, step, inp, out, read, write in rows:
        data = {}
        if body is not None and codec in (0, 1):
            try:
                if codec == 1:
                    body = zstandard.ZstdDecompressor().decompress(body, max_output_size=64 << 20)
                data = _obj(json.loads(body))
            except (ValueError, TypeError, RecursionError, zstandard.ZstdError):
                pass  # A derived call can still supply the counts.
        if seq is not None:
            # Keep the message source for model lookup if the derived row
            # lacks a model. Its counts remain authoritative either way.
            data.update(model=model or data.get("model"), turn=turn, step=step, usage={
                "inputTokens": inp, "outputTokens": out,
                "cacheReadTokens": read, "cacheWriteTokens": write,
            })
        if not data:
            continue
        yield kind, time_ms, data


def read_sqlite(conn: sqlite3.Connection, since: str, tz: ZoneInfo, cache: dict) -> dict:
    """Revisit only changed sessions in DSH's append-only event store."""
    # Keep a day of overlap for usage samples that straddle local midnight.
    start = datetime.fromisoformat(since).replace(tzinfo=tz) - timedelta(days=1)
    cutoff = int(start.timestamp() * 1000)
    sessions = conn.execute("""
        SELECT session_id, cwd, coalesce(inherited_count, 0), event_count, last_event_time
        FROM session_summary WHERE last_event_time >= ?
    """, (cutoff,))
    result = {}
    updated = {}
    for session, cwd, cut, count, last in sessions:
        if not _label(session):
            continue
        signature = (since, cut, count, last)
        previous = cache.get(session)
        if previous and previous[0] == signature:
            totals = previous[1]
        else:
            rows = conn.execute(_SQL, (session, cut, cutoff))
            totals = _totals(_sqlite_events(rows), since, tz)
        updated[session] = (signature, totals)
        if totals:
            result[session, project_from_cwd(_label(cwd))] = totals
    cache.clear()
    cache.update(updated)
    return result
