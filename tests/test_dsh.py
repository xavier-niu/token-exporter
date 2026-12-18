"""DSH session format, token-meter and collector persistence contracts."""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest
import zstandard

import app
import dsh
import watcher
from config import load_config
from watcher import DshCollector

NOW = datetime(2026, 12, 10, 2, tzinfo=timezone.utc)
MS = int(NOW.timestamp() * 1000)
MODEL = "deepseek-v4-flash"
USAGE = dict(inputTokens=10, outputTokens=5, cacheReadTokens=20, cacheWriteTokens=2, reasoningTokens=3)
RATES = {"deepseek/" + MODEL: dict(input=1, output=2, cached=0.1, cache_creation=3)}


@pytest.fixture(autouse=True)
def freeze(monkeypatch):
    monkeypatch.setattr(watcher, "_utcnow", lambda: NOW)


def collector(home, records, **kwargs):
    return DshCollector([str(home)], pricing_rates=RATES,
                        on_record=lambda agent, rec: records.append((agent, rec)), **kwargs)


def test_config(monkeypatch):
    monkeypatch.delenv("DSH_HOME", raising=False)
    monkeypatch.delenv("DSH_CONFIG_DIR", raising=False)
    assert load_config()["dsh_dirs"] == [os.path.expanduser("~/.dsh")]
    monkeypatch.setenv("DSH_HOME", "/custom")
    assert load_config()["dsh_dirs"] == ["/custom"]
    monkeypatch.setenv("DSH_CONFIG_DIR", " /a, ,/b ")
    assert load_config()["dsh_dirs"] == ["/a", "/b"]
    monkeypatch.setenv("DSH_CONFIG_DIR", "")
    assert load_config()["dsh_dirs"] == []


def event(kind, seq, **data):
    return dict(type=kind, seq=seq, time=MS, data=data)


def message(seq, usage=USAGE, model=MODEL):
    return event("assistant/message", seq, turn=1, step=seq, usage=usage,
                 message={"source": {"model": model, "provider": "deepseek"}})


def chunk(seq, step=1):
    return event("assistant/chunk", seq, turn=1, step=step, chunk={"type": "usage", "usage": USAGE})


def write_log(home, events, filename="session.v4.jsonl", session="demo", **meta):
    path = home / "sessions" / "--project--" / session / filename
    path.parent.mkdir(exist_ok=True, parents=True)
    header = dict(type="session", id=session, cwd="/work/my-repo.v2", createdAt=MS, **meta)
    rows = [(json.dumps(row) + "\n").encode() for row in [header, *events]]
    if filename.endswith(".zstd"):
        rows = [zstandard.ZstdCompressor(write_checksum=True).compress(row) for row in rows]
    path.write_bytes(b"".join(rows))
    return path


def test_zstd_multiple_frames_migration_restart_and_cost(tmp_path, monkeypatch):
    records = []
    state = str(tmp_path / "state-dsh.json")
    write_log(tmp_path, [message(1, {"inputTokens": 999})], "session.v3.jsonl")
    path = write_log(tmp_path, [chunk(0), message(1)], "session.v4.jsonl.zstd")
    scan = collector(tmp_path, records, state_file=state, timezone_name="America/Los_Angeles")
    scan.scan_history()
    assert records == [("dsh", dict(
        timestamp=datetime(2026, 12, 9), model=MODEL, project="my-repo.v2",
        input_tokens=10, output_tokens=5, cache_creation_tokens=2, cache_read_tokens=20,
        cost_usd=pytest.approx(28e-6),
    ))]
    with monkeypatch.context() as patch:
        patch.setattr(dsh, "read_log", lambda *a: pytest.fail("reopened unchanged log"))
        scan.check_updates()
    assert app._bootstrap_from_last_totals([state], "demo")["cumulative"][0]["values"]["input"] == 10
    scan = collector(tmp_path, records, state_file=state, timezone_name="America/Los_Angeles")
    scan.scan_history()
    assert len(records) == 1
    with path.open("ab") as f:
        f.write(zstandard.compress((json.dumps(message(2)) + "\n").encode()))
    scan.check_updates()
    assert records == records[:1] * 2


@pytest.mark.parametrize("plain_first", [False, True])
def test_tied_encodings_and_malformed_tail(tmp_path, monkeypatch, plain_first):
    compressed = write_log(tmp_path, [message(1), message(2)], "session.v4.jsonl.zstd")
    path = write_log(tmp_path, [message(1), dict(message(2), time=1), dict(message(3), time="bad")])
    with path.open("ab") as f:
        f.write(b'{"partial":')
    paths = [path, compressed] if plain_first else [compressed, path]
    monkeypatch.setattr(type(path), "glob", lambda self, pattern: iter(paths))
    records = []
    collector(tmp_path, records).scan_history()
    assert len(records) == 1 and records[0][1]["input_tokens"] == 10


def test_attempt_replacement_then_retry_and_compaction(tmp_path):
    stream = [{"type": "chunk", "chunk": {"type": "usage", "usage": usage}}
              for usage in [{"inputTokens": 999}, USAGE]]
    write_log(tmp_path, [
        event("request/header", 0, header={"config": {"model": MODEL}}),
        event("assistant/attempt", 1, turn=1, step=1, stream=stream),
        event("llm/retry-started", 2, turn=1, step=1),
        event("assistant/attempt", 3, turn=1, step=1, stream=stream),
        dict(message(1, {"inputTokens": 7}), seq=4),
        event("compaction/summary", 5, model="summary", usage={"inputTokens": 4}),
    ])
    records = []
    collector(tmp_path, records).scan_history()
    assert {r["model"]: r["input_tokens"] for _, r in records} == {MODEL: 17, "summary": 4}


@pytest.mark.parametrize("meta", [{"seedLength": 4}, {"seedLength": 4, "isSeeded": True}, {"isSeeded": True}])
def test_forks_keep_inherited_model_but_skip_copied_usage(tmp_path, meta):
    write_log(tmp_path, [
        event("model/selection", 0, model=MODEL),
        event("session/end-seed", 1, inherited=True),
        message(2),
        event("session/end-seed", 3, inherited=True),
        chunk(4),
    ], **meta)
    records = []
    collector(tmp_path, records).scan_history()
    assert len(records) == 1
    assert records[0][1]["model"] == MODEL
    assert records[0][1]["cost_usd"] == pytest.approx(28e-6)


def database(home):
    path = home / "sessions" / ".segments" / "sessions.sqlite"
    path.parent.mkdir(exist_ok=True, parents=True)
    conn = sqlite3.connect(path)
    # Project only the columns consumed by the reader. Allow nulls here
    # to exercise defensive handling beyond the upstream NOT NULL schema.
    conn.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE sessions(session_id TEXT, cwd TEXT, inherited_count INTEGER);
        CREATE TABLE session_events(session_id TEXT, segment_id INTEGER, seq INTEGER,
                                    type TEXT, time INTEGER, codec INTEGER, data);
        CREATE VIEW session_summary AS
            SELECT session_id, cwd, inherited_count, count(*) event_count, max(time) last_event_time
            FROM sessions JOIN session_events USING(session_id) GROUP BY session_id;
        CREATE TABLE llm_calls(segment_id INTEGER, seq INTEGER, model TEXT, turn INTEGER, step INTEGER,
                               input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER,
                               cache_write_tokens INTEGER);
        INSERT INTO sessions VALUES ('demo', '/work/my-repo.v2', 2), ('other', '/work/test', NULL),
                                    ('old', '/old', 0);
    """)
    return conn


def insert(conn, session, row, codec=0):
    data = json.dumps(row["data"])
    conn.execute("INSERT INTO session_events VALUES (?, 1, ?, ?, ?, ?, ?)", (
        session, row["seq"], row["type"], row["time"], codec,
        zstandard.compress(data.encode()) if codec else data,
    ))


def test_live_sqlite_import_forks_cache_and_cutoff(tmp_path, monkeypatch):
    records = []
    scan = collector(tmp_path, records)
    write_log(tmp_path, [message(1)])
    scan.scan_history()
    records.clear()
    monkeypatch.setattr(watcher, "_copy_sqlite_files", lambda *a: pytest.fail("copied live WAL"))
    with closing(database(tmp_path)) as conn:
        insert(conn, "demo", event("request/header", 0, header={"config": {"model": MODEL}}))
        insert(conn, "demo", message(1))
        insert(conn, "demo", chunk(2), codec=1)
        insert(conn, "demo", chunk(3, step=2))
        insert(conn, "other", message(4))
        conn.execute("INSERT INTO llm_calls VALUES (1, 4, NULL, 1, 4, 7, 3, 1, 2)")
        insert(conn, "old", dict(message(5), time=1))
        conn.commit()
        seen = []
        original = dsh._sqlite_events

        def track(rows):
            seen.append(1)
            yield from original(rows)

        monkeypatch.setattr(dsh, "_sqlite_events", track)
        scan.check_updates()
        assert len(seen) == 2
        assert [(r["project"], r["model"], r["input_tokens"]) for _, r in records] == [
            ("my-repo.v2", MODEL, 10), ("test", MODEL, 7),
        ]
        assert records[1][1]["cost_usd"] == pytest.approx(19.1e-6)
        records.clear()
        insert(conn, "demo", message(6))
        conn.execute("INSERT INTO llm_calls VALUES (1, 6, ?, 1, 6, 12, 1, 0, 0)", (MODEL,))
        conn.commit()
        scan.check_updates()
        assert len(seen) == 3
        assert len(records) == 1 and records[0][1]["input_tokens"] == 12
    # Closed WAL database must stay free of sidecars on a fresh scan.
    records.clear()
    collector(tmp_path, records).scan_history()
    assert sum(r["input_tokens"] for _, r in records) == 39
    assert not list((tmp_path / "sessions/.segments").glob("sessions.sqlite-*"))


def test_sqlite_missing_model_and_unreadable_event_keep_call_counts(tmp_path):
    with closing(database(tmp_path)) as conn:
        conn.execute("INSERT INTO session_events VALUES ('other', 1, 0, 'assistant/message', ?, 0, ?)",
                     (MS, "invalid JSON"))
        conn.execute("INSERT INTO llm_calls VALUES (1, 0, NULL, 1, 1, 42, 3, 0, 0)")
        conn.commit()
    records = []
    collector(tmp_path, records).scan_history()
    assert [(r["model"], r["input_tokens"]) for _, r in records] == [("unknown", 42)]
