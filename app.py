import json
import logging
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from wsgiref.simple_server import WSGIRequestHandler, make_server

from prometheus_client import make_wsgi_app
from prometheus_client.exposition import ThreadingWSGIServer

import pricing
from config import load_config, state_file_for
from metrics import load_state, record_usage, restore_state, save_state, set_source
from watcher import AgyCollector, CcusageCollector, CodexCollector, DshCollector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("token-stats")

# How often an idle server wakes to check for shutdown(), not how fast it answers:
# requests wake it immediately. Nothing calls shutdown(), since these servers run
# on daemon threads that end with the process, so the default twice-a-second
# wakeup would be wasted.
SERVER_IDLE_POLL_SECS = 3600


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"ok")
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


class _SilentWSGIRequestHandler(WSGIRequestHandler):
    def log_message(self, format, *args):
        pass


def _serve_in_background(server) -> threading.Thread:
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": SERVER_IDLE_POLL_SECS},
        daemon=True,
    )
    thread.start()
    return thread


def _start_metrics_server(port: int):
    """prometheus_client.start_http_server, which can't set the idle poll interval."""
    server = make_server(
        "0.0.0.0", port, make_wsgi_app(), ThreadingWSGIServer,
        handler_class=_SilentWSGIRequestHandler,
    )
    _serve_in_background(server)
    return server


def _persist_all(collectors: list, counter_state_file: str) -> None:
    """Flush both state files, dedup cursors before the counter snapshot.

    The restart merge assumes collector offsets are written before the counter
    snapshot, and the two must be written together so a crash leaves them at the
    same point in time (a stale cursor with a fresh counter double-counts the
    gap on the next start).
    """
    for collector in collectors:
        collector.flush_state()
    if counter_state_file:
        save_state(counter_state_file)


def _initial_scan(collector, label: str) -> None:
    """Run a collector's startup scan; if it fails, the poll loop retries it."""
    logger.info("Scanning %s history...", label)
    try:
        collector.scan_history()
    except Exception:
        logger.exception("%s scan failed; retrying next poll", label)
    else:
        logger.info("%s scan complete", label)


def poll_loop(collectors: list, interval: int, persist_interval: int,
              counter_state_file: str, next_persist: float | None = None):
    """Scan every `interval` so metrics stay fresh, but flush to disk only every
    `persist_interval`. Persisting less often keeps fsync off the frequent poll
    path; a crash then re-emits at most one persist_interval of usage on restart,
    which is idempotent because the cursor and counter snapshot advance together.
    """
    now = time.monotonic()
    if next_persist is None:
        next_persist = now + persist_interval
    for collector in collectors:
        # One collector's failure must not end this timer chain, which would
        # stop every collector updating until a restart.
        try:
            collector.check_updates()
        except Exception:
            logger.exception("%s update failed; retrying next poll", type(collector).__name__)
    if now >= next_persist:
        _persist_all(collectors, counter_state_file)
        next_persist = now + persist_interval
    timer = threading.Timer(
        interval, poll_loop,
        args=[collectors, interval, persist_interval, counter_state_file, next_persist],
    )
    timer.daemon = True
    timer.start()


def reload_pricing_loop(collectors: list, config: dict):
    """Periodically reload pricing so a long-running container picks up new or
    repriced models without a restart.

    The rates table is otherwise loaded once at startup and frozen for the
    process lifetime. load_pricing is TTL-gated internally, so the upstream
    refetch still happens at most once per pricing_ttl_secs; this loop re-runs
    it on that cadence and swaps the refreshed table into each collector.
    """
    interval = config["pricing_ttl_secs"]
    try:
        rates = pricing.load_pricing(
            override_path=config["pricing_override"],
            cache_path=config["pricing_cache"],
            ttl=interval,
        )
        if rates:
            for collector in collectors:
                collector.pricing_rates = rates
            logger.info("Reloaded pricing for %d models", len(rates))
    except Exception as e:
        logger.warning("Pricing reload failed: %s", e)
    timer = threading.Timer(interval, reload_pricing_loop, args=[collectors, config])
    timer.daemon = True
    timer.start()


def _install_shutdown_handlers(counter_state_file: str, collectors: list) -> None:
    """Flush all persisted state on SIGTERM/SIGINT.

    Both the collector dedup cursors and the counter snapshot are written, in
    that order, so the two files stay consistent (the restart merge assumes
    collector offsets precede the counter snapshot). Flushing the cursors too
    matters once the poll interval is long: a fresh counter snapshot paired with
    a stale cursor would make the next start re-emit and double-count the gap.
    SIGKILL cannot be intercepted; on SIGKILL the snapshot is at most one
    poll-cycle stale, which is the unavoidable bound.
    """
    def _handler(signum, _frame):
        logger.info("Received signal %d, flushing state", signum)
        try:
            _persist_all(collectors, counter_state_file)
        finally:
            sys.exit(0)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def _bootstrap_from_last_totals(last_totals_files: list[str], source: str) -> dict:
    """Rebuild a counter/daily snapshot from existing per-collector last_totals.

    Used on first deploy of the persisted-counter fix when no counter snapshot
    file exists yet. Without this, the first restart after the upgrade still
    shows zero historic tokens/cost; with it, we recover from the collector
    last_totals snapshot.
    """
    cumulative: dict[tuple, dict[str, float]] = {}
    daily: dict[tuple, dict[str, float]] = {}
    field_map = {
        "input": "input_tokens",
        "output": "output_tokens",
        "cache_creation": "cache_creation_tokens",
        "cache_read": "cache_read_tokens",
        "cost": "cost_usd",
    }
    for path in last_totals_files:
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            continue
        for key_str, values in data.get("last_totals", {}).items():
            parts = tuple(key_str.split("\x00"))
            # agy and dsh keys add a conversation id, summed away here.
            if len(parts) not in (4, 5):
                continue
            agent, project, model, date_str = parts[:4]
            cum_key = (source, agent, project, model)
            cum = cumulative.setdefault(cum_key, {f: 0.0 for f in field_map})
            d_key = (source, agent, project, model, date_str)
            d = daily.setdefault(d_key, {f: 0.0 for f in field_map})
            for short, long in field_map.items():
                v = float(values.get(long, 0) or 0)
                cum[short] += v
                d[short] += v
    return {
        "schema_version": 1,
        "cumulative": [{"key": list(k), "values": v} for k, v in cumulative.items()],
        "daily": [{"key": list(k), "values": v} for k, v in daily.items()],
    }


def _merge_state_with_bootstrap(state: dict, bootstrap: dict) -> dict:
    """Keep restored counters at least as high as collector last_totals.

    Collector offsets are written before the metrics counter snapshot. If the
    process dies between those writes, the next startup can recover by taking
    the max of the saved counter snapshot and the collector totals.

    Only tokens can show that usage was lost. A cc offset holds ccusage's own
    cost while the counters use the shared pricing map, so the two differ with
    nothing lost, and flooring on cost alone would add phantom spend on restart.
    """
    merged = {"schema_version": 1, "cumulative": [], "daily": []}
    for section in ("cumulative", "daily"):
        rows: dict[tuple, dict[str, float]] = {}
        for entry in state.get(section, []):
            key = tuple(entry.get("key", []))
            if not key:
                continue
            rows[key] = {
                field: float(value or 0)
                for field, value in entry.get("values", {}).items()
            }

        for entry in bootstrap.get(section, []):
            key = tuple(entry.get("key", []))
            if not key:
                continue
            row = rows.setdefault(key, {})
            values = entry.get("values", {})
            lost_usage = any(
                float(values.get(field, 0) or 0) > float(row.get(field, 0) or 0)
                for field in ("input", "output", "cache_creation", "cache_read")
            )
            for field, value in values.items():
                if field != "cost" or lost_usage:
                    row[field] = max(float(row.get(field, 0) or 0), float(value or 0))

        merged[section] = [
            {"key": list(key), "values": values}
            for key, values in rows.items()
        ]
    return merged


def main():
    config = load_config()
    logger.info("Config: %s", config)

    set_source(config["source"])

    cc_state = state_file_for(config["state_file"], "ccusage")
    codex_state = state_file_for(config["state_file"], "codex")
    agy_state = state_file_for(config["state_file"], "agy")
    dsh_state = state_file_for(config["state_file"], "dsh")
    counter_state_file = state_file_for(config["state_file"], "counters")

    if counter_state_file:
        last_totals_files = [p for p in (cc_state, codex_state, agy_state, dsh_state) if p]
        state = load_state(counter_state_file)
        bootstrap = _bootstrap_from_last_totals(last_totals_files, config["source"])
        if state:
            state = _merge_state_with_bootstrap(state, bootstrap)
            restore_state(state)
            logger.info("Restored counter state from %s", counter_state_file)
        else:
            if bootstrap["cumulative"] or bootstrap["daily"]:
                restore_state(bootstrap)
                logger.info("Bootstrapped counter state from last_totals files")

    pricing_rates = pricing.load_pricing(
        override_path=config["pricing_override"],
        cache_path=config["pricing_cache"],
        ttl=config["pricing_ttl_secs"],
    )
    logger.info("Loaded pricing for %d models", len(pricing_rates))

    collectors = []

    if config["claude_dirs"]:
        cc_collector = CcusageCollector(
            claude_dirs=config["claude_dirs"],
            days_back=config["days_back"],
            on_record=record_usage,
            state_file=cc_state,
            timezone_name=config["timezone"],
            pricing_rates=pricing_rates,
        )
        _initial_scan(cc_collector, "Claude Code")
        collectors.append(cc_collector)

    if config["codex_dirs"]:
        codex_collector = CodexCollector(
            codex_dirs=config["codex_dirs"],
            days_back=config["days_back"],
            on_record=record_usage,
            state_file=codex_state,
            timezone_name=config["timezone"],
            pricing_rates=pricing_rates,
        )
        _initial_scan(codex_collector, "Codex")
        collectors.append(codex_collector)

    if config["agy_dirs"]:
        agy_collector = AgyCollector(
            agy_dirs=config["agy_dirs"],
            days_back=config["days_back"],
            on_record=record_usage,
            state_file=agy_state,
            timezone_name=config["timezone"],
            pricing_rates=pricing_rates,
        )
        _initial_scan(agy_collector, "Antigravity CLI")
        collectors.append(agy_collector)

    if config["dsh_dirs"]:
        dsh_collector = DshCollector(
            dsh_dirs=config["dsh_dirs"],
            days_back=config["days_back"],
            on_record=record_usage,
            state_file=dsh_state,
            timezone_name=config["timezone"],
            pricing_rates=pricing_rates,
        )
        _initial_scan(dsh_collector, "DeepSeek Harness")
        collectors.append(dsh_collector)

    if counter_state_file:
        save_state(counter_state_file)

    _start_metrics_server(config["listen_port"])
    logger.info("Prometheus metrics on :%d/metrics", config["listen_port"])

    health_port = config["listen_port"] + 1
    _serve_in_background(HTTPServer(("", health_port), HealthHandler))
    logger.info("Health endpoint on :%d/health", health_port)

    _install_shutdown_handlers(counter_state_file, collectors)

    pricing_timer = threading.Timer(
        config["pricing_ttl_secs"], reload_pricing_loop, args=[collectors, config]
    )
    pricing_timer.daemon = True
    pricing_timer.start()
    logger.info("Reloading pricing every %ds", config["pricing_ttl_secs"])

    logger.info(
        "Watching for updates every %ds, persisting every %ds",
        config["watch_interval"], config["persist_interval"],
    )
    poll_loop(
        collectors, config["watch_interval"], config["persist_interval"], counter_state_file
    )

    threading.Event().wait()


if __name__ == "__main__":
    main()
