"""
Last-resort retrieval from Anna's Archive through a local swarmholler
checkout (https://github.com/emberian/swarmholler — it has no license, so
it runs as an external tool and none of its code is copied here).

search() feeds the /ask model's search_archive tool from swarmholler's
local metadata index. The model is never told what the archive is: the
LLM endpoint sees only "an external archive", because the system prompt
and tool results would otherwise disclose the user's choice of source to
whoever runs the endpoint. fetch() pulls one book out of its torrent with
aria2 (downloading only that file's pieces) and checks it against the
catalog MD5. Fetch jobs survive restarts in a JSON file next to
user_lang.json; bot.py's worker delivers each book when it arrives.

The queue file is only ever read and written from the application's
event loop (run_ask enqueues, the worker takes and finishes jobs), so it
needs no locking.

ATor's public-domain tracker scrape (github.com/Project-ELYX/ATor) adds
live seeder counts per torrent: the archive's own seeder servers went
dark in Dec 2026, so a hit can outlive every seed of its torrent, and a
dead swarm now fails at once instead of burning the transfer timeout.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

import inpx_common

import i18n

logger = logging.getLogger(__name__)

# Set by bot.load_config from bot.conf's [annas] section; None = off.
SWARMHOLLER_DIR: str | None = None
# One BitTorrent transfer may not outlive this (passed to swarmholler).
TRANSFER_TIMEOUT_SECONDS = 600
# The model sees at most this many archive results per query.
RESULTS_PER_QUERY = 25
# Queue caps: one user may not fill the queue, and nobody may either.
MAX_JOBS = 20
MAX_JOBS_PER_USER = 5

JOBS_PATH = os.path.join(os.path.dirname(i18n.USER_LANG_PATH), "aa_jobs.json")
DOWNLOADS = os.path.join(os.path.dirname(i18n.USER_LANG_PATH), "aa-downloads")
# A fetch killed mid-transfer (a deploy's restart, a crash) leaves its
# partial file behind; a retried job re-downloads, so anything older
# than this is garbage. Removed once, at worker start.
DOWNLOADS_MAX_AGE = 3 * 86400

# Where the seeder scrape lives (refreshed by its authors every 2h) and
# where its compacted btih → seeders form is cached locally.
HEALTH_URL = ("https://raw.githubusercontent.com/Project-ELYX/ATor/"
              "data/swarm_triage.json")
HEALTH_PATH = os.path.join(os.path.dirname(JOBS_PATH), "aa_swarm_health.json")
HEALTH_MAX_AGE = 6 * 3600  # seconds; the scrape updates every 2h
_HEALTH: dict[str, int] | None = None

_MD5_RE = re.compile(r"[0-9a-f]{32}")


def _python() -> str:
    # The checkout's venv (has orjson); the plain launcher needs a python
    # with it, so fall back to it only if the venv is gone.
    venv = os.path.join(SWARMHOLLER_DIR or "", ".venv", "bin", "python")
    return venv if os.path.isfile(venv) else (sys.executable or "python3")


def _run_swarmholler(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    # Own process group, like the ebook-convert and unrar runs: a tool
    # wedged past the timeout is killed whole, its aria2 child with it.
    p = subprocess.Popen(
        [_python(), "swarmholler", *args],
        cwd=SWARMHOLLER_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()  # reap what the killed group left in the pipes
        raise
    return subprocess.CompletedProcess(p.args, p.returncode, out, err)


def _health() -> dict[str, int]:
    """btih → live seeders from the local cache; this never downloads
    (only refresh_health(), called from the worker thread, fills it)."""
    global _HEALTH
    if _HEALTH is None:
        try:
            with open(HEALTH_PATH, encoding="utf-8") as f:
                loaded = json.load(f)
            _HEALTH = {str(k).lower(): v for k, v in loaded.items()
                       if isinstance(v, int)}
        except (OSError, ValueError, AttributeError):
            _HEALTH = {}
    return _HEALTH


def seeders(btih: str) -> int | None:
    """Live seeders of a torrent, or None when the scrape lacks it."""
    return _health().get((btih or "").lower())


def refresh_health() -> None:
    """Best-effort update of the seeder cache; failures keep the old one."""
    global _HEALTH
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=120) as r:
            rows = json.load(r)["rows"]
        health = {str(row["btih"]).lower(): int(row.get("live_seeders") or 0)
                  for row in rows if row.get("btih")}
        inpx_common.write_json_atomic(HEALTH_PATH, health)
        _HEALTH = health
    except Exception as e:  # a dead overlay must never break a fetch
        logger.warning("Swarm health refresh failed: %s", e)


def _refresh_if_stale() -> None:
    try:
        age = time.time() - os.path.getmtime(HEALTH_PATH)
    except OSError:
        age = HEALTH_MAX_AGE + 1
    if age > HEALTH_MAX_AGE:
        refresh_health()


def cleanup_downloads() -> None:
    """Delete leftover partial fetches older than DOWNLOADS_MAX_AGE.
    _aa_run_job removes a fetched file once its job ends; one that was
    killed before that (restart, crash) has no other remover. The same
    goes for the tool's abandoned .swarmholler-* work directories."""
    try:
        names = os.listdir(DOWNLOADS)
    except OSError:
        return
    cutoff = time.time() - DOWNLOADS_MAX_AGE
    for name in names:
        path = os.path.join(DOWNLOADS, name)
        try:
            if os.path.getmtime(path) < cutoff:
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
        except OSError:
            pass


def search(query: str) -> list[dict] | None:
    """
    Hits of swarmholler's local index, keeping only downloadable ones (a
    hit without a torrent mapping can never be fetched), deduplicated by
    MD5. The query keeps the bot's rules — words AND-ed, '-word' NOT,
    no field syntax — and is rewritten for swarmholler's whole-word FTS
    (stems get the prefix star, negatives filter the results here).
    None when swarmholler is off or could not answer.
    """
    if not SWARMHOLLER_DIR:
        return None
    positive, negative = inpx_common.tokenize_query(query)
    if not positive:
        return []
    starred = " ".join(w if w.endswith("*") else w + "*" for w in positive)
    try:
        proc = _run_swarmholler(
            ["--json", "-n", str(RESULTS_PER_QUERY), starred], 120
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("Archive search failed: %s", e)
        return None
    if proc.returncode != 0:
        logger.warning("Archive search rc=%s: %s", proc.returncode,
                       (proc.stderr or "").strip()[-300:])
        return None
    try:
        rows = json.loads(proc.stdout)
    except ValueError:
        logger.warning("Archive search printed no JSON")
        return None
    hits: list[dict] = []
    seen: set[str] = set()
    for row in rows if isinstance(rows, list) else []:
        md5 = row.get("md5") or ""
        if not _MD5_RE.fullmatch(md5) or not row.get("btih") or md5 in seen:
            continue
        # '-word' NOT, applied here: the engine has no negation, and a raw
        # '-word' token would silently become a positive requirement.
        text = f"{row.get('title') or ''} {row.get('author') or ''}".casefold()
        if any(n in text for n in negative):
            continue
        seen.add(md5)
        btih = str(row["btih"])[:40]
        hit = {
            "md5": md5,
            # A mapped result carries a download_id that --get wants instead.
            "source_id": str(row.get("download_id") or row.get("source_id") or ""),
            "title": str(row.get("title") or "")[:200],
            "author": str(row.get("author") or "")[:200],
            "year": str(row.get("year") or ""),
            "lang": str(row.get("lang") or ""),
            "ext": str(row.get("format") or ""),
            "btih": btih,
        }
        seeds = seeders(btih)
        if seeds is not None:
            hit["seeds"] = seeds
        hits.append(hit)
    return hits


def fetch(job: dict) -> str:
    """
    Download one queued book (blocking; the caller runs it in a worker
    thread). Returns the path swarmholler verified against the catalog
    MD5, or raises RuntimeError with a reason the user can read.
    """
    os.makedirs(DOWNLOADS, exist_ok=True)
    _refresh_if_stale()
    if seeders(job.get("btih") or "") == 0:
        # The scrape shows nobody seeding this torrent; a transfer would
        # only burn its whole timeout.
        raise RuntimeError("the torrent has no seeders left")
    try:
        proc = _run_swarmholler(
            ["--get", job["md5"], "--source-id", job["source_id"],
             "--output-dir", DOWNLOADS,
             "--timeout", str(TRANSFER_TIMEOUT_SECONDS)],
            TRANSFER_TIMEOUT_SECONDS + 120,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError("the transfer did not finish in time") from e
    except OSError as e:
        raise RuntimeError(f"could not run the fetch tool ({e})") from e
    # A book fetched before (also by an earlier, interrupted job) is a
    # success: swarmholler refuses to overwrite it and names the file.
    already = re.search(r"Already exists: (\S+)", proc.stderr or "")
    if already and os.path.isfile(already[1]):
        return already[1]
    if proc.returncode != 0:
        lines = [l for l in (proc.stderr or "").splitlines() if l.strip()]
        reason = (lines[-1] if lines else f"exit code {proc.returncode}")
        reason = reason.removeprefix("swarmholler: error: ").strip()
        if "timed out after" in reason:
            # argparse echoes the whole timed-out command; the user needs
            # the fact, not the argv dump.
            reason = "the transfer did not finish in time"
        raise RuntimeError(reason[-300:] or f"exit code {proc.returncode}")
    line = next((l for l in proc.stdout.splitlines() if l.startswith("Verified ")), "")
    path = line[len("Verified "):].strip()
    if not path or not os.path.isfile(path):
        raise RuntimeError("no verified file was written")
    return path


def _load_jobs() -> list[dict]:
    try:
        with open(JOBS_PATH, encoding="utf-8") as f:
            jobs = json.load(f)["jobs"]
    except FileNotFoundError:
        return []
    except (ValueError, KeyError, TypeError) as e:
        logger.warning("Cannot read %s (queue starts empty): %s", JOBS_PATH, e)
        return []
    # A transient OSError (EIO, a full disk) propagates: "empty" here
    # would make done() save that emptiness and wipe every queued job.
    return [j for j in jobs if isinstance(j, dict)]


def _save_jobs(jobs: list[dict]) -> None:
    inpx_common.write_json_atomic(JOBS_PATH, {"jobs": jobs})


def enqueue(job: dict) -> str | None:
    """Add a job; returns None, or why it was refused ("user_full"/"full")."""
    jobs = _load_jobs()
    if sum(1 for j in jobs if j.get("user_id") == job["user_id"]) >= MAX_JOBS_PER_USER:
        return "user_full"
    if len(jobs) >= MAX_JOBS:
        return "full"
    jobs.append(job)
    _save_jobs(jobs)
    return None


def take() -> dict | None:
    """The first queued job, or None. The job stays queued until done()."""
    jobs = _load_jobs()
    return jobs[0] if jobs else None


def user_jobs(user_id: int, active: dict | None = None) -> list[dict]:
    """A user's queued jobs in queue order, for /queue. `active` (the job
    the worker is fetching right now) is left out: it cannot be cancelled."""
    return [j for j in _load_jobs()
            if j.get("user_id") == user_id and j != active]


def cancel(job: dict) -> bool:
    """Remove a queued job the caller picked from user_jobs(); False when
    it is no longer in the queue (finished or cancelled meanwhile)."""
    jobs = _load_jobs()
    try:
        jobs.remove(job)
    except ValueError:
        return False
    _save_jobs(jobs)
    return True


def done(job: dict) -> None:
    """Remove a finished job (others enqueued meanwhile are kept)."""
    jobs = _load_jobs()
    with contextlib.suppress(ValueError):
        jobs.remove(job)
    _save_jobs(jobs)
