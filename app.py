"""Single-user FastAPI workbench with optimistic SQLite writes."""
import base64
import hashlib
import hmac
import zlib
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Lock

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from engine import BASE, CASES, DOCS, MODEL, OLLAMA, VERSIONS, Engine

app = FastAPI(title="ModelOps AI", version="2.0")
engine = Engine()
lock = Lock()
database = Path(os.getenv("LAB_DB", "data/lab.sqlite3"))
hosted = os.getenv("VERCEL") == "1"
signing_key = os.environ["LAB_SIGNING_KEY"].encode() if hosted else None
signature = json.dumps([MODEL, OLLAMA, DOCS, CASES, VERSIONS], sort_keys=True).encode()
key = hashlib.sha256(signature + (BASE / "engine.py").read_bytes() + (BASE / "embedded.py").read_bytes()).hexdigest()


def connect():
    return sqlite3.connect(database, timeout=5)


if not hosted:
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect()) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS lab (k TEXT PRIMARY KEY, revision INTEGER, value TEXT)")
        db.execute("INSERT OR IGNORE INTO lab VALUES (?,0,?)", (key, json.dumps(engine.initial())))


def signed(s):
    # Serverless instances share no mutable visitor data. Each tab stores its
    # own authenticated snapshot. Bind scores to this engine and fixture set.
    payload = zlib.compress(json.dumps(s, separators=(",", ":")).encode())
    mac = hmac.digest(signing_key, key.encode() + payload, "sha256")
    return dict(s, snapshot=base64.urlsafe_b64encode(mac + payload).decode())


def restore(snapshot):
    try:
        raw = base64.b64decode(snapshot or "", altchars=b"-_", validate=True)
        expected = hmac.digest(signing_key, key.encode() + raw[32:], "sha256")
        if not hmac.compare_digest(raw[:32], expected):
            raise ValueError
        return json.loads(zlib.decompress(raw[32:]))
    except ValueError as exc:
        raise HTTPException(409, "Expired workspace. Reload to start again.") from exc


class Params(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    q: str | None = Field(None, max_length=300)
    v: str | None = Field(None, max_length=12)
    id: int | None = None
    index: int | None = None
    vote: int | None = None
    fact: str | None = Field(None, max_length=160)


class Command(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    snapshot: str | None = Field(None, max_length=300000)
    revision: int = Field(ge=0)
    action: str = Field(max_length=20)
    data: Params = Field(default_factory=Params)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    return {"status": "ok", "policies": len(DOCS), "model": MODEL or "Extractive", "hosted": hosted}


@app.get("/api/catalog")
def catalog():
    return {"docs": [[d["id"], d["title"], d["keywords"], d["body"], d.get("archived")] for d in DOCS],
            "versions": VERSIONS, "cases": CASES}


@app.get("/api/state")
def state():
    if hosted:
        return signed(engine.initial())
    with closing(connect()) as db:
        return json.loads(db.execute("SELECT value FROM lab WHERE k=?", (key,)).fetchone()[0])


@app.post("/api/resume")
def resume(cmd: Command):
    if not hosted:
        raise HTTPException(404)
    return signed(restore(cmd.snapshot))


@app.post("/api/action")
def action(cmd: Command, request: Request):
    origin = request.headers.get("origin")
    if origin and origin not in (str(request.base_url).rstrip("/"), "https://" + request.headers.get("host", "")):
        raise HTTPException(403, "Use the same origin as the application.")
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "Use JSON.")
    if not hosted and not lock.acquire(blocking=False):
        raise HTTPException(409, "A request is running. Refresh and try again.")
    try:
        s = restore(cmd.snapshot) if hosted else state()
        if cmd.revision != s["revision"]:
            raise HTTPException(409, "This view is out of date. Refresh and retry.")
        try:
            engine.act(s, cmd.action, cmd.data.model_dump(exclude_none=True))
        except (httpx.HTTPError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(502, "Check the configured Ollama model and service.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if hosted:
            return signed(s)
        with closing(connect()) as db, db:
            result = db.execute("UPDATE lab SET revision=?,value=? WHERE k=? AND revision=?",
                                (s["revision"], json.dumps(s), key, cmd.revision))
            if result.rowcount != 1:
                raise HTTPException(409, "Concurrent edit. Refresh and retry.")
        return s
    finally:
        if not hosted:
            lock.release()


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    if hosted:
        return f"modelops_policies {len(DOCS)}\nmodelops_suite_size {len(CASES)}\n"
    s = state()
    rows = s["log"]
    times = sorted(x["ms"]/1000 for x in rows)
    values = {
        "requests_total": s["seq"],
        "window_size": len(rows),
        "window_tokens": sum(x["tokens"] or 0 for x in rows),
        "window_unanswered": sum(not x["source"] for x in rows),
        "window_helpful": sum(x["vote"] == 1 for x in rows),
        "suite_size": len(CASES) + len(s["extra"]),
    }
    if times:
        values["window_latency_p95_seconds"] = times[math.ceil(.95 * len(times))-1]
    for version in VERSIONS:
        label = '{version="' + version + '"}'
        values["active" + label] = int(s["active"] == version)
        if version in s["runs"]:
            values["checks_passed" + label] = s["runs"][version]["count"]
    return "".join(f"modelops_{name} {value}\n" for name, value in values.items())
