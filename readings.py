import os
from pathlib import Path

if not __debug__:
    raise RuntimeError("Keep Python assertions enabled")
ROOT = Path(os.environ.get("WRIST_WORK", "work")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
MODELS = [
    "openai/gpt-6-luna",
    "google/gemini-3.5-flash-lite",
    "anthropic/claude-haiku-5.5",
]
import base64
import hashlib
import io
import json
import math
import random
import time

import numpy as np
import pandas as pd
import requests
from PIL import Image
from tqdm.auto import tqdm

SIZE = 320
work = ROOT / "cnn_study_v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(p, data):
    if p.exists():
        if p.read_bytes() == data:
            return
        raise RuntimeError("Existing file differs. Preserved " + str(p))
    with p.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def save(df, p):
    atomic(p, df.to_csv(index=False).encode())


def loadset(tag):
    meta = json.loads((work / f"{tag}.json").read_text())
    assert meta["size"] == SIZE
    d = pd.read_csv(work / f"{tag}.csv")
    a = np.empty((len(d), 2, SIZE, SIZE), dtype=np.uint8)
    seen = np.zeros(a.shape[:2], int)
    for f in meta["shards"]:
        with np.load(work / f) as z:
            i, j = z["idx"].T
            if len(i):
                a[i, j] = z["x"]
                np.add.at(seen, (i, j), 1)
    if not (seen == 1).all():
        raise ValueError("Missing or duplicate images. Check shards before proceeding.")
    print(tag, len(d), "complete pairs")
    return d, a


g, ga = loadset("graz")
e, ea = loadset("china")
assert (len(g), len(e)) == (4206, 3374) and e.truth.eq(1).all()
assert g.review.eq(False).all() and g.truth.eq(g.group.ne("negative").astype(int)).all()
d = pd.concat([g.assign(site="graz"), e.assign(site="china")], ignore_index=True)
assert d.case.is_unique


def pixels(i):
    return ga[i] if i < len(g) else ea[i - len(g)]


def rank(i, salt):
    return digest((salt + ":731:" + d.case.iat[i]).encode())


order = sorted(range(len(d)), key=lambda i: rank(i, "order"))
robust = sorted(range(len(g)), key=lambda i: rank(i, "extra"))[:1000]
extra = set(robust)
pilot = robust[:10] + [i for i in order if i >= len(g)][:10]
order = pilot + [i for i in order if i not in set(pilot)]
d["index_view"] = [int(rank(i, "index")[:8], 16) % 2 for i in range(len(d))]
d["extra"] = d.index.isin(extra)
d["pilot"] = d.index.isin(pilot)
for j in [0, 1]:
    d["hash" + str(j)] = [digest(pixels(i)[j].tobytes()) for i in range(len(d))]
assert pd.concat(
    [d.hash0, d.hash1]
).is_unique, "Found duplicate processed pixels. Review before proceeding."
basic = ["front", "side", "pair"]
extras = ["repeat", "reverse", "structured"]


def arms(i):
    return basic + extras if i in extra else basic


def views(i, arm):
    j = int(d.index_view.iat[i])
    return {
        "front": [0],
        "side": [1],
        "pair": [j, 1 - j],
        "repeat": [j],
        "reverse": [1 - j, j],
        "structured": [j, 1 - j],
    }[arm]


prompt = "Review the supplied pediatric trauma radiograph(s). Is there an acute fracture of the imaged wrist or distal forearm, including buckle or physeal fracture? Choose the most likely binary classification. "
standard = prompt + "Return only 1 for fracture present or 0 for absent."
structured = (
    prompt
    + "Assess each image separately before combining findings. Return only three digits separated by commas in this order: first view, second view, overall. Use 1 for present and 0 for absent."
)
manifest = d.to_csv(index=False).encode()
protocol = dict(
    version=1,
    models=MODELS,
    standard=standard,
    structured=structured,
    manifest=digest(manifest),
    max_tokens=1024,
    privacy="deny",
    seed=731,
)


def jobs(indices):
    for i in indices:
        tasks = [(i, m, a) for m in MODELS for a in arms(i)]
        random.Random(rank(i, "tasks")).shuffle(tasks)
        yield from tasks


alljobs = list(jobs(order))
pjobs = list(jobs(pilot))
assert len(alljobs) == 77220 and len(pjobs) == 270 and len(set(alljobs)) == len(alljobs)
URL = "https://openrouter.ai/api/v1/"


def encode(im):
    f = io.BytesIO()
    Image.fromarray(im).save(f, format="PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def payload(i, m, arm):
    msg = [{"type": "text", "text": structured if arm == "structured" else standard}]
    for j in views(i, arm):
        msg.append({"type": "image_url", "image_url": {"url": encode(pixels(i)[j])}})
    return dict(
        model=m,
        messages=[dict(role="user", content=msg)],
        max_tokens=protocol["max_tokens"],
        provider={"data_collection": "deny", "allow_fallbacks": False},
        stream=False,
    )


def check_account(headers):
    response = requests.get(URL + "key", headers=headers, timeout=30)
    response.raise_for_status()
    info = response.json()["data"]
    limit = info.get("limit")
    if (
        limit is None
        or float(limit) > CAP_USD
        or info.get("limit_reset") not in [None, "never"]
    ):
        raise ValueError("Use a dedicated non-resetting capped key at or below CAP_USD")
    return float(info["usage"]), float(info["limit_remaining"])


def request_one(task, headers):
    i, m, arm = task
    t = time.time()
    rec = dict(
        i=i, case=d.case.iat[i], model=m, arm=arm, ok=False, cost=None, started=t
    )
    try:
        r = requests.post(
            URL + "chat/completions",
            json=payload(*task),
            headers=headers,
            timeout=(15, 180),
        )
        rec["http"] = r.status_code
        rec["retry"] = getattr(r, "headers", {}).get("Retry-After", "")
        obj = r.json()
        if not r.ok or obj.get("error"):
            rec["error"] = (
                "HTTP/API "
                + str(r.status_code)
                + " "
                + str(obj.get("error", {}).get("code", ""))
            )
        else:
            usage = obj.get("usage") or {}
            rec.update(
                id=obj.get("id"),
                actual=obj.get("model"),
                provider=obj.get("provider"),
                usage=usage,
                cost=usage.get("cost"),
            )
            choice = obj["choices"][0]
            answer = (choice["message"]["content"] or "").strip()
            rec["finish_reason"] = choice.get("finish_reason")
            rec["raw_answer"] = answer[:250]
            parts = [x.strip() for x in answer.split(",")]
            if (
                choice.get("finish_reason") != "stop"
                or len(parts) != (3 if arm == "structured" else 1)
                or any(x not in ("0", "1") for x in parts)
            ):
                rec["error"] = "Invalid binary format or incomplete response"
            elif (
                rec["cost"] is None
                or not math.isfinite(float(rec["cost"]))
                or float(rec["cost"]) < 0
            ):
                rec["error"] = "Missing or invalid cost"
            elif not rec["actual"] or not (
                rec["actual"] == m or rec["actual"].startswith(m + "-20")
            ):
                rec["error"] = "Unexpected returned model"
            else:
                rec.update(
                    ok=True, pred=int(parts[-1]), answers=parts, cost=float(rec["cost"])
                )
    except Exception as ex:
        rec["error"] = type(ex).__name__
    rec["seconds"] = time.time() - t
    return rec


import argparse
import re
import sqlite3

CAP_USD = 100
parser = argparse.ArgumentParser(description="Plan or run independent reading requests")
parser.add_argument("--send", action="store_true", help="Send billable requests")
parser.add_argument(
    "--limit", type=int, default=0, help="Maximum requests for this invocation"
)
parser.add_argument(
    "--retry",
    action="store_true",
    help="Include prior unsuccessful attempts, including interrupted requests",
)
args = parser.parse_args()
folder = ROOT / "readings"
folder.mkdir(exist_ok=True)
atomic(folder / "cohort.csv", manifest)
atomic(folder / "protocol.json", json.dumps(protocol, sort_keys=True).encode())
db = sqlite3.connect(folder / "history.sqlite")
db.execute(
    "CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, job INTEGER, response TEXT)"
)


def classify(r):
    if r.get("ok"):
        return int(r["pred"]), False
    if (
        r.get("error") != "Invalid binary format or incomplete response"
        or r.get("finish_reason") != "stop"
        or r.get("http") != 200
        or r["arm"] == "structured"
    ):
        return
    lines = [x.strip() for x in r["raw_answer"].splitlines() if x.strip()]

    def digit(line):
        match = re.fullmatch(r"(?:\*\*([01])\*\*|([01]))", line)
        return int(match.group(1) or match.group(2)) if match else None

    values = {digit(x) for x in lines} - {None}
    if len(values) == 1 and (
        digit(lines[0]) is not None or digit(lines[-1]) is not None
    ):
        return values.pop(), True


seen = set()
valid = {}
versions = {}


def accept(j, r):
    m = alljobs[j][1]
    if r.get("actual"):
        actual = r["actual"]
        if (
            not (actual == m or actual.startswith(m + "-20"))
            or versions.setdefault(m, actual) != actual
        ):
            raise RuntimeError("Check returned model version")
    result = classify(r)
    if result is not None:
        assert j not in valid
        valid[j] = result


for j, response in db.execute("SELECT job,response FROM attempts ORDER BY id"):
    seen.add(j)
    if response:
        accept(j, json.loads(response))
pending = [
    j for j in range(len(alljobs)) if j not in valid and (j not in seen or args.retry)
]
print(
    "Valid",
    len(valid),
    "eligible",
    len(pending),
    "protected",
    len(alljobs) - len(valid) - len(pending),
)
if args.send and pending:
    if (folder / "predictions.csv").exists():
        raise RuntimeError(
            "Final predictions already exist. Review the local history before sending."
        )
    if args.limit < 1:
        raise ValueError("Specify a positive --limit")
    headers = {
        "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
        "Content-Type": "application/json",
    }
    for step, j in enumerate(tqdm(pending[: args.limit])):
        if step % 100 == 0:
            used, left = check_account(headers)
            balance = min(left, CAP_USD - used)
        if balance < 0.20:
            raise RuntimeError("Near key limit")
        with db:
            row = db.execute("INSERT INTO attempts(job) VALUES (?)", (j,)).lastrowid
        r = request_one(alljobs[j], headers)
        with db:
            db.execute(
                "UPDATE attempts SET response=? WHERE id=?", (json.dumps(r), row)
            )
        accept(j, r)
        if r.get("cost") is None or (
            not r["ok"]
            and r.get("error") != "Invalid binary format or incomplete response"
        ):
            raise RuntimeError("Review last request before continuing")
        balance -= float(r["cost"])
if len(valid) == len(alljobs):
    result = pd.DataFrame(
        [
            dict(
                i=i,
                case=d.case.iat[i],
                model=m,
                arm=a,
                pred=valid[j][0],
                ok=True,
                recovered_offline=valid[j][1],
            )
            for j, (i, m, a) in enumerate(alljobs)
        ]
    )
    save(result, folder / "predictions.csv")
print("Remaining", len(alljobs) - len(valid))
