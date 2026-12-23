import os
from pathlib import Path

if not __debug__:
    raise RuntimeError("Keep Python assertions enabled")
ROOT = Path(os.environ.get("WRIST_WORK", "work")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
SIZE = 320
SEED = 731
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

http = requests.Session()
http.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
        )
    ),
)


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save(df, path):
    atomic(path, df.to_csv(index=False).encode())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def catalog(article):
    r = http.get(f"https://api.figshare.com/v2/articles/{article}", timeout=60)
    r.raise_for_status()
    j = r.json()
    atomic(ROOT / f"{article}.json", r.content)
    print(j["title"], j.get("version"), j.get("license", {}))
    return {f["id"]: f for f in j["files"]}


def entire(f):
    p = ROOT / Path(f["name"]).name
    if not p.exists() or p.stat().st_size != f["size"]:
        tmp = p.with_suffix(".part")
        with http.get(f["download_url"], stream=True, timeout=180) as r:
            r.raise_for_status()
            with tmp.open("wb") as out:
                for chunk in r.iter_content(2**20):
                    out.write(chunk)
        if tmp.stat().st_size != f["size"]:
            raise IOError("Incomplete download")
        tmp.replace(p)
    h = hashlib.md5()
    with p.open("rb") as inp:
        for block in iter(lambda: inp.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != f["computed_md5"]:
        raise IOError("Checksum failure " + str(p))
    return p


work = ROOT / "cnn_study_v1"
work.mkdir(exist_ok=True)
print(work)


def graz(d):
    k = ["patient_id", "study_number", "laterality"]
    a = d[d.projection.isin([1, 2])].copy()
    a = a[a.groupby(k + ["projection"]).projection.transform("size") == 1]
    z = a[a.projection == 1].merge(a[a.projection == 2], on=k, validate="one_to_one")
    for s in ["_x", "_y"]:
        z = z[z["initial_exam" + s].eq(1) & z["age" + s].lt(18)]
        for flag in ["cast", "metal", "diagnosis_uncertain"]:
            z = z[z[flag + s].isna()]
    z = z.sort_values(k).drop_duplicates("patient_id").copy()
    x, y = [z["fracture_visible" + s].fillna(0).astype(int) for s in ["_x", "_y"]]
    assert set(x.unique()) | set(y.unique()) <= {0, 1}
    z["group"] = np.select(
        [(x + y) == 0, (x + y) == 2, x == 1],
        ["negative", "both", "front_only"],
        default="side_only",
    )
    z["truth"] = (x | y).astype(int)
    a, b = [z["ao_classification" + s].fillna("").str.strip() for s in ["_x", "_y"]]
    z["review"] = (a != b) | ((a != "") != z.truth.astype(bool))
    z["case"] = "G" + z.patient_id.astype(str)
    z["front"] = z.filestem_x + ".png"
    z["side"] = z.filestem_y + ".png"
    print("Before AO screen", len(z), z.group.value_counts().to_dict())
    return z[
        [
            "case",
            "front",
            "side",
            "truth",
            "group",
            "review",
            "age_x",
            "gender_x",
            "ao_classification_x",
            "ao_classification_y",
        ]
    ]


def external(names):
    pairs = {}
    for name in names:
        if "/distal ulna and radius fractures/" in name.lower() and name.split("/")[
            -1
        ] in ["front.jpg", "side.jpg"]:
            folder, leaf = name.rsplit("/", 1)
            pairs.setdefault(folder, {})[leaf[:-4]] = name
    rows = [
        dict(case="P" + digest(k.encode())[:18], truth=1, group="external", **v)
        for k, v in sorted(pairs.items())
        if len(v) == 2
    ]
    return pd.DataFrame(rows)


def pixels(data):
    im = Image.open(io.BytesIO(data))
    if im.mode.startswith("I"):
        a = np.array(im, dtype=float)
        im = Image.fromarray(
            ((a - a.min()) * 255 / max(1, np.ptp(a))).round().astype("uint8")
        )
    im = im.convert("L")
    if im.getextrema()[0] == im.getextrema()[1]:
        raise ValueError("blank image")
    return np.array(ImageOps.pad(im, (SIZE, SIZE), method=Image.Resampling.LANCZOS))


def cloudzip(f):
    return zipfile.ZipFile(entire(f))


def prepare(tag, df, archives):
    df = df.reset_index(drop=True)
    assert df.case.is_unique
    targets = {
        getattr(r, v): (i, j)
        for i, r in enumerate(df.itertuples())
        for j, v in enumerate(["front", "side"])
    }
    assert len(targets) == len(df) * 2
    key = digest(
        df[["case", "front", "side", "truth", "group"]].to_csv(index=False).encode()
        + str(SIZE).encode()
    )[:14]
    shards = []
    for f in archives:
        path = work / f"{tag}_{key}_{f['id']}.npz"
        shards.append(path.name)
        if path.exists():
            continue
        coords = []
        images = []
        have = set()
        if targets:
            with cloudzip(f) as z:
                for info in tqdm(z.infolist(), desc=tag):
                    k = Path(info.filename).name if tag == "graz" else info.filename
                    if (
                        k in targets
                        and targets[k] not in have
                        and "__MACOSX" not in info.filename
                    ):
                        have.add(targets[k])
                        coords.append(targets[k])
                        images.append(pixels(z.read(info)))
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as fp:
            np.savez(
                fp,
                idx=np.asarray(coords, dtype=int).reshape(-1, 2),
                x=np.asarray(images, dtype=np.uint8),
            )
        tmp.replace(path)
    save(df, work / f"{tag}.csv")
    atomic(
        work / f"{tag}.json",
        json.dumps(dict(size=SIZE, shards=shards, key=key)).encode(),
    )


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


files = catalog(14825193)
f = files[35026432]
assert f["computed_md5"] == "f2e996300443654faa62983b7ef1b4c1"
audit = graz(pd.read_csv(entire(f)))
save(audit, ROOT / "graz_audit.csv")
print(pd.crosstab(audit.group, audit.review))
if len(audit) != 4263:
    raise ValueError("Unexpected metadata count. Review graz_audit.csv.")
cases = audit[~audit.review].copy()
pilot = pd.concat([g.sample(3, random_state=SEED) for _, g in cases.groupby("group")])
cases = cases[~cases.case.isin(pilot.case)]
archives = [files[i] for i in [34268828, 34268849, 34268864, 34268891]]
assert len(cases) == 4206 and len(pilot) == 12 and audit.review.sum() == 45
prepare("graz", cases, archives)

f = catalog(29998954)[57469948]
with zipfile.ZipFile(entire(f)) as z:
    pool = external(z.namelist())
    assert len(pool) == 3374
    records = []
    for name in z.namelist():
        if (
            Path(name).name.lower() in ("train.csv", "test.csv")
            and "__MACOSX" not in name
        ):
            frame = pd.read_csv(z.open(name), dtype=str)
            frame.columns = ["category", "folder", "gender", "age"]
            records.append(frame)
    if len(records) != 2:
        records = []
        for name in ("train.csv", "test.csv"):
            if (ROOT / name).is_file():
                frame = pd.read_csv(ROOT / name, dtype=str)
                frame.columns = ["category", "folder", "gender", "age"]
                records.append(frame)
    if len(records) == 2:
        pd.concat(records, ignore_index=True).to_csv(work / "metadata.csv", index=False)
prepare("china", pool, [f])
for tag in ("graz", "china"):
    frame, arr = loadset(tag)
    del arr
# Link the source demographics using exact digit strings without integer conversion.
meta = work / "metadata.csv"
if meta.exists():
    t = pd.read_csv(meta, dtype=str)
    t = t[
        t.category.str.strip().str.lower().eq("distal ulna and radius fractures")
    ].copy()
    t["key"] = t.folder.str.replace(r"[^0-9]", "", regex=True)
    keys = pool.front.map(lambda s: Path(s).parent.name).str.replace(
        r"[^0-9]", "", regex=True
    )
    assert keys.is_unique and t.key.is_unique and set(keys) == set(t.key)
    t = t.set_index("key").loc[keys]
    age = t.age.str.extract(r"^([MY])(\d+)$")
    years = age[1].astype(float) / np.where(age[0].eq("M"), 12, 1)
    assert years.between(0, 18, inclusive="left").all()
    print("External", years.describe(), t.gender.value_counts())
else:
    print(
        "Source demographics unavailable. Supply train.csv and test.csv in the working data directory and rerun for external age and sex."
    )
print("Internal", cases.age_x.describe(), cases.gender_x.value_counts())
