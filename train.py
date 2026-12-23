import os
from pathlib import Path

if not __debug__:
    raise RuntimeError("Keep Python assertions enabled")
ROOT = Path(os.environ.get("WRIST_WORK", "work")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
ARCHS = ["densenet121", "convnext_tiny"]
RUN_EXTERNAL = True
BATCH = 16
SIZE = 320
SEED = 731
MAX_EPOCHS = 20
PATIENCE = 4
DELTA = 0.001
LR = 1e-4
WD = 1e-4
import gc
import hashlib
import json
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm.auto import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
if device != "cuda":
    raise RuntimeError("A CUDA device is required.")
print(torch.cuda.get_device_name(), torch.__version__)
work = ROOT / "cnn_study_v1"
assert all(
    (work / (tag + ext)).exists()
    for tag in ["graz", "china"]
    for ext in [".csv", ".json"]
), "Run prepare.py first."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save(df, path):
    atomic(path, df.to_csv(index=False).encode())


config = dict(
    version=4,
    size=SIZE,
    batch=BATCH,
    seed=SEED,
    epochs=MAX_EPOCHS,
    patience=PATIENCE,
    delta=DELTA,
    lr=LR,
    wd=WD,
    manifests={
        p.name: digest(p.read_bytes())
        for t in ["graz", "china"]
        for p in [work / (t + ".csv"), work / (t + ".json")]
    },
)
base = ROOT / ("cnn_v4_" + digest(json.dumps(config, sort_keys=True).encode())[:12])
base.mkdir(exist_ok=True)
atomic(base / "config.json", json.dumps(config, indent=2).encode())
print("Outputs", base)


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


d, a = loadset("graz")
ext_manifest = pd.read_csv(work / "china.csv")
assert (
    len(d) == 4206
    and d.case.is_unique
    and len(ext_manifest) == 3374
    and ext_manifest.case.is_unique
)
assert ext_manifest.truth.eq(1).all() and set(d.case).isdisjoint(ext_manifest.case)
assert set(d.group) == {"negative", "front_only", "side_only", "both"}
assert d.truth.eq(d.group.ne("negative").astype(int)).all()
assert not d.review.any()
assert all(
    (work / f).exists() for f in json.loads((work / "china.json").read_text())["shards"]
)


def fingerprint(frame, images, site):
    assert images.shape == (len(frame), 2, SIZE, SIZE)
    return pd.DataFrame(
        [
            (site, c, v, digest(images[i, j].tobytes()))
            for i, c in enumerate(frame.case)
            for j, v in enumerate(["front", "side"])
        ],
        columns=["site", "case", "view", "sha256"],
    )


# Image integrity checks only. No external scores or outcomes used for training.
de, ae = loadset("china")
fp = pd.concat(
    [fingerprint(d, a, "graz"), fingerprint(de, ae, "china")], ignore_index=True
)
del ae
dup = fp[fp.duplicated("sha256", keep=False)]
save(dup, base / "duplicate_pixels.csv")
if len(dup):
    raise ValueError(
        "Identical processed views found. Review duplicate_pixels.csv before training."
    )
save(fp, base / "pixel_audit.csv")
print("No identical processed views detected.")
splits = []
audits = []
seen = np.zeros(len(d), int)
for f, (idx, te) in enumerate(
    StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, d.group)
):
    tr, res = train_test_split(
        idx, test_size=0.25, stratify=d.group.iloc[idx], random_state=SEED + f
    )
    va, ca = train_test_split(
        res, test_size=0.5, stratify=d.group.iloc[res], random_state=SEED + 100 + f
    )
    assert np.array_equal(np.sort(np.r_[tr, va, ca, te]), np.arange(len(d)))
    seen[te] += 1
    roles = d[["case", "group", "truth"]].copy()
    for role, ix in zip(
        ["train", "validation", "calibration", "test"], [tr, va, ca, te]
    ):
        assert d.truth.iloc[ix].nunique() == 2
        roles.loc[ix, "role"] = role
        audits.append(
            dict(fold=f + 1, role=role, n=len(ix), positive=int(d.truth.iloc[ix].sum()))
        )
    save(roles, base / f"split_{f+1}.csv")
    for ix in (tr, va, ca, te):
        ix.setflags(write=False)
    splits.append((tr, va, ca, te))
assert (seen == 1).all()
assignment = digest(
    fp.to_csv(index=False).encode()
    + b"".join((base / f"split_{i}.csv").read_bytes() for i in range(1, 6))
)
base = base / assignment[:16]
base.mkdir(exist_ok=True)
atomic(base / "assignment.txt", assignment.encode())
audit = pd.DataFrame(audits)
save(audit, base / "split_audit.csv")
print(audit.pivot(index="fold", columns="role", values="n"))
print("Verified. All patients held out once. External pairs:", len(ext_manifest))

augment = T.Compose(
    [
        T.RandomAffine(
            7,
            translate=(0.03, 0.03),
            scale=(0.95, 1.05),
            interpolation=T.InterpolationMode.BILINEAR,
        ),
        T.ColorJitter(brightness=0.1, contrast=0.1),
    ]
)


def net(pre):
    model = getattr(torchvision.models, ARCH)(weights="DEFAULT" if pre else None)
    if ARCH == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    return model.to(device)


def snapshot(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def readpt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def batch(x, train=False):
    x = x.float().div_(255).unsqueeze(1)
    if train:
        x = torch.stack([augment(z) for z in x])
    x = x.to(device)
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


@torch.no_grad()
def scores(model, arr, ids):
    model.eval()
    flat = arr.reshape(-1, SIZE, SIZE)
    ix = (2 * np.asarray(ids)[:, None] + [0, 1]).flatten()
    p = np.concatenate(
        [
            model(batch(torch.from_numpy(flat[ix[k : k + BATCH]])))
            .sigmoid()
            .cpu()
            .numpy()
            for k in range(0, len(ix), BATCH)
        ]
    ).reshape(-1, 2)
    assert np.isfinite(p).all()
    return pd.DataFrame(
        dict(front=p[:, 0], side=p[:, 1], mean=p.mean(1), maximum=p.max(1))
    )


def curves(hist, out, f):
    h = pd.DataFrame(hist)
    save(h, out / f"history_{f}.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    h.plot(x="epoch", y=["train_loss", "val_loss"], ax=ax[0])
    ax[0].set_ylabel("Per-view loss")
    h.plot(x="epoch", y="auc", ax=ax[1])
    ax[1].set_ylabel("Validation AUROC")
    fig.suptitle(f"{ARCH} | Fold {f}")
    fig.tight_layout()
    fig.savefig(out / f"curves_{f}.png", dpi=140)
    plt.close(fig)


def verify_partition(f, tr, va, ca, te):
    assert all(np.array_equal(x, y) for x, y in zip((tr, va, ca, te), splits[f - 1]))
    assert np.array_equal(np.sort(np.r_[tr, va, ca, te]), np.arange(len(d)))


def fixed_cutoffs(f, ids, pred):
    assert np.array_equal(
        ids, splits[f - 1][2]
    ), "Thresholds require the independent calibration partition"
    assert len(pred) == len(ids)
    return (
        pred.loc[d.truth.to_numpy()[ids] == 0]
        .quantile(0.90, interpolation="higher")
        .to_dict()
    )


def fit(f, tr, va, ca, te, out):
    verify_partition(f, tr, va, ca, te)
    final = out / f"model_{f}.pt"
    ck = out / f"resume_{f}.pt"
    if final.exists():
        print("Reusing completed fold", f)
        return
    torch.manual_seed(SEED + f)
    model = net(not ck.exists())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=DELTA,
        threshold_mode="abs",
        min_lr=1e-6,
    )
    hist = []
    ref = -1.0
    bad = 0
    best = -1.0
    best_epoch = 0
    weights = None
    if ck.exists():
        q = readpt(ck)
        model.load_state_dict(q["current"])
        opt.load_state_dict(q["opt"])
        sched.load_state_dict(q["scheduler"])
        hist, ref, bad, best, best_epoch, weights = [
            q[k] for k in ("history", "ref", "bad", "best", "best_epoch", "weights")
        ]
        print("Resuming fold", f, "after epoch", len(hist))
        del q
    y = np.full((len(d), 2), np.nan, dtype="float32")
    for ix in (tr, va):
        groups = d.group.iloc[ix]
        y[ix] = np.stack(
            [groups.isin(["front_only", "both"]), groups.isin(["side_only", "both"])], 1
        )
    assert np.isnan(y[te]).all() and np.isnan(y[ca]).all()
    flat = a.reshape(-1, SIZE, SIZE)
    ids = (tr[:, None] * 2 + [0, 1]).flatten()
    for ep in range(len(hist) + 1, MAX_EPOCHS + 1):
        if bad >= PATIENCE:
            break
        torch.manual_seed(SEED + 100 * f + ep)
        model.train()
        losses = []
        start = time.time()
        lr = opt.param_groups[0]["lr"]
        for idx in tqdm(
            DataLoader(torch.tensor(ids), batch_size=BATCH, shuffle=True),
            desc=f"{ARCH} {f}/5 epoch {ep}",
        ):
            ii = idx.numpy()
            assert np.isin(ii // 2, tr).all()
            x = batch(torch.from_numpy(flat[ii]), True)
            target = torch.from_numpy(y.ravel()[ii]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x).flatten(), target
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            opt.step()
            losses.append(loss.item() * len(ii))
        val = scores(model, a, va)
        auc = float(roc_auc_score(d.truth.iloc[va], val["mean"]))
        p = val[["front", "side"]].to_numpy().astype(float).clip(1e-7, 1 - 1e-7)
        vl = float(-(y[va] * np.log(p) + (1 - y[va]) * np.log1p(-p)).mean())
        sched.step(auc)
        if auc > best:
            best = auc
            best_epoch = ep
            weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if auc > ref + DELTA:
            ref = auc
            bad = 0
        else:
            bad += 1
        hist.append(
            dict(
                epoch=ep,
                train_loss=float(sum(losses) / len(ids)),
                val_loss=vl,
                auc=auc,
                lr=lr,
                best_epoch=best_epoch,
                bad=bad,
                seconds=time.time() - start,
            )
        )
        snapshot(
            dict(
                current=model.state_dict(),
                opt=opt.state_dict(),
                scheduler=sched.state_dict(),
                history=hist,
                ref=ref,
                bad=bad,
                best=best,
                best_epoch=best_epoch,
                weights=weights,
            ),
            ck,
        )
        curves(hist, out, f)
        print(
            f"Validation AUROC {auc:.4f} | best epoch {best_epoch} | patience {bad}/{PATIENCE} | {time.time()-start:.0f}s"
        )
    model.load_state_dict(weights)
    cal = scores(model, a, ca)
    cut = fixed_cutoffs(f, ca, cal)
    log = d.iloc[ca][["case", "truth"]].reset_index(drop=True)
    save(pd.concat([log, cal], axis=1), out / f"calibration_{f}.csv")
    assert np.isfinite(list(cut.values())).all()
    save(
        pd.DataFrame([dict(fold=f, best_epoch=best_epoch, best_auc=best, **cut)]),
        out / f"thresholds_{f}.csv",
    )
    snapshot(
        dict(
            model=weights,
            cut=cut,
            best_epoch=best_epoch,
            fold=f,
            assignment=assignment,
            arch=ARCH,
        ),
        final,
    )
    ck.unlink(missing_ok=True)
    print("Frozen fold", f, "using epoch", best_epoch)


def locked(out, f):
    state = readpt(out / f"model_{f}.pt")
    assert (
        state["assignment"] == assignment
        and state["arch"] == ARCH
        and state["fold"] == f
    )
    ca = splits[f - 1][2]
    log = pd.read_csv(out / f"calibration_{f}.csv", float_precision="round_trip")
    assert list(log.case) == list(d.case.iloc[ca]) and list(log.truth) == list(
        d.truth.iloc[ca]
    )
    check = log.loc[log.truth == 0, list(state["cut"])].quantile(
        0.90, interpolation="higher"
    )
    assert np.allclose(check.to_numpy(), list(state["cut"].values()), atol=1e-7, rtol=0)
    return state


def heldout(out, f):
    te = splits[f - 1][3]
    state = locked(out, f)
    model = net(False)
    model.load_state_dict(state["model"])
    pred = scores(model, a, te)
    r = d.iloc[te][["case", "truth", "group"]].reset_index(drop=True)
    r["fold"] = f
    for k in pred:
        r[k + "_score"] = pred[k]
        r[k] = (pred[k] > state["cut"][k]).astype(int)
    save(r, out / f"test_{f}.csv")


def external_run(out):
    e, x = loadset("china")
    assert list(e.case) == list(ext_manifest.case)
    votes = []
    cols = ["front", "side", "mean", "maximum"]
    for f in range(1, 6):
        path = out / f"china_{f}.csv"
        state = locked(out, f)
        model = net(False)
        model.load_state_dict(state["model"])
        p = scores(model, x, np.arange(len(e)))
        v = e[["case"]].copy()
        for k in cols:
            v[k + "_score"] = p[k]
            v[k] = (p[k] > state["cut"][k]).astype(int)
        save(v, path)
        del model, state
        v = pd.read_csv(path)
        assert list(v.case) == list(e.case)
        votes.append(v[cols])
        print("External fold", f, "complete")
    result = e[["case", "truth", "group"]].copy()
    for k in cols:
        result[k + "_votes"] = sum(v[k] for v in votes)
        result[k] = (result[k + "_votes"] >= 3).astype(int)
    save(result, out / "external.csv")
    return result


for ARCH in ARCHS:
    assert ARCH in ("densenet121", "convnext_tiny")
    out = base / ARCH
    out.mkdir(exist_ok=True)
    print("Starting", ARCH, out)
    for f, args in enumerate(splits, 1):
        fit(f, *args, out)
        gc.collect()
        torch.cuda.empty_cache()
print("All weights and operating thresholds frozen. Starting held-out scoring.")
for ARCH in ARCHS:
    out = base / ARCH
    for f in range(1, 6):
        heldout(out, f)
    internal = pd.concat(
        [pd.read_csv(out / f"test_{f}.csv") for f in range(1, 6)], ignore_index=True
    )
    assert internal.case.is_unique and set(internal.case) == set(d.case)
    for f, (_, _, _, ix) in enumerate(splits, 1):
        assert set(internal.loc[internal.fold == f, "case"]) == set(d.case.iloc[ix])
    save(internal, out / "internal.csv")
    if RUN_EXTERNAL:
        ext = external_run(out)
        print(ARCH, len(ext))
    gc.collect()
    torch.cuda.empty_cache()
print("Finished requested stages.", base)

atomic(ROOT / "network_path.txt", str(base.relative_to(ROOT)).encode())
