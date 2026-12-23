import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

if not __debug__:
    raise RuntimeError("Keep Python assertions enabled")
root = Path(os.environ.get("WRIST_WORK", "work")).resolve()
ll = root / "readings"
cnn = root / (root / "network_path.txt").read_text().strip()
pred = ll / "predictions.csv"
import datetime
import hashlib
import json

manifest = ll / "cohort.csv"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


arches = ["densenet121", "convnext_tiny"]
sources = [pred, manifest, ll / "protocol.json", cnn.parent / "pixel_audit.csv"]
sources += [cnn.parent / f"split_{i}.csv" for i in range(1, 6)]
for arch in arches:
    sources.append(cnn / arch / "external.csv")
    for i in range(1, 6):
        sources.extend(
            cnn / arch / f"{k}_{i}.csv"
            for k in ["test", "china", "thresholds", "calibration"]
        )
missing = [str(path) for path in sources if not path.is_file()]
if missing:
    raise FileNotFoundError("Missing study inputs: " + str(missing))
hashes = {str(path.relative_to(root)): sha(path) for path in sources}
protocol = json.loads((ll / "protocol.json").read_text())
assert protocol["manifest"] == sha(
    manifest
), "Cohort hash differs from original protocol"
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
out = root / "paper_analyses" / ("final_" + stamp + "_" + uuid.uuid4().hex)
tables = {}


def put(name, df):
    assert name not in tables
    path = out / (name + ".csv")
    df.to_csv(path, index=False, mode="x")
    tables[name] = df.copy()


p = pd.read_csv(
    pred,
    low_memory=False,
    usecols=["case", "model", "arm", "pred", "i", "ok", "recovered_offline"],
)
assert p.ok.eq(True).all() and set(p.model) == set(protocol["models"])
assert len(p) == 77220 and p.pred.isin([0, 1]).all() and p.model.nunique() == 3
assert not p.duplicated(["case", "model", "arm"]).any()
meta = pd.read_csv(manifest, low_memory=False).set_index("case", verify_integrity=True)
assert p.i.between(0, len(meta) - 1).all() and np.array_equal(
    meta.index.take(p.i.astype(int)), p.case
)
assert set(p.arm) == {"front", "side", "pair", "repeat", "reverse", "structured"}
assert meta.index_view.isin([0, 1]).all()


def rank6(c, salt):
    return hashlib.sha256((salt + ":731:" + str(c)).encode()).hexdigest()


assert list(meta.index_view) == [int(rank6(c, "index")[:8], 16) % 2 for c in meta.index]
meta["index_view"] = meta.index_view.map({0: "front", 1: "side"})
assert len(meta) == 7580 and set(meta.index) == set(p.case)
g = meta[meta.site == "graz"]
assert g.group.value_counts().to_dict() == dict(
    both=1709, negative=2162, side_only=303, front_only=32
)
assert (g.truth == g.group.ne("negative").astype(int)).all()
assert (meta.site == "china").sum() == 3374 and meta.loc[
    meta.site == "china", "truth"
].eq(1).all()
assert set(meta.index[meta.extra]) == set(
    sorted(g.index, key=lambda c: rank6(c, "extra"))[:1000]
)
pix = pd.read_csv(cnn.parent / "pixel_audit.csv")
assert len(pix) == 15160 and pix.sha256.nunique() == 15160
hp = pix.pivot(index="case", columns="view", values="sha256")
for v, h in [("front", "hash0"), ("side", "hash1")]:
    assert hp.loc[meta.index, v].eq(meta[h]).all()
seen = []
for i in range(1, 6):
    roles = pd.read_csv(cnn.parent / f"split_{i}.csv").set_index(
        "case", verify_integrity=True
    )
    assert roles.role.notna().all()
    assert set(roles.index) == set(g.index) and set(roles.role) == {
        "train",
        "validation",
        "calibration",
        "test",
    }
    assert roles.loc[g.index, "truth"].eq(g.truth).all()
    te = roles.index[roles.role == "test"]
    seen.extend(te)
    for arch in arches:
        for name, ids in [
            ("test", te),
            ("calibration", roles.index[roles.role == "calibration"]),
        ]:
            a = pd.read_csv(
                cnn / arch / f"{name}_{i}.csv", float_precision="round_trip"
            ).set_index("case", verify_integrity=True)
            if name == "test":
                assert a.fold.eq(i).all()
            assert (
                set(a.index) == set(ids) and a.truth.eq(g.loc[a.index, "truth"]).all()
            )
        cols = ["front", "side", "mean", "maximum"]
        cuts = pd.read_csv(cnn / arch / f"thresholds_{i}.csv").iloc[0]
        assert np.allclose(
            a.loc[a.truth == 0, cols].quantile(0.90, interpolation="higher"),
            cuts[cols].astype(float),
        )
assert len(seen) == len(set(seen)) == 4206
models = {}
for m, rows in p.groupby("model"):
    a = rows.pivot(index="case", columns="arm", values="pred")
    t = meta[["truth", "group", "site", "index_view"]].join(a)
    assert t[["front", "side", "pair"]].notna().all().all()
    b = t[["reverse", "repeat", "structured"]].notna()
    assert b.all(axis=1).equals(b.any(axis=1)) and b.all(axis=1).sum() == 1000
    sub = t[b.all(axis=1)].copy()
    assert set(sub.index) == set(meta.index[meta.extra])
    assert sub.site.eq("graz").all() and sub.truth.sum() == 480
    assert sub.index_view.isin(["front", "side"]).all(), sub.index_view.unique()
    sub["initial"] = np.where(sub.index_view == "front", sub.front, sub.side)
    models[m] = (t, sub)
assert len(set.intersection(*(set(s.index) for t, s in models.values()))) == 1000
out.mkdir(parents=True, exist_ok=False)
print("Manifest", manifest, "Output", out)


def compare(model, group, endpoint, baseline, new):
    # Both vectors are indicators of the named event. Positive difference = more events.
    assert baseline.index.equals(new.index) and baseline.index.is_unique
    assert baseline.isin([0, 1]).all() and new.isin([0, 1]).all()
    a, b = baseline.astype(bool), new.astype(bool)
    n = len(a)
    up = int((~a & b).sum())
    down = int((a & ~b).sum())
    r = dict(
        model=model,
        group=group,
        endpoint=endpoint,
        n=n,
        zero_to_one=up,
        one_to_zero=down,
    )
    if n:
        for key, x in [("baseline", a), ("new", b), ("disagreement", a != b)]:
            lo, hi = binomtest(int(x.sum()), n).proportion_ci()
            r.update(
                {key: 100 * x.mean(), key + "_lo": 100 * lo, key + "_hi": 100 * hi}
            )
        # Paired exam bootstrap conditional on fitted models, pointwise 95% intervals
        v = np.random.default_rng(2027).multinomial(
            n, np.array([up, down, n - up - down]) / n, 20000
        )
        lo, hi = np.percentile(100 * (v[:, 0] - v[:, 1]) / n, [2.5, 97.5])
        r.update(
            delta_pp=100 * (up - down) / n,
            delta_lo=lo,
            delta_hi=hi,
            p=binomtest(up, up + down).pvalue if up + down else 1.0,
        )
    return r


def report(name, rows):
    z = pd.DataFrame(rows)
    z["bonferroni_p"] = (z.p * len(z)).clip(upper=1)
    put(name, z)
    print(name, "| tests in family", len(z))


def performance(m, label, t, a, b):
    pos = t.truth == 1
    result = [compare(m, label, "Sensitivity", a[pos], b[pos])] if pos.any() else []
    if (~pos).any():
        result.append(compare(m, label, "Specificity", 1 - a[~pos], 1 - b[~pos]))
    return result


put("00_inputs", pd.DataFrame(list(hashes.items()), columns=["source", "sha256"]))
put(
    "00_offline_recoveries",
    p.assign(offline=p.recovered_offline.astype(str).str.lower().eq("true"))
    .groupby(["model", "arm"])
    .offline.agg(["size", "sum"])
    .reset_index(),
)

from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio

flow = []
tests = []


def direction(m, q, paired):
    for v, one in [("front", "front_only"), ("side", "side_only")]:
        for event in ["loss", "rescue"]:
            cells = {}
            for group in ["both", "front_only", "side_only"]:
                h = q[(q.group == group) & (q[v] == int(event == "loss"))]
                n = len(h)
                x = int((h[paired] == int(event == "rescue")).sum())
                cells[group] = [x, n - x]
                lo, hi = binomtest(x, n).proportion_ci() if n else (np.nan, np.nan)
                flow.append(
                    dict(
                        model=m,
                        index_view=v,
                        annotation=group,
                        event=event,
                        events=x,
                        n=n,
                        percent=100 * x / n if n else np.nan,
                        low=100 * lo,
                        high=100 * hi,
                    )
                )
            for group in ["front_only", "side_only"]:
                table = np.array([cells[group], cells["both"]])
                if not table.sum(axis=1).all() or not table.sum(axis=0).all():
                    continue
                est = odds_ratio(table, kind="conditional")
                lo, hi = est.confidence_interval()
                tests.append(
                    dict(
                        model=m,
                        index_view=v,
                        event=event,
                        vs_both=group,
                        index_annotated=group == one,
                        conditional_OR=est.statistic,
                        low=lo,
                        high=hi,
                        p=fisher_exact(table).pvalue,
                    )
                )


for m, (t, s) in models.items():
    direction(m, t[t.site == "graz"], "pair")
for arch in ["densenet121", "convnext_tiny"]:
    z = (
        pd.concat([pd.read_csv(cnn / arch / f"test_{i}.csv") for i in range(1, 6)])
        .set_index("case", verify_integrity=True)
        .loc[g.index]
    )
    c = g[["group"]].copy()
    for k in ["front", "side", "mean", "maximum"]:
        c[k] = (z[k + "_score"] > 0.5).astype(int)
    direction(arch + " mean", c, "mean")
    # Maximum preserves all initial positives by definition. Report its rates only.
    before = len(tests)
    direction(arch + " maximum", c, "maximum")
    del tests[before:]
f = pd.DataFrame(flow)
j = pd.DataFrame(tests)
j["p_bonf_all_direction_tests"] = (j.p * 40).clip(upper=1)
put("5_direction_rates", f)
put("5_direction_Fisher", j)


def read6(path):
    return pd.read_csv(path, low_memory=False, float_precision="round_trip").set_index(
        "case", verify_integrity=True
    )


def rate6(x, n):
    if not n:
        return (np.nan,) * 3
    lo, hi = binomtest(int(x), int(n)).proportion_ci()
    return 100 * x / n, 100 * lo, 100 * hi


from sklearn.metrics import average_precision_score, roc_auc_score

metrics = []


def score_table(name, site, arm, threshold, y, prediction, score=None):
    y = np.asarray(y, int)
    b = np.asarray(prediction, int)
    assert len(b) == len(y) and set(np.unique(b)) <= {0, 1}
    tp = int(((y == 1) & (b == 1)).sum())
    tn = int(((y == 0) & (b == 0)).sum())
    fp = int(((y == 0) & (b == 1)).sum())
    fn = int(((y == 1) & (b == 0)).sum())
    r = dict(
        model=name,
        site=site,
        arm=arm,
        threshold=threshold,
        n=len(y),
        TP=tp,
        FN=fn,
        TN=tn,
        FP=fp,
    )
    r["sensitivity"], r["sens_lo"], r["sens_hi"] = rate6(tp, tp + fn)
    if tn + fp:
        for label, k, n in [
            ("specificity", tn, tn + fp),
            ("accuracy", tp + tn, len(y)),
            ("PPV", tp, tp + fp),
            ("NPV", tn, tn + fn),
        ]:
            r[label], r[label + "_lo"], r[label + "_hi"] = rate6(k, n)
        r["F1"] = 100 * 2 * tp / (2 * tp + fp + fn)
        if score is not None:
            r["AUROC"] = roc_auc_score(y, score)
            r["average_precision"] = average_precision_score(y, score)
    metrics.append(r)


for m, (t, s) in models.items():
    for site, q in t.groupby("site"):
        for arm in ["front", "side", "pair"]:
            score_table(m, site, arm, "binary", q.truth, q[arm])
        score_table(
            m, site, "either", "binary", q.truth, q[["front", "side"]].max(axis=1)
        )
    for arm in ["initial", "repeat", "pair", "reverse", "structured"]:
        score_table(m, "graz_subset", arm, "binary", s.truth, s[arm])
fold_stats = []
for arch in arches:
    folder = cnn / arch
    x = pd.concat([read6(folder / f"test_{i}.csv") for i in range(1, 6)]).loc[g.index]
    e = read6(folder / "external.csv")
    assert set(e.index) == set(meta.index[meta.site == "china"]) and e.truth.eq(1).all()
    qs = [read6(folder / f"china_{i}.csv").loc[e.index] for i in range(1, 6)]
    for k in ["front", "side", "mean", "maximum"]:
        col = k + "_score"
        for cut in [0.1, 0.25, 0.5, 0.75, 0.9, "calibration"]:
            if cut == "calibration":
                bi = x[k]
                be = np.stack([q[k].to_numpy() for q in qs])
                assert np.array_equal(be.sum(axis=0) >= 3, e[k].astype(bool))
            else:
                bi = x[col] > cut
                be = np.stack([q[col].to_numpy() > cut for q in qs])
            score_table(
                arch, "graz", k, cut, x.truth, bi, x[col] if cut == 0.5 else None
            )
            score_table(arch, "china", k, cut, e.truth, be.sum(axis=0) >= 3)
            for i, v in enumerate(be, 1):
                fold_stats.append(
                    dict(
                        model=arch,
                        arm=k,
                        threshold=cut,
                        fold=i,
                        external_sensitivity=100 * v.mean(),
                    )
                )
put("7_external_folds", pd.DataFrame(fold_stats))

# Reconstruct the binary outcomes at the common cutoff from continuous scores.
strategies = {m: t for m, (t, sub) in models.items()}
nets = {}
for arch in arches:
    a = cnn / arch
    x = pd.concat([read6(a / f"test_{i}.csv") for i in range(1, 6)]).loc[g.index]
    ext = meta.index[meta.site == "china"]
    cols = ["front", "side", "mean", "maximum"]
    scorecols = [k + "_score" for k in cols]

    def check(frame):
        z = frame[scorecols].copy()
        z.columns = cols
        assert z.apply(lambda v: v.between(0, 1).all()).all()
        assert np.allclose(z["mean"], (z.front + z.side) / 2, atol=1e-7)
        assert np.allclose(z.maximum, np.maximum(z.front, z.side))
        return z

    votes = []
    for i in range(1, 6):
        q = read6(a / f"china_{i}.csv")
        assert set(q.index) == set(ext)
        q = q.loc[ext]
        cut = (
            pd.read_csv(a / f"thresholds_{i}.csv", float_precision="round_trip")
            .iloc[0][cols]
            .astype(float)
        )
        for b in (x[x.fold == i], q):
            assert np.array_equal((check(b) > cut).astype(int).values, b[cols].values)
        votes.append((check(q) > 0.5).astype(int))
    binary = pd.concat([(check(x) > 0.5).astype(int), (sum(votes) >= 3).astype(int)])
    for method in ["mean", "maximum"]:
        t = meta[["site", "group", "truth"]].join(
            binary[["front", "side", method]].rename(columns={method: "pair"})
        )
        if method == "maximum":
            assert (t.pair >= t[["front", "side"]].max(axis=1)).all()
        nets[arch + "_" + method] = t
strategies.update(nets)
primary = []
reread = []
subsets = []
order = []
between = []
either = []
patterns = []
annotations = []
changes = []
fusion = []
for m, t in strategies.items():
    for (site, truth, front, side), q in t.groupby(["site", "truth", "front", "side"]):
        patterns.append(
            dict(
                model=m,
                site=site,
                truth=truth,
                front=front,
                side=side,
                n=len(q),
                positive=q.pair.sum(),
                negative=len(q) - q.pair.sum(),
            )
        )
    for group, q in t[t.site == "graz"].groupby("group"):
        pos = q.truth.iloc[0] == 1
        for view in ["front", "side", "pair", "either"]:
            y = q[view] if view != "either" else q[["front", "side"]].max(axis=1)
            correct = int((y == q.truth).sum())
            est, lo, hi = rate6(correct, len(y))
            annotations.append(
                dict(
                    model=m,
                    group=group,
                    view=view,
                    n=len(y),
                    correct=correct,
                    percent=est,
                    low=lo,
                    high=hi,
                )
            )
            if view in ["front", "side"]:
                changes.extend(performance(m, group + " " + view, q, y, q.pair))
    if m not in models:
        continue
    for site, q in t.groupby("site"):
        pos = q[q.truth == 1]
        for view in ["front", "side"]:
            primary.append(
                compare(m, site + " " + view, "Sensitivity", pos[view], pos.pair)
            )
        either.extend(performance(m, site, q, q.pair, q[["front", "side"]].max(axis=1)))
        for net, z in nets.items():
            between.extend(
                performance(m, site + " " + net, q, q.pair, z.loc[q.index, "pair"])
            )
    s = models[m][1].copy()
    front = s.index_view.eq("front")
    for label, mask in [("all", s.truth.eq(1)), ("front", front), ("side", ~front)] + [
        (grp, s.group.eq(grp)) for grp in ["both", "side_only", "front_only"]
    ]:
        q = s[mask & s.truth.eq(1) & s.initial.eq(1)]
        (reread if label == "all" else subsets).append(
            compare(m, label, "Loss", 1 - q["repeat"], 1 - q.pair)
        )
    s["front_first"] = s.pair.where(front, s.reverse)
    s["side_first"] = s.reverse.where(front, s.pair)
    for k in ["front_first", "side_first"]:
        score_table(m, "graz_subset", k, "binary", s.truth, s[k])
    for u, v in [
        ("pair", "reverse"),
        ("front_first", "side_first"),
        ("pair", "structured"),
        ("initial", "repeat"),
    ]:
        label = u + " vs " + v
        order.extend(performance(m, label, s, s[u], s[v]))
        order.append(compare(m, label, "Accuracy", s[u] == s.truth, s[v] == s.truth))
        order.append(compare(m, label, "Positive call", s[u], s[v]))
for arch in arches:
    for site, q in nets[arch + "_mean"].groupby("site"):
        fusion.extend(
            performance(
                arch, site, q, q.pair, nets[arch + "_maximum"].loc[q.index, "pair"]
            )
        )
for key, rows, n in [
    ("single_to_pair", primary, 12),
    ("repeat_loss", reread, 3),
    ("repeat_subgroups", subsets, 15),
    ("order_structured", order, 48),
    ("networks_vs_paired", between, 36),
    ("independent_rule", either, 9),
    ("annotation_changes", changes, 56),
    ("mean_vs_maximum", fusion, 6),
]:
    assert len(rows) == n, (key, len(rows))
    report(key, rows)
put("patterns", pd.DataFrame(patterns))
put("annotation_performance", pd.DataFrame(annotations))
put("all_metrics", pd.DataFrame(metrics))
assert all(sha(a) == hashes[str(a.relative_to(root))] for a in sources)
print("Results", out)
