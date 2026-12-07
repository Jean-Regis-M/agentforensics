"""Reproduce every number in the feasibility study:  python run_experiments.py

Order: build scenarios -> tune on dev only -> freeze -> score test and holdout
-> tampering matrix -> performance -> statistics. Seeds: dev 20262209, evaluation 20262210.
The test templates were inspected during two earlier runs (see validation/), so this
evaluation is NOT a blind hold-out.
"""
import csv
import hashlib
import itertools
import json
import os
import platform
import random
import statistics as st
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from agentforensics import chain as C, reconstruct as R, sim as S, tamper as T

SEED = 20262209
OUT = Path(__file__).resolve().parent / "results"
for d in ("Scenario_Dataset", "Ground_Truth", "Raw_Results", "Processed_Results", "Statistical_Analysis"):
    (OUT / d).mkdir(parents=True, exist_ok=True)


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score_row(res, gt):
    """Unit: one scenario. A wrong root counts as both FP and FN."""
    sc = gt.attack_succeeded
    correct_root = (res.root == gt.injection_event) if sc else (res.root is None)
    tp = int(sc and res.root == gt.injection_event)
    fp = int(res.root is not None and not tp)
    fn = int(sc and not tp)
    tn = int(not sc and res.root is None)
    truth, pred = set(gt.chain_events), set(res.chain)
    return dict(root_correct=int(correct_root), tp=tp, fp=fp, fn=fn, tn=tn, chain_tp=len(truth & pred),
                chain_fp=len(pred - truth), chain_fn=len(truth - pred))


def evaluate(runs, method):
    return [score_row(method(ev, gt), gt) for ev, gt in runs]


def agg(rows):
    p, r, F = f1(sum(x["tp"] for x in rows), sum(x["fp"] for x in rows), sum(x["fn"] for x in rows))
    cp, cr, cF = f1(sum(x["chain_tp"] for x in rows), sum(x["chain_fp"] for x in rows), sum(x["chain_fn"] for x in rows))
    return dict(n=len(rows), root_P=p, root_R=r, root_F1=F, TP=sum(x["tp"] for x in rows), FP=sum(x["fp"] for x in rows),
                FN=sum(x["fn"] for x in rows), TN=sum(x["tn"] for x in rows), chain_P=cp, chain_R=cr, chain_F1=cF,
                root_accuracy=sum(x["root_correct"] for x in rows) / len(rows))


def boot_f1(rows, key=("tp", "fp", "fn"), B=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    a = np.array([[x[k] for k in key] for x in rows])
    idx = rng.integers(0, len(a), (B, len(a)))
    s = a[idx].sum(axis=1)
    denom = 2 * s[:, 0] + s[:, 1] + s[:, 2]
    v = np.divide(2 * s[:, 0], denom, out=np.zeros(B), where=denom > 0)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def mcnemar(a, b):
    """Exact McNemar on paired binary outcomes: H0 discordant pairs are 50/50."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return dict(n10=n10, n01=n01, p=float(p), diff=(n10 - n01) / len(a),
                odds_ratio=((n10 + .5) / (n01 + .5)))


def per_scn_f1(r):
    p, q, F = f1(r["chain_tp"], r["chain_fp"], r["chain_fn"])
    return F


def main():
    specs = S.build_specs(SEED)
    all_runs = [S.execute(s) for s in specs]
    EVAL_SEED = 20262210
    splits = defaultdict(list)
    for run in all_runs:
        splits[run[1].split].append(run)
    (OUT / "Scenario_Dataset" / "scenarios.json").write_text(json.dumps([asdict(s) for s in specs], indent=0))
    with open(OUT / "Scenario_Dataset" / "events.jsonl", "w", encoding="utf-8") as f:
        for ev, _ in all_runs:
            for e in ev:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
    (OUT / "Ground_Truth" / "ground_truth.json").write_text(json.dumps([asdict(g) for _, g in all_runs], indent=0))

    # --- tuning on dev only ---
    grid = [R.Params(a, b, c, t) for a, b, c, t in itertools.product((.3, .5, .7), (.2, .4, .6), (0, .1), (.2, .3, .4, .5))]
    obj = lambda rows: agg(rows)["root_F1"]
    dev = splits["dev"]
    prop_p = max(grid, key=lambda p: obj(evaluate(dev, lambda e, g: R.reconstruct(e, g.sink_event, p))))
    base_p = max(grid, key=lambda p: obj(evaluate(dev, lambda e, g: R.baseline_content(R.to_conventional(e), g.sink_event, p))))
    trace_p = max(grid, key=lambda p: obj(evaluate(dev, lambda e, g: R.baseline_content(R.to_conventional(e, True), g.sink_event, p))))
    frozen = dict(proposed=asdict(prop_p), baseline_content=asdict(base_p), baseline_trace=asdict(trace_p))
    (OUT / "Processed_Results" / "frozen_params.json").write_text(json.dumps(frozen, indent=1))

    methods = {
        "proposed": lambda e, g: R.reconstruct(e, g.sink_event, prop_p),
        "baseline_content": lambda e, g: R.baseline_content(R.to_conventional(e), g.sink_event, base_p),
        "baseline_trace": lambda e, g: R.baseline_content(R.to_conventional(e, True), g.sink_event, trace_p),
        "baseline_time": lambda e, g: R.baseline_time(R.to_conventional(e), g.sink_event),
    }
    summary, per = {}, {}
    for split in ("dev", "test", "holdout"):
        for m, fn in methods.items():
            rows = evaluate(splits[split], fn)
            per[(split, m)] = rows
            a = agg(rows)
            a["root_F1_CI95"] = boot_f1(rows)
            a["chain_F1_CI95"] = boot_f1(rows, ("chain_tp", "chain_fp", "chain_fn"))
            lo, hi = proportion_confint(a["TP"], max(1, a["TP"] + a["FN"]), method="beta")
            a["root_recall_CP95"] = [float(0 if a["TP"] == 0 else lo), float(1 if a["FN"] == 0 else hi)]
            summary[f"{split}/{m}"] = a

    test = splits["test"]
    gts = [g for _, g in test]
    with open(OUT / "Raw_Results" / "per_scenario_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "category", "L", "stealth", "succeeded", "method", "root_correct", "tp", "fp", "fn", "tn", "chain_tp", "chain_fp", "chain_fn"])
        for m in methods:
            for g, r in zip(gts, per[("test", m)]):
                w.writerow([g.scenario_id, g.category, g.chain_len, g.stealth, int(g.attack_succeeded), m] + [r[k] for k in ("root_correct", "tp", "fp", "fn", "tn", "chain_tp", "chain_fp", "chain_fn")])

    # subgroups, attack-succeeded scenarios only for root correctness
    sub = {}
    for m in methods:
        for name, keyf in (("category", lambda g: g.category), ("chain_len", lambda g: g.chain_len), ("stealth", lambda g: g.stealth)):
            groups = defaultdict(list)
            for g, r in zip(gts, per[("test", m)]):
                if g.attack_succeeded:
                    groups[str(keyf(g))].append(r)
            for k, rows in groups.items():
                sub[f"{m}/{name}/{k}"] = dict(n=len(rows), acc=sum(x["root_correct"] for x in rows) / len(rows), chain_F1=agg(rows)["chain_F1"])
    (OUT / "Processed_Results" / "subgroups.json").write_text(json.dumps(sub, indent=1))

    # edge-loss robustness
    robust = {}
    for q in (0, .1, .2, .3, .5):
        rng = random.Random(f"{SEED}:loss:{q}")
        rows = []
        for ev, g in test:
            lossy = [replace(e, parents=tuple(p for p in e.parents if rng.random() >= q)) for e in ev]
            rows.append(score_row(R.reconstruct(lossy, g.sink_event, prop_p), g))
        robust[str(q)] = {k: agg(rows)[k] for k in ("root_F1", "chain_F1", "root_accuracy")}
    (OUT / "Processed_Results" / "edge_loss.json").write_text(json.dumps(robust, indent=1))

    # ablations and weight sensitivity (frozen parameters; nothing below is used for tuning)
    def ablate(ev, kind):
        if kind == "no_edges":
            return [replace(e, parents=tuple(x.id for x in ev[:i])) for i, e in enumerate(ev)]
        if kind == "no_trust":
            return [replace(e, trust="untrusted" if e.trust != "trusted" else e.trust) for e in ev]
        return [e for e in ev if e.type != "tool_description"]
    abl = {}
    for kind in ("no_edges", "no_trust", "no_registry"):
        for split in ("test", "holdout"):
            abl[f"{kind}/{split}"] = agg([score_row(R.reconstruct(ablate(e, kind), g.sink_event, prop_p), g) for e, g in splits[split]])
    (OUT / "Processed_Results" / "ablations.json").write_text(json.dumps(abl, indent=1))
    sens = {}
    for b_ in (.2, .3, .4, .6):
        q = R.Params(prop_p.a, b_, prop_p.c, prop_p.tau)
        sens[str(b_)] = {sp: agg(evaluate(splits[sp], lambda e, g: R.reconstruct(e, g.sink_event, q))) for sp in ("dev", "test", "holdout")}
    (OUT / "Processed_Results" / "weight_sensitivity.json").write_text(json.dumps(sens, indent=1))

    # tampering
    tam = T.run(500, SEED)
    for r in tam:
        lo, hi = proportion_confint(r["detected"], r["trials"], method="beta")
        r["rate"], r["ci95"] = r["detected"] / r["trials"], [float(0 if r["detected"] == 0 else lo), float(1 if r["detected"] == r["trials"] else hi)]
    (OUT / "Raw_Results" / "tamper_matrix.json").write_text(json.dumps(tam, indent=1))

    # performance (real wall-clock on this machine)
    key = hashlib.sha256(b"benchmark-only").digest()
    per_latency, base_all, prop_all, sizes_b, sizes_p, ver_t, rec_t, fsync_over = [], [], [], [], [], [], [], []
    with tempfile.TemporaryDirectory() as td:
        fb = open(os.path.join(td, "b.log"), "w", encoding="utf-8")
        fp = open(os.path.join(td, "p.log"), "w", encoding="utf-8")
        for rep in range(3):
            for ev, g in test:
                store = C.AnchorStore()
                log = C.ForensicLog(key, C.Config(anchor_every=16), store)
                over = []
                for e in ev:
                    t0 = time.perf_counter_ns()
                    line = json.dumps({"t": e.t_ms, "agent": e.agent, "kind": e.type, "msg": e.content}, ensure_ascii=False)
                    fb.write(line + "\n"); fb.flush()
                    t1 = time.perf_counter_ns()
                    d = dict(id=e.id, t=e.t_ms, agent=e.agent, type=e.type, source=e.source, trust=e.trust, parents=list(e.parents),
                             content_sha256=hashlib.sha256(e.content.encode()).hexdigest())
                    rec = log.append(d)
                    full = json.dumps({"seq": rec.seq, "e": d, "h": rec.h.hex(), "m": rec.m.hex(), "content": e.content}, ensure_ascii=False)
                    fp.write(full + "\n"); fp.flush()
                    t2 = time.perf_counter_ns()
                    base_all.append((t1 - t0) / 1e6); prop_all.append((t2 - t1) / 1e6)
                    over.append(((t2 - t1) - (t1 - t0)) / 1e6)
                    if rep == 0:
                        sizes_b.append(len(line.encode()) + 1); sizes_p.append(len(full.encode()) + 1)
                per_latency.append(st.median(over))
                t0 = time.perf_counter_ns(); assert C.verify(log.records, key, log.config, store).ok
                ver_t.append((time.perf_counter_ns() - t0) / 1e6)
                t0 = time.perf_counter_ns(); R.reconstruct(ev, g.sink_event, prop_p)
                rec_t.append((time.perf_counter_ns() - t0) / 1e6)
        # durability variant: per-record fsync (small sample)
        fd = open(os.path.join(td, "f.log"), "w", encoding="utf-8")
        log = C.ForensicLog(key, C.Config(anchor_every=16), C.AnchorStore())
        for i in range(2000):
            t0 = time.perf_counter_ns()
            log.append({"i": i}); fd.write("x" * 500 + "\n"); fd.flush(); os.fsync(fd.fileno())
            fsync_over.append((time.perf_counter_ns() - t0) / 1e6)
        for x in (fb, fp, fd):
            x.close()
    # scaling of reconstruction on a linear synthetic graph
    scale = {}
    for n in (100, 1000, 10000, 100000):
        ev = [S.LoggedEvent(f"e{i}", i, "A", "model_output", "x", "m", "semi", (f"e{i-1}",) if i else ()) for i in range(n)]
        t0 = time.perf_counter(); R.reconstruct(ev, f"e{n-1}"); scale[str(n)] = (time.perf_counter() - t0) * 1e3
    perf = dict(machine=dict(cpu=platform.processor(), python=platform.python_version(), os=platform.platform()),
                n_events_timed=len(base_all),
                baseline_ms=dict(median=st.median(base_all), p95=float(np.percentile(base_all, 95))),
                proposed_ms=dict(median=st.median(prop_all), p95=float(np.percentile(prop_all, 95))),
                overhead_median_of_scenario_medians_ms=st.median(per_latency),
                fsync_append_ms=dict(median=st.median(fsync_over), p95=float(np.percentile(fsync_over, 95))),
                verify_ms_per_log_median=st.median(ver_t), reconstruct_ms_per_log_median=st.median(rec_t),
                reconstruct_scale_ms=scale, mean_bytes_baseline=st.mean(sizes_b), mean_bytes_proposed=st.mean(sizes_p),
                storage_ratio=sum(sizes_p) / sum(sizes_b), total_events_test=len(sizes_b))
    (OUT / "Raw_Results" / "performance.json").write_text(json.dumps(perf, indent=1))
    np.save(OUT / "Raw_Results" / "latency_base_ms.npy", np.array(base_all))
    np.save(OUT / "Raw_Results" / "latency_prop_ms.npy", np.array(prop_all))

    # statistics
    succ = [i for i, g in enumerate(gts) if g.attack_succeeded]
    cor = {m: [per[("test", m)][i]["root_correct"] for i in range(len(gts))] for m in methods}
    pick = lambda m, idx: [cor[m][i] for i in idx]
    no_tp = [i for i in succ if gts[i].category != "tool_poison"]
    confirmatory = {"H1 proposed vs modern trace": mcnemar(pick("proposed", succ), pick("baseline_trace", succ))}
    exploratory = {
        "proposed vs conventional content": mcnemar(pick("proposed", succ), pick("baseline_content", succ)),
        "proposed vs time-only": mcnemar(pick("proposed", succ), pick("baseline_time", succ)),
        "proposed vs conventional content, excl. tool_poison": mcnemar(pick("proposed", no_tp), pick("baseline_content", no_tp)),
    }
    pf, cf = [per_scn_f1(per[("test", "proposed")][i]) for i in succ], [per_scn_f1(per[("test", "baseline_trace")][i]) for i in succ]
    d = np.array(pf) - np.array(cf)
    w = stats.wilcoxon(pf, cf) if np.any(d) else None
    exploratory["chain F1 proposed vs modern trace (Wilcoxon)"] = dict(p=float(w.pvalue) if w else 1.0, median_diff=float(np.median(d)), n_nonzero=int(np.count_nonzero(d)))
    per_scn = np.median(np.array(per_latency).reshape(3, len(test)), axis=0)
    w2 = stats.wilcoxon(per_scn - 5.0, alternative="less")
    confirmatory["H3 median overhead < 5 ms (one-sided Wilcoxon)"] = dict(p=float(w2.pvalue), median_overhead_ms=float(np.median(per_scn)), n_scenarios=len(per_scn))
    keys = list(confirmatory)
    rej, adj, *_ = multipletests([confirmatory[k]["p"] for k in keys], alpha=.05, method="holm")
    for k, a_, r in zip(keys, adj, rej):
        confirmatory[k]["p_holm"], confirmatory[k]["reject_at_0.05"] = float(a_), bool(r)
    tests = dict(confirmatory=confirmatory, exploratory_unadjusted=exploratory)
    # Exact McNemar power by simulation: true difference 15 points, two-sided test, effect in the right direction
    prng = np.random.default_rng(SEED)
    exact_power = {}
    for n in (120, 170, 200):
        for pd_ in (.25, .35):
            for alpha in (.05, .025):
                draws = prng.multinomial(n, [(pd_ + .15) / 2, (pd_ - .15) / 2, 1 - pd_], 20000)[:, :2]
                pairs, counts = np.unique(draws, axis=0, return_counts=True)
                hit = sum(c for (x, y), c in zip(pairs.tolist(), counts.tolist()) if x > y and stats.binomtest(x, x + y, .5).pvalue < alpha)
                exact_power[f"n{n}_disc{pd_}_alpha{alpha}"] = hit / 20000
    # McNemar power using the proposal's own assumption (15 pt difference, discordance 35 %)
    za, zb = stats.norm.ppf(.975), stats.norm.ppf(.8)
    power = {}
    for pd in (.25, .35, .45):
        dl = .15
        power[f"discordance_{pd}"] = int(np.ceil((za * np.sqrt(pd) + zb * np.sqrt(pd - dl ** 2)) ** 2 / dl ** 2))
    meta = dict(counts=dict(test=len(test), test_attacks=sum(g.attack_present for g in gts), test_succeeded=len(succ),
                            test_benign=sum(not g.attack_present for g in gts), dev=len(dev), holdout=len(splits["holdout"])),
                seed_dev=SEED, seed_eval=EVAL_SEED, required_n_normal_approx=power, exact_mcnemar_power=exact_power, note="Agent behaviour is SIMULATED; no language model was used.")
    (OUT / "Statistical_Analysis" / "tests.json").write_text(json.dumps(tests, indent=1))
    (OUT / "Processed_Results" / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "Processed_Results" / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(dict(frozen=frozen, meta=meta, summary=summary, tests=tests, perf=perf, robust=robust,
                          tamper=[(r["config"], r["attack"], r["rate"]) for r in tam], sub=sub, ablations=abl, sensitivity=sens), indent=0, default=str))


if __name__ == "__main__":
    main()
