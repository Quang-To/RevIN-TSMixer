"""
run_exog_ablation.py
====================
Ablation ngoại sinh cho S6: TSMixer có thực sự khai thác được biến Promotion khi tín hiệu đủ mạnh không?

Thiết kế
--------
* DGP: S6 với cường độ beta ∈ {0, yếu, vừa, mạnh}. beta = 0 trùng hoàn toàn S1 (cùng nhiễu theo seed) -> đối chứng âm.
  beta là tỷ lệ tín hiệu/nhiễu innovation trong giai đoạn đánh giá (exog_scale='constant').
* Nhánh (cùng kiến trúc TSMixer, LayerNorm thời gian x kênh như bài báo gốc):
    tsmixer@none        chỉ Quantity (không feature)
    tsmixer@promo       Quantity + PromotionAmount thô           <- câu hỏi chính
    tsmixer@shuffled    promo bị hoán vị theo thời gian           <- placebo (thêm kênh nhưng không có thông tin)
    tsmixer@driver      Quantity + g(z) đúng dạng DGP             <- tách 'có thông tin' vs 'học biểu diễn'
    tsmixer@promo-trev  như promo nhưng RevIN chỉ trên target     <- chẩn đoán RevIN trên kênh exog
    tsmixer             top-6 exog (hành vi cũ)                   <- tham chiếu
    nbeats              đơn biến                                   <- tham chiếu
  cùng Oracle-full (biết DGP) và Oracle-blind (biết DGP trừ driver) -> headroom.
* HPO: mỗi nhánh tune MỘT lần ở beta_tune trên tuning seeds (rời rạc với eval seeds), đóng băng cho mọi beta.
* Đánh giá: mỗi (eval seed, beta) sinh 1 realization; mọi nhánh huấn luyện lại từ đầu trên cùng realization (ghép cặp).
* Chỉ số:
    FGC(beta) = [L_none - L_arm] / [L_blind - L_full]   (tỷ lệ headroom thu được; 0 = không dùng, 1 = như Oracle)
    Delta_arm(beta) = L_arm(beta) - L_arm(0)            (chi phí của tín hiệu mà mô hình không giải thích được)
    Wilcoxon ghép cặp + Holm, effect size rank-biserial, win rate.

Ví dụ:
    python run_exog_ablation.py --n_eval_seeds 100 --n_trials 50 --n_jobs 14
    python run_exog_ablation.py --analyze_only --output_dir results/exog_ablation
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import scipy.stats as stats
from joblib import Parallel, delayed

DEFAULT_ARMS = ("tsmixer@none,tsmixer@promo,tsmixer@shuffled,tsmixer@driver,"
                "tsmixer@promo-trev,tsmixer,nbeats")
REFERENCE_ARM = "tsmixer@none"
ORACLE_FULL, ORACLE_BLIND = "oracle_full", "oracle_blind"
BETA_LABELS = {0.0: "đối chứng", 0.25: "rất yếu", 0.5: "yếu", 1.0: "vừa", 2.0: "mạnh"}
# (arm_a, arm_b, ý nghĩa) — kiểm định L_a vs L_b ghép cặp theo seed
CONTRASTS = [
    ("tsmixer@promo", "tsmixer@none", "Promo có giúp TSMixer không?"),
    ("tsmixer@promo", "tsmixer@shuffled", "Lợi ích đến từ thông tin, không phải thêm kênh?"),
    ("tsmixer@driver", "tsmixer@promo", "Biểu diễn đúng dạng DGP có tốt hơn promo thô?"),
    ("tsmixer@promo-trev", "tsmixer@promo", "Bỏ RevIN trên kênh exog có giúp?"),
    ("tsmixer@promo", "nbeats", "TSMixer+Promo vs N-BEATS đơn biến"),
    ("tsmixer", "tsmixer@promo", "Top-6 exog (cũ) vs chỉ Promo"),
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Ablation ngoại sinh S6 cho TSMixer (quét cường độ beta).")
    p.add_argument("--arms", default=DEFAULT_ARMS)
    p.add_argument("--betas", default="0,0.25,0.5,1,2")
    p.add_argument("--tune_beta", type=float, default=1.0)
    p.add_argument("--tuning_seeds", default="1000,1001,1002")
    p.add_argument("--n_eval_seeds", type=int, default=100)
    p.add_argument("--eval_seed_start", type=int, default=0)
    p.add_argument("--n_trials", type=int, default=50)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--exog_scale", choices=["constant", "sigma_t"], default="constant")
    p.add_argument("--promo_source", choices=["real", "synthetic"], default="real")
    p.add_argument("--exog_lag", type=int, default=1)
    p.add_argument("--noise_scale", type=float, default=1.0)
    p.add_argument("--tsmixer_norm", choices=["layer", "layer2d"], default="layer2d")
    p.add_argument("--n_jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--output_dir", default="results/exog_ablation")
    p.add_argument("--analyze_only", action="store_true", help="Chỉ phân tích lại seed_results.csv đã có.")
    return p.parse_args(argv)


def _quiet_worker(tsmixer_norm: str):
    warnings.filterwarnings("ignore")
    import torch
    import optuna
    torch.set_num_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    import run_simulation_benchmark as rb
    rb.TSMIXER_NORM = tsmixer_norm
    return rb


def _load_base(args):
    from src.data.simulate import BASE_DATA_PATH, get_base_statistics
    df_base = pd.read_csv(BASE_DATA_PATH)
    return df_base, get_base_statistics(df_base)


def _sim_kwargs(args, beta: float) -> dict:
    return {"noise_scale": args.noise_scale, "exog_beta": float(beta), "exog_lag": args.exog_lag,
            "exog_scale": args.exog_scale, "promo_source": args.promo_source}


# ------------------------------------------------------------------------------------------------
# Giai đoạn 1: HPO (song song theo nhánh)
# ------------------------------------------------------------------------------------------------
def _hpo_worker(arm: str, args) -> tuple[str, dict, float]:
    rb = _quiet_worker(args.tsmixer_norm)
    df_base, bs = _load_base(args)
    logger = logging.getLogger(f"hpo.{arm}")
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    seeds = [int(s) for s in args.tuning_seeds.split(",")]
    params, val, _ = rb.robust_multi_seed_hpo("s6", arm, seeds, df_base, bs, args.n_trials, args.epochs,
                                              args.patience, logger, sim_kwargs=_sim_kwargs(args, args.tune_beta))
    return arm, params, val


def run_hpo(args, arms: list[str], out: Path) -> dict:
    path = out / "hpo_best_params.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [a for a in arms if a not in cache]
    if todo:
        print(f"[HPO] {len(todo)} nhánh x {args.n_trials} trials x {len(args.tuning_seeds.split(','))} seeds "
              f"(beta_tune={args.tune_beta}) ...", flush=True)
        t0 = time.time()
        res = Parallel(n_jobs=min(args.n_jobs, len(todo)))(delayed(_hpo_worker)(a, args) for a in todo)
        for arm, params, val in res:
            cache[arm] = {"params": params, "mean_val_pinball": val}
            print(f"   {arm:22} val={val:.4f} params={params}")
        path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[HPO] xong sau {time.time() - t0:,.0f}s", flush=True)
    else:
        print("[HPO] dùng cache hpo_best_params.json")
    return {a: cache[a]["params"] for a in arms}


# ------------------------------------------------------------------------------------------------
# Giai đoạn 2: đánh giá (song song theo (seed, beta); mọi nhánh trên cùng realization)
# ------------------------------------------------------------------------------------------------
def _eval_worker(seed: int, beta: float, arms: list[str], params: dict, args) -> list[dict]:
    rb = _quiet_worker(args.tsmixer_norm)
    from src.data.simulate import simulate_by_key
    from src.data.oracle import OracleDGP
    from src.models.InventoryModel.InventoryModel import DEFAULT_QUANTILE_LEVELS
    from src.utils.metrics import compute_inventory_metrics, quantile_forecast_metrics, calibration_coverage
    import config

    df_base, bs = _load_base(args)
    meta = {}
    y, _ = simulate_by_key("s6", df_base, len(df_base), bs, seed=seed, meta=meta, **_sim_kwargs(args, beta))
    yt = y[96:]
    qn = [f"P{int(round(q * 100))}" for q in DEFAULT_QUANTILE_LEVELS]
    rows = []
    for name, path in ((ORACLE_FULL, OracleDGP.forecast_path(meta, DEFAULT_QUANTILE_LEVELS)),
                       (ORACLE_BLIND, OracleDGP.forecast_path_blind(meta, DEFAULT_QUANTILE_LEVELS, seed=seed))):
        yq = np.column_stack([path[q][96:] for q in qn])
        tc, _ = compute_inventory_metrics(yt, yq, holding_cost=config.HOLDING_COST, shortage_cost=config.SHORTAGE_COST,
                                          ordering_cost=config.ORDERING_COST, lead_time=config.LEAD_TIME)
        cov = calibration_coverage(yq, yt)
        rows.append({"seed": seed, "beta": beta, "arm": name, "pinball": float(quantile_forecast_metrics(yq, yt)["PinballLoss"]),
                     "total_cost": float(tc), "cov90": cov.get("interval_coverage_P5_P95", np.nan), "best_epoch": 0})
    df_exog = rb.exog_frame(df_base, meta)
    for arm in arms:
        r = rb.train_and_eval_single_seed(arm, params[arm], y, df_exog, seed=seed,
                                          epochs=args.epochs, patience=args.patience)
        rows.append({"seed": seed, "beta": beta, "arm": arm, "pinball": r["pinball"], "total_cost": r["total_cost"],
                     "cov90": r["cov90"], "best_epoch": r["best_epoch"], "mae": r["mae"]})
    return rows


def run_eval(args, arms: list[str], params: dict, out: Path) -> pd.DataFrame:
    path = out / "seed_results.csv"
    betas = [float(b) for b in args.betas.split(",")]
    seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.n_eval_seeds))
    tuning = {int(s) for s in args.tuning_seeds.split(",")}
    if tuning & set(seeds):
        raise ValueError(f"Rò rỉ seed: tuning ∩ eval = {tuning & set(seeds)}")

    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["seed", "beta", "arm"])
    need = set(arms) | {ORACLE_FULL, ORACLE_BLIND}
    have = done.groupby(["seed", "beta"])["arm"].apply(set).to_dict() if len(done) else {}
    tasks = [(s, b) for b in betas for s in seeds if not need <= have.get((s, b), set())]
    if have:
        # bỏ các dòng dở dang của task sẽ chạy lại
        redo = set(tasks)
        done = done[[(s, b) not in redo for s, b in zip(done["seed"], done["beta"])]]
        done.to_csv(path, index=False)
    print(f"[EVAL] {len(tasks)} task (seed x beta) x {len(arms)} nhánh, n_jobs={args.n_jobs} ...", flush=True)
    t0, n_done = time.time(), 0
    gen = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
        delayed(_eval_worker)(s, b, arms, params, args) for s, b in tasks)
    for rows in gen:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists() or path.stat().st_size == 0, index=False)
        n_done += 1
        if n_done % 20 == 0 or n_done == len(tasks):
            el = time.time() - t0
            print(f"   {n_done}/{len(tasks)} task | {el:,.0f}s | ETA {el / n_done * (len(tasks) - n_done):,.0f}s", flush=True)
    return pd.read_csv(path)


# ------------------------------------------------------------------------------------------------
# Giai đoạn 3: phân tích
# ------------------------------------------------------------------------------------------------
def _ci(a: np.ndarray, conf=0.95):
    a = np.asarray(a, float)
    m = a.mean()
    if len(a) < 2:
        return m, m, m
    h = stats.sem(a) * stats.t.ppf((1 + conf) / 2, len(a) - 1)
    return m, m - h, m + h


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return {"mean_diff": 0.0, "p": 1.0, "rank_biserial": 0.0, "win_rate_a": 0.0}
    w = stats.wilcoxon(d, zero_method="wilcox")
    nz = d[d != 0]
    r = stats.rankdata(np.abs(nz))
    rb = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()   # >0: a tệ hơn b
    return {"mean_diff": float(d.mean()), "p": float(w.pvalue), "rank_biserial": float(rb),
            "win_rate_a": float(np.mean(d < 0) * 100)}


def _holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def analyze(df: pd.DataFrame, out: Path, n_boot: int = 2000) -> dict:
    piv = df.pivot_table(index=["beta", "seed"], columns="arm", values="pinball")
    piv_tc = df.pivot_table(index=["beta", "seed"], columns="arm", values="total_cost")
    betas = sorted(piv.index.get_level_values(0).unique())
    arms = [a for a in piv.columns if a not in (ORACLE_FULL, ORACLE_BLIND)]
    rng = np.random.default_rng(0)

    # 1) Tóm tắt
    summ = []
    for b in betas:
        for a in [ORACLE_FULL, ORACLE_BLIND] + arms:
            v, c = piv.loc[b][a].dropna(), piv_tc.loc[b][a].dropna()
            m, lo, hi = _ci(v.values)
            summ.append({"beta": b, "arm": a, "n_seeds": len(v), "pinball_mean": m, "pinball_lo": lo, "pinball_hi": hi,
                         "tc_mean": c.mean(), "cov90_mean": df[(df.beta == b) & (df.arm == a)]["cov90"].mean()})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    # 2) FGC + Delta (diff-in-diff theo seed so với beta=0)
    fgc_rows = []
    base0 = piv.loc[betas[0]] if betas[0] == 0 else None
    for b in betas:
        P = piv.loc[b].dropna()
        head = (P[ORACLE_BLIND] - P[ORACLE_FULL]).values
        for a in arms:
            gain = (P[REFERENCE_ARM] - P[a]).values
            row = {"beta": b, "arm": a, "headroom": head.mean(), "gain_vs_none": gain.mean()}
            if b > 0 and head.mean() > 0:
                row["FGC"] = gain.mean() / head.mean()
                idx = rng.integers(0, len(P), size=(n_boot, len(P)))
                boots = gain[idx].mean(1) / head[idx].mean(1)
                row["FGC_lo"], row["FGC_hi"] = np.percentile(boots, [2.5, 97.5])
            if base0 is not None:
                common = P.index.intersection(base0.index)
                d_arm = P.loc[common, a] - base0.loc[common, a]
                d_bl = P.loc[common, ORACLE_BLIND] - base0.loc[common, ORACLE_BLIND]
                row["delta_vs_beta0"], row["delta_lo"], row["delta_hi"] = _ci(d_arm.values)
                row["delta_blind_vs_beta0"] = d_bl.mean()
            fgc_rows.append(row)
    fgc = pd.DataFrame(fgc_rows)
    fgc.to_csv(out / "fgc_delta.csv", index=False, encoding="utf-8-sig")

    # 3) Kiểm định ghép cặp + Holm trên toàn bộ họ (contrast x beta)
    tests = []
    for b in betas:
        P = piv.loc[b].dropna()
        for a1, a2, q in CONTRASTS:
            if a1 in P and a2 in P:
                tests.append({"beta": b, "contrast": f"{a1} vs {a2}", "question": q, **_wilcoxon(P[a1].values, P[a2].values)})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = _holm(tests["p"].values)
        tests["sig"] = np.where(tests["p_holm"] < 0.05, np.where(tests["mean_diff"] < 0, "A tốt hơn", "A tệ hơn"), "ns")
    tests.to_csv(out / "paired_tests.csv", index=False, encoding="utf-8-sig")

    verdict = _verdict(betas, tests, fgc)
    _plots(summ, fgc, arms, out)
    return {"summary": summ, "fgc": fgc, "tests": tests, "verdict": verdict}


def _verdict(betas, tests, fgc) -> list[str]:
    def t(b, c):
        r = tests[(tests.beta == b) & (tests.contrast == c)]
        return r.iloc[0] if len(r) else None
    lines = []
    strong = max(betas)
    mid = 1.0 if 1.0 in betas else sorted(betas)[len(betas) // 2]
    c1 = t(strong, "tsmixer@promo vs tsmixer@none")
    c1m = t(mid, "tsmixer@promo vs tsmixer@none")
    c2 = t(strong, "tsmixer@promo vs tsmixer@shuffled")
    c0 = t(0.0, "tsmixer@promo vs tsmixer@none") if 0.0 in betas else None
    f = fgc[fgc.arm == "tsmixer@promo"].dropna(subset=["FGC"]).sort_values("beta")

    def ok(r, want_better=True):
        return r is not None and r["p_holm"] < 0.05 and ((r["mean_diff"] < 0) == want_better)

    r1 = ok(c1)
    r1m = ok(c1m)
    r2 = ok(c2)
    r3 = c0 is not None and not ok(c0, want_better=False)
    r4 = len(f) >= 2 and bool(np.all(np.diff(f["FGC"].values) >= -0.05))
    lines.append(f"- R1 Promo < None ở mức mạnh (beta={strong}): {'ĐẠT' if r1 else 'KHÔNG ĐẠT'}"
                 + (f" (Δ={c1['mean_diff']:+,.0f}, p_holm={c1['p_holm']:.2g})" if c1 is not None else ""))
    lines.append(f"- R1' Promo < None ở mức vừa (beta={mid}): {'ĐẠT' if r1m else 'KHÔNG ĐẠT'}"
                 + (f" (Δ={c1m['mean_diff']:+,.0f}, p_holm={c1m['p_holm']:.2g})" if c1m is not None else ""))
    lines.append(f"- R2 Promo < Shuffled (placebo) ở mức mạnh: {'ĐẠT' if r2 else 'KHÔNG ĐẠT'}"
                 + (f" (Δ={c2['mean_diff']:+,.0f}, p_holm={c2['p_holm']:.2g})" if c2 is not None else ""))
    lines.append(f"- R3 Thêm kênh promo không gây hại khi beta=0: {'ĐẠT' if r3 else 'KHÔNG ĐẠT'}"
                 + (f" (Δ={c0['mean_diff']:+,.0f}, p_holm={c0['p_holm']:.2g})" if c0 is not None else ""))
    lines.append(f"- R4 FGC tăng (gần) đơn điệu theo beta: {'ĐẠT' if r4 else 'KHÔNG ĐẠT'}"
                 + (" (" + ", ".join(f"β={b:g}: {v:.2f}" for b, v in zip(f.beta, f.FGC)) + ")" if len(f) else ""))
    final = r1 and r2 and r3
    lines.append("")
    lines.append("**Kết luận:** " + ("TSMixer KHAI THÁC được Promotion khi tín hiệu đủ mạnh (R1, R2, R3 đạt)."
                                     if final else
                                     "CHƯA đủ bằng chứng rằng TSMixer khai thác được Promotion (ít nhất một trong R1/R2/R3 không đạt)."))
    return lines


def _plots(summ: pd.DataFrame, fgc: pd.DataFrame, arms: list[str], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Bảng màu phân loại cố định theo thực thể (đã kiểm định CVD), marker là mã hóa phụ.
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    order = [a for a in DEFAULT_ARMS.split(",") if a in arms] + [a for a in arms if a not in DEFAULT_ARMS.split(",")]
    style = {a: (palette[i % 7], markers[i % 7]) for i, a in enumerate(order)}
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"

    def _axes(ax):
        ax.grid(True, axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(ink2)
        ax.tick_params(colors=ink2)

    # Hình 1: Pinball theo beta
    fig, ax = plt.subplots(figsize=(9, 5.5))
    _axes(ax)
    for a, ls in ((ORACLE_BLIND, "--"), (ORACLE_FULL, ":")):
        s = summ[summ.arm == a].sort_values("beta")
        ax.plot(s.beta, s.pinball_mean, ls, color=ink2, lw=1.5, label=a.replace("_", "-").title())
        ax.annotate(a.replace("_", "-"), (s.beta.iloc[-1], s.pinball_mean.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=ink2)
    for a in order:
        s = summ[summ.arm == a].sort_values("beta")
        c, mk = style[a]
        ax.fill_between(s.beta, s.pinball_lo, s.pinball_hi, color=c, alpha=0.12, lw=0)
        ax.plot(s.beta, s.pinball_mean, "-", color=c, lw=2, marker=mk, ms=7, mec="white", mew=1.2, label=a)
        ax.annotate(a, (s.beta.iloc[-1], s.pinball_mean.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=ink)
    ax.set_xlabel("β (cường độ tín hiệu promo, đơn vị σ_post)", color=ink)
    ax.set_ylabel("Pinball loss trên test (mean ± 95% CI)", color=ink)
    ax.set_title("S6: Pinball theo cường độ tín hiệu ngoại sinh", color=ink, loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig_pinball_vs_beta.png", dpi=200)
    plt.close(fig)

    # Hình 2: FGC theo beta (chỉ nhánh TSMixer có feature)
    f = fgc.dropna(subset=["FGC"])
    fig, ax = plt.subplots(figsize=(9, 5))
    _axes(ax)
    ax.axhline(0, color=ink2, lw=1)
    ax.axhline(1, color=ink2, lw=1, ls=":")
    ax.annotate("Oracle (FGC = 1)", (f.beta.min(), 1), xytext=(0, 4), textcoords="offset points", fontsize=8, color=ink2)
    for a in order:
        if a == REFERENCE_ARM:
            continue
        s = f[f.arm == a].sort_values("beta")
        if s.empty:
            continue
        c, mk = style[a]
        ax.errorbar(s.beta, s.FGC, yerr=[s.FGC - s.FGC_lo, s.FGC_hi - s.FGC], color=c, lw=2, marker=mk, ms=7,
                    mec="white", mew=1.2, capsize=3, label=a)
        ax.annotate(a, (s.beta.iloc[-1], s.FGC.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=ink)
    ax.set_xlabel("β (cường độ tín hiệu promo)", color=ink)
    ax.set_ylabel("FGC = (L_none − L_arm) / (L_blind − L_full)", color=ink)
    ax.set_title("Tỷ lệ headroom ngoại sinh thu được so với TSMixer không feature (bootstrap 95% CI)",
                 color=ink, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out / "fig_fgc_vs_beta.png", dpi=200)
    plt.close(fig)


def write_report(res: dict, args, params: dict | None, out: Path):
    s, f, t = res["summary"], res["fgc"], res["tests"]
    L = ["# Ablation ngoại sinh S6: TSMixer có khai thác được Promotion?", ""]
    L += [f"- Thời điểm: {time.strftime('%Y-%m-%d %H:%M')}",
          f"- DGP: S6, exog_scale=`{args.exog_scale}`, promo_source=`{args.promo_source}`, lag={args.exog_lag}, "
          f"noise_scale={args.noise_scale}; β = {args.betas} (β=0 ≡ S1)",
          f"- TSMixer norm: `{args.tsmixer_norm}`; HPO một lần ở β={args.tune_beta}, tuning seeds {args.tuning_seeds}, "
          f"{args.n_trials} trials; eval seeds: {s.n_seeds.max()} / β",
          "- Oracle-blind: biết DGP trừ giá trị driver tại t (thay bằng phân phối biên) → headroom = L_blind − L_full.", ""]
    L += ["## Quy tắc kết luận", ""] + res["verdict"] + [""]
    L += ["## Pinball trên test (mean [95% CI])", ""]
    tab = s.assign(cell=lambda d: d.apply(lambda r: f"{r.pinball_mean:,.0f} [{r.pinball_lo:,.0f}, {r.pinball_hi:,.0f}]", axis=1))
    w = tab.pivot(index="arm", columns="beta", values="cell")
    w = w.reindex([ORACLE_FULL, ORACLE_BLIND] + [a for a in w.index if a not in (ORACLE_FULL, ORACLE_BLIND)])
    L.append("| Nhánh | " + " | ".join(f"β={b:g} ({BETA_LABELS.get(b, '')})" for b in w.columns) + " |")
    L.append("|---" * (len(w.columns) + 1) + "|")
    for a, r in w.iterrows():
        L.append(f"| {a} | " + " | ".join(r.values) + " |")
    L += ["", "## FGC và Δ so với β=0", "",
          "| β | Nhánh | Headroom | Gain vs none | FGC [95% CI] | Δ vs β=0 [95% CI] | Δ Oracle-blind |",
          "|---|---|---|---|---|---|---|"]
    for _, r in f.iterrows():
        fg = f"{r.FGC:.2f} [{r.FGC_lo:.2f}, {r.FGC_hi:.2f}]" if pd.notna(r.get("FGC")) else "—"
        dl = f"{r.delta_vs_beta0:+,.0f} [{r.delta_lo:+,.0f}, {r.delta_hi:+,.0f}]" if pd.notna(r.get("delta_vs_beta0")) else "—"
        L.append(f"| {r.beta:g} | {r.arm} | {r.headroom:,.0f} | {r.gain_vs_none:+,.0f} | {fg} | {dl} | "
                 f"{r.get('delta_blind_vs_beta0', np.nan):+,.0f} |")
    L += ["", "## Kiểm định Wilcoxon ghép cặp (Holm trên toàn họ)", "",
          "Δ = L_A − L_B (âm: A tốt hơn). r_rb = rank-biserial (âm: A tốt hơn).", "",
          "| β | A vs B | Câu hỏi | Δ | Win A (%) | r_rb | p | p_holm | Kết luận |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r.beta:g} | {r.contrast} | {r.question} | {r.mean_diff:+,.0f} | {r.win_rate_a:.0f} | "
                 f"{r.rank_biserial:+.2f} | {r.p:.2g} | {r.p_holm:.2g} | {r.sig} |")
    if params:
        L += ["", "## Siêu tham số (HPO)", "", "```json", json.dumps(params, indent=1, ensure_ascii=False), "```"]
    L += ["", "![Pinball vs beta](fig_pinball_vs_beta.png)", "", "![FGC vs beta](fig_fgc_vs_beta.png)", ""]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.analyze_only and (out / "config.json").exists():
        saved = json.loads((out / "config.json").read_text(encoding="utf-8"))
        args = argparse.Namespace(**{**saved, "analyze_only": True, "n_boot": args.n_boot})
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if REFERENCE_ARM not in arms:
        raise ValueError(f"Cần nhánh tham chiếu {REFERENCE_ARM}")
    rb = _quiet_worker(args.tsmixer_norm)
    for a in arms:
        rb.parse_model_spec(a)  # kiểm tra cú pháp sớm
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")

    params = None
    if not args.analyze_only:
        params = run_hpo(args, arms, out)
        run_eval(args, arms, params, out)
    elif (out / "hpo_best_params.json").exists():
        params = {a: v["params"] for a, v in json.loads((out / "hpo_best_params.json").read_text(encoding="utf-8")).items()}
    df = pd.read_csv(out / "seed_results.csv")
    res = analyze(df, out, n_boot=args.n_boot)
    write_report(res, args, params, out)
    print("\n".join(res["verdict"]))
    print(f"\n[OK] Báo cáo: {(out / 'report.md').resolve()}")


if __name__ == "__main__":
    main()
