"""Oracle forecasts for calibrated simulation scenarios."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

def innovation_quantile(innov: tuple, tau: float) -> float:
    kind, val = innov
    if kind == "t":
        nu = float(val)
        return float(stats.t.ppf(tau, nu) * np.sqrt((nu - 2.0) / nu))
    return float(np.quantile(val, tau, method="inverted_cdf"))


class OracleDGP:
    def __init__(self, df_base: pd.DataFrame | None = None):
        pass

    @staticmethod
    def forecast_path(meta: dict, quantiles: tuple = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)) -> dict:
        cm, sc = meta["cond_mean"], meta["scale"]
        out = {"mean": cm.copy()}
        for tau in quantiles:
            out[f"P{int(round(tau * 100))}"] = np.maximum(cm + sc * innovation_quantile(meta["innov"], tau), 0.0)
        return out

    @staticmethod
    def forecast_path_blind(meta: dict, quantiles: tuple = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95),
                            n_mc: int = 20000, seed: int = 0) -> dict:
        """Oracle 'mù ngoại sinh' (chỉ S6): biết toàn bộ DGP trừ giá trị driver tại t.
        Hiệu ứng a_t*g(z_{t-l}) bị thay bằng phân phối biên của a_t*g, nên phân vị là phân vị của
        scale_t*eps + a_t*D, D ~ phân phối thực nghiệm của g. Hiệu Pinball(blind) - Pinball(full) là
        lợi ích tối đa (headroom) mà thông tin promo có thể mang lại."""
        if "exog_amp" not in meta:
            return OracleDGP.forecast_path(meta, quantiles)
        rng = np.random.default_rng(seed)
        kind, val = meta["innov"]
        if kind == "t":
            nu = float(val)
            e = rng.standard_t(nu, size=n_mc) * np.sqrt((nu - 2.0) / nu)
        else:
            e = rng.choice(val, size=n_mc, replace=True)
        d = rng.choice(meta["driver_g"], size=n_mc, replace=True)
        cm = meta["cond_mean"] - meta["exog_amp"] * meta["driver_lagged"]
        sc, amp = meta["scale"], meta["exog_amp"]
        out = {"mean": cm.copy()}
        qs = np.asarray(quantiles)
        # Chỉ có ít cặp (scale_t, amp_t) khác nhau -> tính phân vị theo nhóm cho nhanh.
        pairs, inv = np.unique(np.column_stack([sc, amp]), axis=0, return_inverse=True)
        qtab = np.stack([np.quantile(s * e + a * d, qs) for s, a in pairs])   # (n_pairs, Q)
        qmat = np.maximum(cm[:, None] + qtab[inv.reshape(-1)], 0.0)
        for j, tau in enumerate(quantiles):
            out[f"P{int(round(tau * 100))}"] = qmat[:, j]
        return out