import numpy as np
import pandas as pd
import pytest
import torch

from src.data.simulate import BASE_DATA_PATH, get_base_statistics, simulate_by_key
from src.data.oracle import OracleDGP
from src.models.RevINNorm.RevINNorm import RevINMulti
from src.models.ForecastModel.TSMixer.ForecastModel import ForecastModel
from run_simulation_benchmark import parse_model_spec, prepare_dataloaders, exog_frame


@pytest.fixture(scope="module")
def base():
    df = pd.read_csv(BASE_DATA_PATH)
    return df, get_base_statistics(df)


def test_s6_beta0_equals_s1(base):
    df, bs = base
    y1, _ = simulate_by_key("s1", df, len(df), bs, seed=11)
    y6, _ = simulate_by_key("s6", df, len(df), bs, seed=11, exog_beta=0.0)
    np.testing.assert_allclose(y1, y6)


def test_s6_constant_amplitude_and_meta(base):
    df, bs = base
    meta = {}
    simulate_by_key("s6", df, len(df), bs, seed=1, meta=meta, exog_beta=2.0)
    np.testing.assert_allclose(meta["exog_amp"], 2.0 * bs["sigma_post"])
    assert meta["driver_lagged"][0] == 0.0
    np.testing.assert_allclose(meta["driver_lagged"][1:], meta["driver_g"][:-1])


def test_synthetic_promo_varies_by_seed(base):
    df, bs = base
    m1, m2 = {}, {}
    simulate_by_key("s6", df, len(df), bs, seed=1, meta=m1, promo_source="synthetic")
    simulate_by_key("s6", df, len(df), bs, seed=2, meta=m2, promo_source="synthetic")
    assert not np.allclose(m1["promo_raw"], m2["promo_raw"])


def test_blind_oracle_matches_full_when_beta0(base):
    df, bs = base
    meta = {}
    simulate_by_key("s6", df, len(df), bs, seed=3, meta=meta, exog_beta=0.0)
    f, b = OracleDGP.forecast_path(meta), OracleDGP.forecast_path_blind(meta, n_mc=50000)
    rel = np.abs(f["P50"][96:] - b["P50"][96:]) / bs["sigma_post"]
    assert rel.max() < 0.1


def test_parse_model_spec():
    assert parse_model_spec("tsmixer") == ("tsmixer", "top6", True)
    assert parse_model_spec("tsmixer@promo-trev") == ("tsmixer", "promo", False)
    assert parse_model_spec("nbeats") == ("nbeats", "none", True)
    with pytest.raises(ValueError):
        parse_model_spec("nbeats@promo")


def test_feature_sets_shapes(base):
    df, bs = base
    meta = {}
    y, _ = simulate_by_key("s6", df, len(df), bs, seed=4, meta=meta)
    for spec, f in [("tsmixer@none", 1), ("tsmixer@promo", 2), ("tsmixer@driver", 2), ("tsmixer", 7)]:
        *_, n_feat = prepare_dataloaders(y, exog_frame(df, meta), 12, 16, spec)
        assert n_feat == f


def test_revin_target_only_keeps_exog():
    x = torch.randn(4, 12, 3) * 5 + 3
    rv = RevINMulti(3, norm_exog=False)
    out = rv.normalize(x)
    torch.testing.assert_close(out[..., 1:], x[..., 1:])
    assert out[..., 0].mean().abs() < 1e-5


def test_layer2d_single_channel_not_degenerate():
    torch.manual_seed(0)
    m = ForecastModel(seq_length=12, ff_dim=16, dropout=0.0, n_block=2, n_features=1, norm="layer2d")
    x = torch.randn(8, 12, 1)
    out = m(x)
    assert out.std(dim=0).mean() > 0
