

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import shap
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
torch.set_num_threads(4)

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent
DATA_RAW      = BASE_DIR / "data" / "energy_dataset.csv"
DATA_CLEAN    = BASE_DIR / "data" / "energy_clean.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

TARGET       = "total_load_actual"
RANDOM_STATE = 42
SEEDS        = [42, 43, 44, 45, 46]     # five repeated runs (Chapter 3, Section 3.6)
LOOKBACK     = 24                        # 24-hour lookback window for sequence models
DEVICE       = torch.device("cpu")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load and clean the raw dataset
# ══════════════════════════════════════════════════════════════════════════════

def load_and_clean() -> pd.DataFrame:
    
    print("  Loading raw dataset...")
    df = pd.read_csv(DATA_RAW)
    df.columns = [
        c.strip().lower().replace(" ", "_").replace("-", "_").replace("/", "_")
        for c in df.columns
    ]
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    keep = [
        "time", "total_load_actual", "total_load_forecast",
        "price_actual", "price_day_ahead",
        "generation_fossil_gas", "generation_fossil_hard_coal",
        "generation_nuclear", "generation_solar",
        "generation_wind_onshore",
        "generation_hydro_run_of_river_and_poundage",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()

    for col in df.columns:
        if col != "time":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index("time")
    df = df.interpolate(method="time", limit=6).dropna()
    df = df.reset_index()

    df.to_csv(DATA_CLEAN, index=False)
    print(f"  Clean dataset: {len(df):,} rows  ({df['time'].min().date()} -> {df['time'].max().date()})")
    return df



# STEP 2 — Tabular feature engineering (Linear Regression, XGBoost, LightGBM)


def build_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Minimal feature set: hour, day-of-week, month, lag-1, lag-24."""
    out = df.copy()
    out["hour"]      = out["time"].dt.hour
    out["dayofweek"] = out["time"].dt.dayofweek
    out["month"]     = out["time"].dt.month
    out["lag_1"]     = out[TARGET].shift(1)
    out["lag_24"]    = out[TARGET].shift(24)
    return out


def build_enriched_features(df: pd.DataFrame) -> pd.DataFrame:
    
    out = df.copy()

    out["hour"]       = out["time"].dt.hour
    out["dayofweek"]  = out["time"].dt.dayofweek
    out["month"]      = out["time"].dt.month
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    for lag in [1, 2, 3, 24, 48, 168]:
        out[f"lag_{lag}"] = out[TARGET].shift(lag)

    for window in [24, 168]:
        roll = out[TARGET].shift(1).rolling(window)
        out[f"roll_mean_{window}"] = roll.mean()
        out[f"roll_std_{window}"]  = roll.std()
        out[f"roll_skew_{window}"] = roll.skew()
        out[f"roll_kurt_{window}"] = roll.kurt()

    out["sin_hour"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["cos_hour"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["sin_dow"]  = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["cos_dow"]  = np.cos(2 * np.pi * out["dayofweek"] / 7)

    out["hour_x_weekend"] = out["hour"] * out["is_weekend"]
    out["hour_x_dow"]     = out["hour"] * out["dayofweek"]

    exogenous_cols = [
        c for c in [
            "price_actual", "price_day_ahead", "generation_solar",
            "generation_wind_onshore", "generation_nuclear",
            "generation_fossil_gas",
            "generation_hydro_run_of_river_and_poundage",
        ]
        if c in out.columns
    ]
    for col in exogenous_cols:
        out[f"{col}_lag1"] = out[col].shift(1)

    return out


def chrono_split(df: pd.DataFrame, feature_cols: list, target: str = TARGET):
    """Chronological 70/15/15 split — prevents temporal data leakage."""
    df = df.dropna(subset=feature_cols + [target]).reset_index(drop=True)
    n         = len(df)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)
    X, y = df[feature_cols], df[target]
    return (
        X.iloc[:train_end],        y.iloc[:train_end],
        X.iloc[train_end:val_end], y.iloc[train_end:val_end],
        X.iloc[val_end:],          y.iloc[val_end:],
        df["time"].iloc[val_end:].reset_index(drop=True),
    )



# STEP 3 — Sequence datasets for LSTM / CNN-LSTM


def build_sequences(df: pd.DataFrame, feature_cols: list, target: str,
                    lookback: int = LOOKBACK):
    """
    Converts a tabular dataframe into overlapping sequence windows for
    recurrent models. Each sample is (lookback, n_features) -> scalar target.

    Reference: Kong et al. (2019); Kim and Cho (2019).
    """
    df = df.dropna(subset=feature_cols + [target]).reset_index(drop=True)
    values = df[feature_cols].values.astype(np.float32)
    target_vals = df[target].values.astype(np.float32)
    times = df["time"].values

    n = len(df) - lookback
    X = np.zeros((n, lookback, len(feature_cols)), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    seq_times = []
    for i in range(n):
        X[i] = values[i:i + lookback]
        y[i] = target_vals[i + lookback]
        seq_times.append(times[i + lookback])

    return X, y, np.array(seq_times)


def sequence_chrono_split(X, y, times):
    """Chronological 70/15/15 split for sequence arrays."""
    n = len(X)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)
    return (
        X[:train_end], y[:train_end],
        X[train_end:val_end], y[train_end:val_end],
        X[val_end:], y[val_end:],
        times[val_end:],
    )



# STEP 4 — PyTorch model definitions


class LSTMRegressor(nn.Module):
    
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2,
                            batch_first=True, dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class CNNLSTMRegressor(nn.Module):
   
    def __init__(self, n_features: int, hidden: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(16, hidden, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def forward(self, x):
        # x: (batch, lookback, features) -> conv expects (batch, features, lookback)
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_torch_model(model_cls, X_train, y_train, X_val, y_val, X_test,
                      seed: int, epochs: int = 6, batch_size: int = 512,
                      lr: float = 0.003):
    
    torch.manual_seed(seed)
    np.random.seed(seed)

    # standardise features and target using train statistics only
    n_feat = X_train.shape[2]
    x_mean = X_train.reshape(-1, n_feat).mean(axis=0)
    x_std  = X_train.reshape(-1, n_feat).std(axis=0) + 1e-6
    y_mean = y_train.mean()
    y_std  = y_train.std() + 1e-6

    def scale_X(X): return (X - x_mean) / x_std
    def scale_y(y): return (y - y_mean) / y_std
    def unscale_y(y): return y * y_std + y_mean

    Xtr = torch.tensor(scale_X(X_train))
    ytr = torch.tensor(scale_y(y_train))
    Xva = torch.tensor(scale_X(X_val))
    yva = torch.tensor(scale_y(y_val))
    Xte = torch.tensor(scale_X(X_test))

    model = model_cls(n_feat).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    lossfn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state    = None
    patience, bad_epochs = 3, 0

    n = len(Xtr)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            pred = model(Xtr[idx])
            loss = lossfn(pred, ytr[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(Xva)
            val_loss = lossfn(val_pred, yva).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred_scaled = model(Xte).numpy()
    test_pred = unscale_y(test_pred_scaled)

    return test_pred, model



# STEP 5 — Metrics


def compute_metrics(y_true, y_pred) -> dict:
    
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return {"rmse": rmse, "mae": mae, "mape": mape}



# STEP 6 — Train and evaluate one (model x feature-set) combination,
#          repeated across 5 seeds for statistical significance testing

def train_eval_tabular_seed(model_name, X_train, y_train, X_test, y_test, seed):
    """
    Trains one tabular model (Linear Regression, XGBoost, LightGBM) using a
    bootstrap resample of the training set (seeded), then evaluates on the
    fixed held-out test set. Bootstrap resampling induces the run-to-run
    variability needed for the paired t-test, since Linear Regression is
    otherwise fully deterministic.
    """
    rng = np.random.RandomState(seed)
    boot_idx = rng.randint(0, len(X_train), size=len(X_train))
    Xb = X_train.iloc[boot_idx].reset_index(drop=True)
    yb = y_train.iloc[boot_idx].reset_index(drop=True)

    if model_name == "Linear Regression":
        scaler = StandardScaler()
        Xb_s = scaler.fit_transform(Xb)
        Xt_s = scaler.transform(X_test)
        model = LinearRegression()
        model.fit(Xb_s, yb)
        preds = model.predict(Xt_s)
        return preds, model

    elif model_name == "XGBoost":
        model = xgb.XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
            min_child_weight=5, random_state=seed, n_jobs=4, verbosity=0,
        )
        model.fit(Xb, yb)
        preds = model.predict(X_test)
        return preds, model

    elif model_name == "LightGBM":
        model = lgb.LGBMRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
            min_child_samples=20, random_state=seed, n_jobs=4, verbosity=-1,
        )
        model.fit(Xb, yb)
        preds = model.predict(X_test)
        return preds, model

    raise ValueError(model_name)


def run_model_across_seeds(model_name, feature_set_name, is_sequence,
                           df_features=None, feature_cols=None,
                           X_seq=None, y_seq=None, seq_times=None):
    """
    Runs one (model x feature-set) combination across all seeds in SEEDS,
    returning per-seed metrics, mean/std, overhead timing, and — for the
    first seed only — held-out test predictions for the forecast chart.
    """
    per_seed_metrics = []
    build_t0 = time.time()

    if not is_sequence:
        X_train, y_train, X_val, y_val, X_test, y_test, test_times = chrono_split(
            df_features, feature_cols
        )
        build_time = round(time.time() - build_t0, 4)
        first_preds, first_model, first_test_times = None, None, test_times

        for seed in SEEDS:
            t1 = time.time()
            preds, model = train_eval_tabular_seed(
                model_name, X_train, y_train, X_test, y_test, seed
            )
            train_time = round(time.time() - t1, 4)
            m = compute_metrics(y_test, preds)
            per_seed_metrics.append(m)
            if seed == SEEDS[0]:
                first_preds, first_model = preds, model

        n_features = len(feature_cols)
        _X_test_ref, _y_test_ref = X_test, y_test

    else:
        Xtr, ytr, Xva, yva, Xte, yte, test_times = sequence_chrono_split(
            X_seq, y_seq, seq_times
        )
        build_time = round(time.time() - build_t0, 4)
        first_preds, first_model, first_test_times = None, None, test_times

        model_cls = LSTMRegressor if model_name == "LSTM" else CNNLSTMRegressor

        for seed in SEEDS:
            t1 = time.time()
            preds, model = train_torch_model(
                model_cls, Xtr, ytr, Xva, yva, Xte, seed
            )
            train_time = round(time.time() - t1, 4)
            m = compute_metrics(yte, preds)
            per_seed_metrics.append(m)
            if seed == SEEDS[0]:
                first_preds, first_model = preds, model

        n_features = X_seq.shape[2]
        _X_test_ref, _y_test_ref = Xte, yte

    # aggregate mean / std across the 5 seeds
    rmse_vals = [m["rmse"] for m in per_seed_metrics]
    mae_vals  = [m["mae"]  for m in per_seed_metrics]
    mape_vals = [m["mape"] for m in per_seed_metrics]

    summary = {
        "model":       model_name,
        "feature_set": feature_set_name,
        "n_features":  n_features,
        "metrics": {
            "rmse_mean": round(float(np.mean(rmse_vals)), 3),
            "rmse_std":  round(float(np.std(rmse_vals)),  3),
            "mae_mean":  round(float(np.mean(mae_vals)),  3),
            "mae_std":   round(float(np.std(mae_vals)),   3),
            "mape_mean": round(float(np.mean(mape_vals)), 3),
            "mape_std":  round(float(np.std(mape_vals)),  3),
        },
        "runs": [
            {"seed": s, "rmse": round(m["rmse"], 3), "mae": round(m["mae"], 3), "mape": round(m["mape"], 3)}
            for s, m in zip(SEEDS, per_seed_metrics)
        ],
        "overhead": {
            "feature_build_seconds": build_time,
            "train_seconds":         train_time,
        },
    }

    return summary, per_seed_metrics, {
        "preds": first_preds, "model": first_model,
        "test_times": first_test_times, "y_test": _y_test_ref,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n[1/9] Loading and cleaning dataset...")
    df = load_and_clean()

    print("\n[2/9] Building tabular feature sets (Linear Regression, XGBoost, LightGBM)...")
    df_baseline_tab = build_baseline_features(df)
    baseline_feat_cols = [c for c in ["hour", "dayofweek", "month", "lag_1", "lag_24"]
                          if c in df_baseline_tab.columns]

    df_enriched_tab = build_enriched_features(df)
    exclude = {"time", TARGET, "total_load_forecast"}
    enriched_feat_cols = [c for c in df_enriched_tab.columns if c not in exclude]
    print(f"  Baseline features: {len(baseline_feat_cols)}  |  Enriched features: {len(enriched_feat_cols)}")

    print("\n[3/9] Building sequence datasets (LSTM, CNN-LSTM)...")
    # baseline sequence: univariate — target only
    df_seq_base = df[["time", TARGET]].copy()
    X_seq_base, y_seq_base, t_seq_base = build_sequences(
        df_seq_base, [TARGET], TARGET, LOOKBACK
    )

    # enriched sequence: multivariate — target + Fourier + exogenous (lag1)
    df_seq_enr = df_enriched_tab[
        ["time", TARGET, "sin_hour", "cos_hour", "sin_dow", "cos_dow", "is_weekend"]
        + [c for c in enriched_feat_cols if c.endswith("_lag1")]
    ].copy()
    seq_enr_cols = [TARGET, "sin_hour", "cos_hour", "sin_dow", "cos_dow", "is_weekend"] \
        + [c for c in enriched_feat_cols if c.endswith("_lag1")]
    X_seq_enr, y_seq_enr, t_seq_enr = build_sequences(
        df_seq_enr, seq_enr_cols, TARGET, LOOKBACK
    )
    print(f"  Baseline sequence shape: {X_seq_base.shape}  |  Enriched sequence shape: {X_seq_enr.shape}")

    # ── Train all 5 models x 2 feature sets x 5 seeds ──────────────────────
    results       = []
    chart_sources = {}   # keyed by "Model|FeatureSet" -> prediction artefacts
    all_seed_metrics = {}  # keyed by "Model|FeatureSet" -> list of per-seed metric dicts

    model_specs = [
        ("Linear Regression", False),
        ("XGBoost",           False),
        ("LightGBM",          False),
        ("LSTM",              True),
        ("CNN-LSTM",          True),
    ]

    for model_name, is_seq in model_specs:
        for feature_set_name, use_enriched in [("Baseline", False), ("Enriched (Novel)", True)]:
            print(f"\n[4/9] Training {model_name} | {feature_set_name} "
                  f"({len(SEEDS)} seeds: {SEEDS})...")
            t0 = time.time()

            if not is_seq:
                df_feat  = df_enriched_tab if use_enriched else df_baseline_tab
                feat_cols = enriched_feat_cols if use_enriched else baseline_feat_cols
                summary, seed_metrics, chart_src = run_model_across_seeds(
                    model_name, feature_set_name, is_sequence=False,
                    df_features=df_feat, feature_cols=feat_cols,
                )
            else:
                X_seq, y_seq, t_seq = (X_seq_enr, y_seq_enr, t_seq_enr) if use_enriched \
                    else (X_seq_base, y_seq_base, t_seq_base)
                summary, seed_metrics, chart_src = run_model_across_seeds(
                    model_name, feature_set_name, is_sequence=True,
                    X_seq=X_seq, y_seq=y_seq, seq_times=t_seq,
                )

            elapsed = round(time.time() - t0, 1)
            print(f"  RMSE={summary['metrics']['rmse_mean']}+-{summary['metrics']['rmse_std']}  "
                  f"MAE={summary['metrics']['mae_mean']}+-{summary['metrics']['mae_std']}  "
                  f"MAPE={summary['metrics']['mape_mean']}%+-{summary['metrics']['mape_std']}  "
                  f"({elapsed}s)")

            results.append(summary)
            key = f"{model_name}|{feature_set_name}"
            chart_sources[key]    = chart_src
            all_seed_metrics[key] = seed_metrics

    # ── Improvement summary (based on mean across seeds) ───────────────────
    print("\n[5/9] Computing improvement summary...")
    improvement_summary = []
    for model_name, _ in model_specs:
        base = next(r for r in results if r["model"] == model_name and r["feature_set"] == "Baseline")
        enr  = next(r for r in results if r["model"] == model_name and r["feature_set"] == "Enriched (Novel)")
        improvement_summary.append({
            "model": model_name,
            "rmse_improvement_pct": round((base["metrics"]["rmse_mean"] - enr["metrics"]["rmse_mean"]) / base["metrics"]["rmse_mean"] * 100, 2),
            "mae_improvement_pct":  round((base["metrics"]["mae_mean"]  - enr["metrics"]["mae_mean"])  / base["metrics"]["mae_mean"]  * 100, 2),
            "mape_improvement_pct": round((base["metrics"]["mape_mean"] - enr["metrics"]["mape_mean"]) / base["metrics"]["mape_mean"] * 100, 2),
        })

    # ── Paired t-test significance testing across the 5 seeds ─────────────
    print("\n[6/9] Running paired t-tests (baseline vs enriched, per model, per metric)...")
    significance = []
    for model_name, _ in model_specs:
        base_runs = all_seed_metrics[f"{model_name}|Baseline"]
        enr_runs  = all_seed_metrics[f"{model_name}|Enriched (Novel)"]
        for metric in ["rmse", "mae", "mape"]:
            base_vals = [m[metric] for m in base_runs]
            enr_vals  = [m[metric] for m in enr_runs]
            t_stat, p_val = stats.ttest_rel(base_vals, enr_vals)
            significance.append({
                "model":       model_name,
                "metric":      metric.upper(),
                "t_statistic": round(float(t_stat), 3),
                "p_value":     round(float(p_val), 4),
                "significant": bool(p_val < 0.05),
                "baseline_mean": round(float(np.mean(base_vals)), 3),
                "enriched_mean": round(float(np.mean(enr_vals)), 3),
            })
            print(f"  {model_name:20s} {metric.upper():5s} t={t_stat:+.3f}  p={p_val:.4f}  "
                  f"{'*** significant' if p_val < 0.05 else 'not significant'}")

    # ── SHAP feature importance on enriched XGBoost (seed 42 model) ────────
    print("\n[7/9] Computing SHAP values for enriched XGBoost model (seed 42)...")
    xgb_key    = "XGBoost|Enriched (Novel)"
    xgb_source = chart_sources[xgb_key]
    xgb_model  = xgb_source["model"]

    _, _, _, _, X_test_full, _, _ = chrono_split(df_enriched_tab, enriched_feat_cols)
    sample_X = X_test_full.sample(n=min(1500, len(X_test_full)), random_state=RANDOM_STATE)
    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(sample_X)
    mean_abs    = np.abs(shap_values).mean(axis=0)
    shap_importance = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 4)}
         for f, v in zip(sample_X.columns, mean_abs)],
        key=lambda x: x["mean_abs_shap"], reverse=True,
    )[:15]

    # ── Forecast chart data (enriched XGBoost, seed 42, last 200 points) ───
    print("\n[8/9] Preparing forecast chart data...")
    chart_n = 200
    xgb_preds      = xgb_source["preds"]
    xgb_test_times = xgb_source["test_times"]
    xgb_y_test     = xgb_source["y_test"]

    chart_times     = [str(t) for t in xgb_test_times[-chart_n:]]
    chart_actual    = xgb_y_test.values[-chart_n:].tolist() if hasattr(xgb_y_test, "values") \
        else xgb_y_test[-chart_n:].tolist()
    chart_predicted = xgb_preds[-chart_n:].tolist()
    chart_residuals = [round(float(a - p), 2) for a, p in zip(chart_actual, chart_predicted)]

    forecast_chart = {
        "times":      chart_times,
        "actual":     chart_actual,
        "predicted":  chart_predicted,
        "residuals":  chart_residuals,
        "model_used": "XGBoost - Enriched (Novel) feature set (seed 42 of 5)",
    }

    # ── Dataset overview stats ─────────────────────────────────────────────
    overview = {
        "n_rows":              int(len(df)),
        "date_start":          str(df["time"].min()),
        "date_end":            str(df["time"].max()),
        "target_mean":         round(float(df[TARGET].mean()), 2),
        "target_std":          round(float(df[TARGET].std()),  2),
        "target_min":          round(float(df[TARGET].min()),  2),
        "target_max":          round(float(df[TARGET].max()),  2),
        "n_baseline_features": len(baseline_feat_cols),
        "n_enriched_features": len(enriched_feat_cols),
        "n_seeds":             len(SEEDS),
        "seeds":               SEEDS,
        "lookback_hours":      LOOKBACK,
        "dataset_name":        "Spain Energy Consumption, Generation, Prices and Weather (Kaggle, 2019)",
    }

    # ── Feature engineering classes ─────────────────────────────────────────
    feature_engineering_classes = [
        {
            "class_name": "Multi-resolution autoregressive lag features",
            "description": (
                "Past consumption values at 1, 2, 3, 24, 48 and 168 hours before "
                "the forecast point. Lag-24 captures the daily cycle; lag-168 captures "
                "the weekly cycle. Haben et al. (2021) identify these as the most "
                "consistently informative predictors in residential load forecasting."
            ),
            "citation": "Haben et al. (2021)",
            "features": [f"lag_{l}" for l in [1, 2, 3, 24, 48, 168]],
        },
        {
            "class_name": "Rolling window statistical moments",
            "description": (
                "Mean, standard deviation, skewness and kurtosis over trailing "
                "24-hour and 168-hour windows, describing the recent shape and "
                "volatility of demand. Multi-resolution rolling features reduce MAPE "
                "by approximately 9.3 per cent compared to single-window approaches "
                "(Chou and Tran, 2018)."
            ),
            "citation": "Chou and Tran (2018)",
            "features": [f"{stat}_{w}" for w in [24, 168]
                        for stat in ["roll_mean", "roll_std", "roll_skew", "roll_kurt"]],
        },
        {
            "class_name": "Fourier spectral periodicity terms",
            "description": (
                "Sine and cosine transforms of hour-of-day and day-of-week that encode "
                "cyclical structure smoothly, avoiding the discontinuity of raw "
                "categorical calendar variables (Taylor and Letham, 2018; Lai et al., 2018)."
            ),
            "citation": "Taylor and Letham (2018); Lai et al. (2018)",
            "features": ["sin_hour", "cos_hour", "sin_dow", "cos_dow"],
        },
        {
            "class_name": "Temporal interaction terms",
            "description": (
                "Cross-products between calendar variables — hour x weekend flag and "
                "hour x day-of-week — let models learn different intraday shapes for "
                "weekdays versus weekends (Gajowniczek and Zabkowski, 2017)."
            ),
            "citation": "Gajowniczek and Zabkowski (2017)",
            "features": ["hour_x_weekend", "hour_x_dow"],
        },
        {
            "class_name": "Exogenous market and generation covariates",
            "description": (
                "Lagged electricity price and generation-mix variables (solar, wind, "
                "nuclear, gas, hydro) acting as proxies for external supply and "
                "weather-driven conditions (Amasyali and El-Gohary, 2018)."
            ),
            "citation": "Amasyali and El-Gohary (2018)",
            "features": [c for c in enriched_feat_cols if c.endswith("_lag1")],
        },
    ]

    # ── References (Harvard, 2015–2025 only) ────────────────────────────────
    references = [
        {"citation": "Amasyali, K. and El-Gohary, N.M. (2018) 'A review of data-driven building energy consumption prediction studies', Renewable and Sustainable Energy Reviews, 81(1), pp. 1192-1205."},
        {"citation": "Chen, T. and Guestrin, C. (2016) 'XGBoost: A scalable tree boosting system', Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, San Francisco, CA, August, pp. 785-794."},
        {"citation": "Chou, J.S. and Tran, D.S. (2018) 'Forecasting energy consumption time series using machine learning techniques based on usage patterns of residential householders', Energy, 165(Part B), pp. 709-726."},
        {"citation": "Deb, C., Zhang, F., Yang, J., Lee, S.E. and Shah, K.W. (2017) 'A review on time series forecasting techniques for building energy consumption', Renewable and Sustainable Energy Reviews, 74, pp. 902-924."},
        {"citation": "Gajowniczek, K. and Zabkowski, T. (2017) 'Electricity forecasting on the individual household level enhanced based on activity patterns', PLOS ONE, 12(4), e0174098."},
        {"citation": "Haben, S., Arora, S., Giasemidis, G., Voss, M. and Greetham, D.V. (2021) 'Review of low voltage load forecasting: Methods, applications and recommendations', Applied Energy, 304, 117798."},
        {"citation": "HM Government (2021) Net Zero Strategy: Build Back Greener. London: HMSO. Available at: https://www.gov.uk/government/publications/net-zero-strategy [Accessed: 10 January 2024]."},
        {"citation": "Hong, T., Fan, S. and Xiao, J. (2020) 'Global energy forecasting competition 2017: Hierarchical probabilistic load forecasting', International Journal of Forecasting, 36(2), pp. 539-553."},
        {"citation": "Kaggle (2019) Energy Consumption Generation Prices and Weather [Dataset]. Available at: https://www.kaggle.com/datasets/nicholasjhana/energy-consumption-generation-prices-and-weather [Accessed: 15 January 2024]."},
        {"citation": "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T.Y. (2017) 'LightGBM: A highly efficient gradient boosting decision tree', Advances in Neural Information Processing Systems, 30, pp. 3146-3154."},
        {"citation": "Kim, T.Y. and Cho, S.B. (2019) 'Predicting residential energy consumption using CNN-LSTM neural networks', Energy, 182, pp. 72-81."},
        {"citation": "Kong, W., Dong, Z.Y., Jia, Y., Hill, D.J., Xu, Y. and Zhang, Y. (2019) 'Short-term residential load forecasting based on LSTM recurrent neural network', IEEE Transactions on Smart Grid, 10(1), pp. 841-851."},
        {"citation": "Lai, G., Chang, W.C., Yang, Y. and Liu, H. (2018) 'Modeling long- and short-term temporal patterns with deep neural networks', Proceedings of the 41st International ACM SIGIR Conference on Research and Development in Information Retrieval, Ann Arbor, MI, July, pp. 95-104."},
        {"citation": "Lundberg, S.M. and Lee, S.I. (2017) 'A unified approach to interpreting model predictions', Advances in Neural Information Processing Systems, 30, pp. 4765-4774."},
        {"citation": "Makridakis, S., Spiliotis, E. and Assimakopoulos, V. (2018) 'The M4 competition: Results, findings, conclusion and way forward', International Journal of Forecasting, 34(4), pp. 802-808."},
        {"citation": "Qiao, W., Yang, Z. and Kang, Z. (2021) 'Short-term natural gas consumption prediction based on Volterra adaptive filter and improved whale optimization algorithm', Engineering Applications of Artificial Intelligence, 87, 103323."},
        {"citation": "Shi, H., Xu, M. and Li, R. (2018) 'Deep learning for household load forecasting: A novel pooling deep RNN', IEEE Transactions on Smart Grid, 9(5), pp. 5271-5280."},
        {"citation": "Taylor, S.J. and Letham, B. (2018) 'Forecasting at scale', The American Statistician, 72(1), pp. 37-45."},
    ]

    # ── Assemble and serialise ──────────────────────────────────────────────
    print("\n[9/9] Saving results.json...")
    payload = {
        "overview":            overview,
        "feature_engineering": feature_engineering_classes,
        "results":             results,
        "improvement_summary": improvement_summary,
        "significance":        significance,
        "shap_importance":     shap_importance,
        "forecast_chart":      forecast_chart,
        "references":          references,
    }

    with open(ARTIFACTS_DIR / "results.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nPipeline complete. Results saved to {ARTIFACTS_DIR / 'results.json'}")
    print(f"\n{'Model':20s} {'RMSE d%':>10s} {'MAE d%':>10s} {'MAPE d%':>10s}")
    for imp in improvement_summary:
        print(f"{imp['model']:20s} {imp['rmse_improvement_pct']:+9.1f}% "
              f"{imp['mae_improvement_pct']:+9.1f}% {imp['mape_improvement_pct']:+9.1f}%")

    print(f"\n{'Model':20s} {'Metric':6s} {'p-value':>9s}  Significant?")
    for s in significance:
        print(f"{s['model']:20s} {s['metric']:6s} {s['p_value']:9.4f}  "
              f"{'YES' if s['significant'] else 'no'}")


if __name__ == "__main__":
    main()
