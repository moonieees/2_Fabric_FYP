from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import shapiro, levene, kruskal, pearsonr, spearmanr
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd


def check_statistical_assumptions(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """
    Tests parametric assumptions (NNNX3052 Section 7.1):
      1. Normality of residuals via Shapiro-Wilk test
      2. Homogeneity of variance across Fabric x Setting groups via Levene's test
    """
    rows = []
    work_df = df.copy()
    work_df["fabric_setting"] = work_df["fabric"] + "_" + work_df["setting"]

    for metric in metrics:
        sub = work_df[["fabric", "setting", "fabric_setting", metric]].dropna()
        model = ols(f"{metric} ~ C(fabric) + C(setting) + C(fabric):C(setting)", data=sub).fit()

        sw_stat, sw_p = shapiro(model.resid)
        groups = [grp[metric].to_numpy() for _, grp in sub.groupby("fabric_setting") if len(grp) >= 2]
        lev_stat, lev_p = levene(*groups)

        rows.append({
            "feature": metric,
            "shapiro_W": round(float(sw_stat), 4),
            "shapiro_p": round(float(sw_p), 6),
            "normal_ok_005": bool(sw_p >= 0.05),
            "levene_F": round(float(lev_stat), 4),
            "levene_p": round(float(lev_p), 6),
            "equal_var_ok_005": bool(lev_p >= 0.05),
        })

    return pd.DataFrame(rows)


def run_group_comparison_suite(df: pd.DataFrame, metrics: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Objective 2 Statistical Suite:
      1. Parametric: Type-II Two-Way ANOVA (Fabric x Setting) + Tukey's HSD post-hoc
      2. Non-parametric fallback: Kruskal-Wallis test across Fabric_Setting groups
    """
    anova_rows = []
    tukey_frames = []
    kw_rows = []

    work_df = df.copy()
    work_df["fabric_setting"] = work_df["fabric"] + "_" + work_df["setting"]

    for metric in metrics:
        sub = work_df[["fabric", "setting", "fabric_setting", metric]].dropna()

        # 1. Two-Way ANOVA
        model = ols(f"{metric} ~ C(fabric) + C(setting) + C(fabric):C(setting)", data=sub).fit()
        aov = sm.stats.anova_lm(model, typ=2)

        for factor in ["C(fabric)", "C(setting)", "C(fabric):C(setting)"]:
            f_val = float(aov.loc[factor, "F"])
            p_val = float(aov.loc[factor, "PR(>F)"])
            ss_effect = float(aov.loc[factor, "sum_sq"])
            ss_total = float(aov["sum_sq"].sum())
            eta_sq = ss_effect / ss_total if ss_total > 0 else 0.0

            anova_rows.append({
                "feature": metric,
                "factor": factor.replace("C(", "").replace(")", ""),
                "F_stat": round(f_val, 4),
                "p_value": round(p_val, 6),
                "eta_squared": round(eta_sq, 4),
                "significant_005": bool(p_val < 0.05),
            })

        # 2. Tukey's HSD Post-Hoc
        tukey = pairwise_tukeyhsd(endog=sub[metric], groups=sub["fabric_setting"], alpha=0.05)
        tukey_df = pd.DataFrame(
            data=tukey._results_table.data[1:],
            columns=tukey._results_table.data[0],
        )
        tukey_df.insert(0, "feature", metric)
        tukey_frames.append(tukey_df)

        # 3. Non-parametric Kruskal-Wallis across groups
        grouped_vals = [grp[metric].to_numpy() for _, grp in sub.groupby("fabric_setting")]
        kw_h, kw_p = kruskal(*grouped_vals)
        kw_rows.append({
            "feature": metric,
            "kruskal_H": round(float(kw_h), 4),
            "kruskal_p": round(float(kw_p), 6),
            "significant_005": bool(kw_p < 0.05),
        })

    return pd.DataFrame(anova_rows), pd.concat(tukey_frames, ignore_index=True), pd.DataFrame(kw_rows)


def _exp_saturation(t: np.ndarray, a: float, k: float, c: float) -> np.ndarray:
    """Asymptotic exponential degradation model: y(t) = a * (1 - exp(-k * t)) + c"""
    return a * (1.0 - np.exp(-k * t)) + c


def fit_temporal_curves(df: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, dict]:
    """Fits non-linear exponential degradation curves from Day 0 to Day 30."""
    fit_rows = []
    curves = {}

    for fab in ["Cotton", "Polyester"]:
        ctrl_df = df[(df["fabric"] == fab) & (df["setting"] == "Control")]

        for setting in ["Indoor", "Outdoor"]:
            exp_df = df[(df["fabric"] == fab) & (df["setting"] == setting)]
            combined = pd.concat([ctrl_df, exp_df], ignore_index=True)
            daily = combined.groupby("day")[metric].mean().reset_index().sort_values("day")

            t_data = daily["day"].to_numpy(dtype=float)
            y_data = daily[metric].to_numpy(dtype=float)
            y0 = float(y_data[0])
            y_span = float(y_data[-1] - y0)

            try:
                popt, _ = curve_fit(
                    _exp_saturation,
                    t_data,
                    y_data,
                    p0=[y_span, 0.08, y0],
                    bounds=([-200.0, 0.0001, -200.0], [200.0, 2.0, 200.0]),
                    maxfev=5000,
                )
                y_pred = _exp_saturation(t_data, *popt)
                ss_res = float(np.sum((y_data - y_pred) ** 2))
                ss_tot = float(np.sum((y_data - np.mean(y_data)) ** 2))
                r_sq = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

                t_smooth = np.linspace(0, float(t_data.max()), 100)
                y_smooth = _exp_saturation(t_smooth, *popt)

                fit_rows.append({
                    "metric": metric,
                    "fabric": fab,
                    "setting": setting,
                    "amplitude_a": round(float(popt[0]), 4),
                    "rate_k_per_day": round(float(popt[1]), 4),
                    "baseline_c": round(float(popt[2]), 4),
                    "R_squared": round(r_sq, 4),
                })
                curves[(fab, setting)] = (t_data, y_data, t_smooth, y_smooth, r_sq)
            except RuntimeError:
                fit_rows.append({
                    "metric": metric,
                    "fabric": fab,
                    "setting": setting,
                    "amplitude_a": np.nan,
                    "rate_k_per_day": np.nan,
                    "baseline_c": round(y0, 4),
                    "R_squared": np.nan,
                })

    return pd.DataFrame(fit_rows), curves


def _parse_excel_timestamp(date_series: pd.Series, time_series: pd.Series) -> pd.Series:
    """Converts both raw Excel serial numbers (e.g. 46293, 0.39607) and formatted strings into timestamps."""
    date_num = pd.to_numeric(date_series, errors="coerce")
    if date_num.notna().mean() > 0.5:
        parsed_date = pd.to_datetime(date_num, unit="D", origin="1899-12-30", errors="coerce").dt.normalize()
    else:
        parsed_date = pd.to_datetime(date_series, dayfirst=True, errors="coerce").dt.normalize()

    time_num = pd.to_numeric(time_series, errors="coerce")
    if time_num.notna().mean() > 0.5:
        parsed_time = pd.to_timedelta(time_num, unit="D", errors="coerce")
    else:
        parsed_time = pd.to_timedelta(time_series.astype(str).str.strip(), errors="coerce")

    return parsed_date + parsed_time


def load_and_aggregate_logger_data(metadata_dir: Path) -> pd.DataFrame:
    """
    Reads INDOOR_DATA_LOGGER.xlsx and OUTDOOR__DATA_LOGGER.xlsx (or OUTDOOR_DATA_LOGGER.xlsx),
    strips summary rows ('tem-max', 'tem-min'), converts Excel serial dates/times,
    and aggregates hourly logs into 2-day intervals (Days 2..30).
    """
    logger_specs = [
        ("Indoor", ["INDOOR_DATA_LOGGER.xlsx"]),
        ("Outdoor", ["OUTDOOR__DATA_LOGGER.xlsx", "OUTDOOR_DATA_LOGGER.xlsx"]),
    ]

    aggregated_frames = []

    for setting_label, candidate_names in logger_specs:
        file_path = next((metadata_dir / name for name in candidate_names if (metadata_dir / name).exists()), None)
        if file_path is None:
            raise FileNotFoundError(f"Missing {setting_label} logger Excel file in {metadata_dir}: tried {candidate_names}")

        raw_df = pd.read_excel(file_path)
        raw_df.columns = [str(c).strip() for c in raw_df.columns]

        valid = raw_df[pd.to_numeric(raw_df["Number"], errors="coerce").notna()].copy()
        valid["timestamp"] = _parse_excel_timestamp(valid["Date"], valid["Time"])
        valid = valid.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        for col in ["Temperature", "Humidity", "Dew"]:
            valid[col] = pd.to_numeric(valid[col], errors="coerce")

        t0 = valid["timestamp"].iloc[0]
        elapsed_days = (valid["timestamp"] - t0).dt.total_seconds() / 86400.0
        valid = valid[elapsed_days <= 30.25].copy()
        elapsed_days = elapsed_days.loc[valid.index]

        bin_day = np.clip(np.ceil(elapsed_days / 2.0).astype(int) * 2, 2, 30)
        valid["day"] = bin_day

        grouped = (
            valid.groupby("day", as_index=False)
            .agg(
                n_logger_readings=("Number", "count"),
                interval_temp_mean=("Temperature", "mean"),
                interval_temp_max=("Temperature", "max"),
                interval_rh_mean=("Humidity", "mean"),
                interval_rh_max=("Humidity", "max"),
                interval_dew_mean=("Dew", "mean"),
            )
            .sort_values("day")
        )

        grouped["cum_temp_mean"] = grouped["interval_temp_mean"].expanding().mean()
        grouped["cum_rh_mean"] = grouped["interval_rh_mean"].expanding().mean()
        grouped["cum_dew_mean"] = grouped["interval_dew_mean"].expanding().mean()
        grouped.insert(0, "setting", setting_label)

        aggregated_frames.append(grouped.round(3))

    return pd.concat(aggregated_frames, ignore_index=True)



def correlate_environmental_logs(
    master_df: pd.DataFrame,
    logger_summary_df: pd.DataFrame,
    fabric_metrics: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlates 30-day micro-climate metrics against fabric color & texture features."""
    merged_df = pd.merge(
        master_df[master_df["setting"].isin(["Indoor", "Outdoor"])],
        logger_summary_df,
        on=["setting", "day"],
        how="inner",
    )

    env_cols = [
        "interval_temp_mean", "interval_temp_max",
        "interval_rh_mean", "interval_rh_max", "interval_dew_mean",
        "cum_temp_mean", "cum_rh_mean", "cum_dew_mean",
    ]

    corr_rows = []
    for ev in env_cols:
        for feat in fabric_metrics:
            valid = merged_df[[ev, feat]].dropna()
            if len(valid) >= 5:
                r_val, p_r = pearsonr(valid[ev], valid[feat])
                rho_val, p_rho = spearmanr(valid[ev], valid[feat])
                corr_rows.append({
                    "env_variable": ev,
                    "fabric_feature": feat,
                    "pearson_r": round(float(r_val), 4),
                    "pearson_p": round(float(p_r), 6),
                    "spearman_rho": round(float(rho_val), 4),
                    "spearman_p": round(float(p_rho), 6),
                    "significant_005": bool(p_r < 0.05 or p_rho < 0.05),
                })

    return pd.DataFrame(corr_rows), merged_df




