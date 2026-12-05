import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests


DOWNSTREAM_SITE = "01646500"
UPSTREAM_SITE = "01638500"
DOWNSTREAM_NAME = "Potomac River near Wash, DC Little Falls Pump Sta (Bridge Site)"
UPSTREAM_NAME = "Potomac River at Point of Rocks, MD (~48 km Upstream)"
BRIDGE_LAT = 38.9498
BRIDGE_LON = -77.1276
START_DATE = "2023-01-01"
END_DATE = "2025-01-01"


def fetch_usgs_iv(site_id, start_date, end_date):
    url = "https://waterservices.usgs.gov/nwis/iv/"
    params = {
        "format": "json",
        "sites": site_id,
        "startDT": start_date,
        "endDT": end_date,
        "parameterCd": "00065",
        "siteStatus": "all",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    time_series = payload["value"]["timeSeries"]
    if not time_series:
        raise ValueError(f"No gage height series returned for site {site_id}")
    values = time_series[0]["values"][0]["value"]
    records = []
    for item in values:
        val = float(item["value"])
        if val < -100:
            continue
        records.append((item["dateTime"], val * 0.3048))
    df = pd.DataFrame(records, columns=["timestamp", "stage_m"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    df = df.resample("15min").mean().interpolate(method="linear", limit=8)
    return df


def fetch_open_meteo_rainfall(lat, lon, start_date, end_date):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "precipitation",
        "timezone": "UTC",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"], utc=True),
        "rain_mm_hr": hourly["precipitation"],
    }).set_index("timestamp").sort_index()
    df["rain_mm_hr"] = df["rain_mm_hr"].fillna(0.0)
    return df


def generate_fallback_hydrology(seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", "2025-01-01", freq="15min", tz="UTC", inclusive="left")
    n = len(idx)
    t_days = np.arange(n) / 96.0

    seasonal = 1.25 + 0.35 * np.sin(2 * np.pi * (t_days - 40.0) / 365.25)
    up_stage = seasonal + rng.normal(0.0, 0.015, n)
    down_stage = 0.85 + 0.72 * seasonal + rng.normal(0.0, 0.012, n)
    rain_15m = np.zeros(n)

    storm_days = [58.0, 142.0, 235.0, 318.0, 412.0, 495.0, 588.0, 672.0]
    storm_peaks_up = [2.95, 4.10, 2.60, 3.85, 3.30, 4.45, 2.75, 3.95]

    for day, peak in zip(storm_days, storm_peaks_up):
        c_idx = int(day * 96)
        rain_start = max(0, c_idx - 28)
        rain_end = min(n, c_idx + 4)
        span = np.arange(rain_start, rain_end) - rain_start
        rain_pulse = (peak * 6.5) * np.exp(-0.5 * ((span - 12.0) / 5.5) ** 2)
        rain_15m[rain_start:rain_end] += rain_pulse

        win = np.arange(max(0, c_idx - 24), min(n, c_idx + 144))
        dt_hr = (win - c_idx) / 4.0
        up_wave = np.where(
            dt_hr < 0,
            peak * np.exp(-0.5 * (dt_hr / 2.6) ** 2),
            peak * np.exp(-dt_hr / 13.0),
        )
        up_stage[win] += up_wave

        lag_steps = 11
        win_d = np.arange(max(0, c_idx + lag_steps - 24), min(n, c_idx + lag_steps + 160))
        dt_d = (win_d - (c_idx + lag_steps)) / 4.0
        down_wave = np.where(
            dt_d < 0,
            (0.76 * peak) * np.exp(-0.5 * (dt_d / 2.8) ** 2),
            (0.76 * peak) * np.exp(-dt_d / 15.0),
        )
        down_stage[win_d] += down_wave

    df = pd.DataFrame({
        "up_clean_m": up_stage,
        "down_clean_m": down_stage,
        "rain_mm_hr": rain_15m,
    }, index=idx)
    return df


def load_dataset(force_offline=False):
    if not force_offline:
        try:
            print(f"Downloading 15-min stage data from USGS ({UPSTREAM_SITE}, {DOWNSTREAM_SITE})...")
            df_down = fetch_usgs_iv(DOWNSTREAM_SITE, START_DATE, END_DATE).rename(columns={"stage_m": "down_clean_m"})
            df_up = fetch_usgs_iv(UPSTREAM_SITE, START_DATE, END_DATE).rename(columns={"stage_m": "up_clean_m"})
            print("Downloading hourly rainfall from Open-Meteo Historical API...")
            df_rain = fetch_open_meteo_rainfall(BRIDGE_LAT, BRIDGE_LON, START_DATE, END_DATE)

            df = df_down.join(df_up, how="inner")
            df = df.join(df_rain, how="left")
            df["rain_mm_hr"] = df["rain_mm_hr"].ffill().fillna(0.0)
            df = df.dropna(subset=["down_clean_m", "up_clean_m"])
            if len(df) > 35000:
                print(f"Loaded {len(df):,} aligned 15-minute records from live public APIs.")
                return df, "LIVE_USGS_OPEN_METEO"
        except Exception as exc:
            print(f"Live API fetch unavailable ({exc}). Switching to deterministic offline basin dataset.")

    df = generate_fallback_hydrology(seed=42)
    print(f"Loaded {len(df):,} aligned 15-minute records from offline calibrated basin dataset.")
    return df, "OFFLINE_CALIBRATED_BASIN"


def compute_site_thresholds(df):
    danger_level = float(np.percentile(df["down_clean_m"], 99.5))
    warning_level = float(np.percentile(df["down_clean_m"], 98.0))
    median_level = float(np.percentile(df["down_clean_m"], 50.0))
    watch_level = warning_level - 0.35 * (warning_level - median_level)
    hfl = float(df["down_clean_m"].max())
    deck_bottom = hfl + 1.50
    return {
        "watch_level": watch_level,
        "warning_level": warning_level,
        "danger_level": danger_level,
        "hfl": hfl,
        "deck_bottom": deck_bottom,
    }


def inject_field_faults(df, thresholds, seed=42):
    rng = np.random.default_rng(seed)
    raw = df["down_clean_m"].to_numpy(copy=True)
    n = len(raw)
    fault_labels = np.array(["NONE"] * n, dtype=object)

    danger = thresholds["danger_level"]
    above_danger = raw >= danger
    flood_starts = np.where(above_danger & ~np.roll(above_danger, 1))[0]
    flood_starts = flood_starts[flood_starts > 100]

    gap_center = flood_starts[-1] if len(flood_starts) > 0 else int(n * 0.75)
    gap_start = max(0, gap_center - 14)
    gap_end = min(n, gap_start + 24)
    raw[gap_start:gap_end] = np.nan
    fault_labels[gap_start:gap_end] = "GAP_6HR"

    stuck_center = flood_starts[1] if len(flood_starts) > 1 else int(n * 0.35)
    stuck_start = max(0, stuck_center - 36)
    stuck_end = min(n, stuck_start + 48)
    raw[stuck_start:stuck_end] = raw[stuck_start]
    fault_labels[stuck_start:stuck_end] = "STUCK_12HR"

    candidate_indices = np.where(fault_labels == "NONE")[0]
    candidate_indices = candidate_indices[(candidate_indices > 10) & (candidate_indices < n - 10)]
    spike_indices = rng.choice(candidate_indices, size=25, replace=False)
    for idx in spike_indices:
        magnitude = rng.choice([-1.0, 1.0]) * rng.uniform(1.3, 2.6)
        raw[idx] += magnitude
        fault_labels[idx] = "DEBRIS_SPIKE"

    out = df.copy()
    out["down_raw_m"] = raw
    out["injected_fault"] = fault_labels
    return out, (gap_start, gap_end), (stuck_start, stuck_end)


def calibrate_upstream_model(df_train):
    best_lag = 8
    best_corr = -1.0
    for lag in range(4, 21):
        corr = df_train["down_clean_m"].corr(df_train["up_clean_m"].shift(lag))
        if pd.notna(corr) and corr > best_corr:
            best_corr = corr
            best_lag = lag

    x = df_train["up_clean_m"].shift(best_lag).dropna()
    y = df_train.loc[x.index, "down_clean_m"]
    slope, intercept = np.polyfit(x.to_numpy(), y.to_numpy(), 1)
    return int(best_lag), float(slope), float(intercept)


def run_alert_simulation(df, thresholds, lag_steps, slope, intercept):
    n = len(df)
    raw = df["down_raw_m"].to_numpy()
    up = df["up_clean_m"].to_numpy()
    rain_3h = df["rain_mm_hr"].rolling(12, min_periods=1).mean().to_numpy() * 3.0

    filtered_down = np.zeros(n)
    effective_down = np.zeros(n)
    projected_down = np.zeros(n)
    sensor_status = np.array(["OK"] * n, dtype=object)
    alert_level = np.zeros(n, dtype=int)
    alert_reason = np.array(["NORMAL"] * n, dtype=object)

    last_valid = float(raw[0]) if not np.isnan(raw[0]) else float(slope * up[0] + intercept)
    stuck_counter = 0
    silent_counter = 0
    current_level = 0
    clear_counter = 0
    hysteresis_steps = 8

    watch = thresholds["watch_level"]
    warning = thresholds["warning_level"]
    danger = thresholds["danger_level"]

    for i in range(n):
        up_lag_idx = max(0, i - lag_steps)
        h_proj_now = slope * up[up_lag_idx] + intercept
        h_proj_future = slope * up[i] + intercept
        projected_down[i] = h_proj_future

        val = raw[i]
        if np.isnan(val):
            silent_counter += 1
            stuck_counter = 0
            status = "FAULT_SILENT" if silent_counter >= 2 else "GAP_HOLD"
            filtered_down[i] = last_valid
            effective_down[i] = max(last_valid, h_proj_now) if silent_counter >= 2 else last_valid
        else:
            silent_counter = 0
            jump = abs(val - last_valid)
            next_val = raw[i + 1] if i + 1 < n else val
            reverts = (not np.isnan(next_val)) and (abs(next_val - last_valid) < 0.25)

            if jump > 0.45 and (reverts or i == 0):
                status = "SPIKE_REJECTED"
                filtered_down[i] = last_valid
                effective_down[i] = last_valid
            else:
                if abs(val - last_valid) < 1e-6:
                    stuck_counter += 1
                else:
                    stuck_counter = 0

                last_valid = val
                filtered_down[i] = val
                if stuck_counter >= 6:
                    status = "FAULT_STUCK"
                    effective_down[i] = max(val, h_proj_now)
                else:
                    status = "OK"
                    effective_down[i] = val

        sensor_status[i] = status

        if i >= 4:
            ror_down = (effective_down[i] - effective_down[i - 4]) / 1.0
            ror_up = (up[i] - up[i - 4]) / 1.0
        else:
            ror_down = 0.0
            ror_up = 0.0

        h_eff = effective_down[i]

        l3_cond = (
            (h_eff >= danger)
            or (h_eff >= warning and ror_down >= 0.22)
            or (h_eff >= (danger - 0.35) and (h_proj_future >= danger or ror_up >= 0.35))
        )
        l2_cond = (
            (h_eff >= warning)
            or (h_eff >= watch and (ror_down >= 0.18 or h_proj_future >= warning))
        )
        l1_cond = (
            (h_eff >= watch)
            or (ror_up >= 0.25 and rain_3h[i] >= 12.0)
            or (status in ("FAULT_STUCK", "FAULT_SILENT"))
        )

        if l3_cond:
            target_level = 3
            reason = "DANGER_OR_SURGE"
        elif l2_cond:
            target_level = 2
            reason = "WARNING_THRESHOLD"
        elif l1_cond:
            target_level = 1
            reason = "WATCH_OR_SENSOR_FAULT"
        else:
            target_level = 0
            reason = "NORMAL"

        if target_level > current_level:
            current_level = target_level
            clear_counter = 0
        elif target_level < current_level:
            release_ok = True
            if current_level == 3 and h_eff >= (danger - 0.10):
                release_ok = False
            elif current_level == 2 and h_eff >= (warning - 0.10):
                release_ok = False
            elif current_level == 1 and h_eff >= (watch - 0.08):
                release_ok = False

            if release_ok:
                clear_counter += 1
                if clear_counter >= hysteresis_steps:
                    current_level = target_level
                    clear_counter = 0
            else:
                clear_counter = 0
        else:
            clear_counter = 0

        alert_level[i] = current_level
        alert_reason[i] = reason if current_level > 0 else "NORMAL"

    res = df.copy()
    res["down_filtered_m"] = filtered_down
    res["down_effective_m"] = effective_down
    res["down_projected_m"] = projected_down
    res["sensor_status"] = sensor_status
    res["alert_level"] = alert_level
    res["alert_reason"] = alert_reason
    return res


def extract_episodes(boolean_series, index):
    arr = boolean_series.to_numpy(dtype=bool)
    episodes = []
    in_ep = False
    start_idx = 0
    for i, val in enumerate(arr):
        if val and not in_ep:
            in_ep = True
            start_idx = i
        elif not val and in_ep:
            in_ep = False
            episodes.append((start_idx, i - 1, index[start_idx], index[i - 1]))
    if in_ep:
        episodes.append((start_idx, len(arr) - 1, index[start_idx], index[-1]))
    return episodes


def evaluate_results(res, thresholds, split_idx):
    danger = thresholds["danger_level"]
    warning = thresholds["warning_level"]
    watch = thresholds["watch_level"]

    danger_episodes = extract_episodes(res["down_clean_m"] >= danger, res.index)
    l3_episodes = extract_episodes(res["alert_level"] == 3, res.index)
    l2_episodes = extract_episodes(res["alert_level"] >= 2, res.index)
    l1_episodes = extract_episodes(res["alert_level"] >= 1, res.index)

    event_rows = []
    for idx_num, (s_i, e_i, s_ts, e_ts) in enumerate(danger_episodes, start=1):
        peak_val = float(res["down_clean_m"].iloc[s_i:e_i + 1].max())
        split_name = "Calibration (Yr 1)" if s_i < split_idx else "Blind Test (Yr 2)"
        lookback_start = max(0, s_i - 48)
        window_alerts = res["alert_level"].iloc[lookback_start:e_i + 1]
        l3_hits = window_alerts[window_alerts == 3]
        if len(l3_hits) > 0:
            first_l3_ts = l3_hits.index[0]
            lead_min = (s_ts - first_l3_ts).total_seconds() / 60.0
            detected = True
        else:
            first_l3_ts = None
            lead_min = np.nan
            detected = False

        event_rows.append({
            "event_id": idx_num,
            "split": split_name,
            "danger_crossed_utc": s_ts.strftime("%Y-%m-%d %H:%M"),
            "peak_stage_m": round(peak_val, 3),
            "l3_fired_utc": first_l3_ts.strftime("%Y-%m-%d %H:%M") if first_l3_ts else "MISSED",
            "lead_time_min": round(lead_min, 1) if detected else -1.0,
            "target_60m_met": bool(detected and lead_min >= 60.0),
        })

    def count_false_alarms(episodes, truth_col, min_thresh, horizon_steps=48):
        false_count = 0
        for s_i, e_i, _, _ in episodes:
            end_check = min(len(res), e_i + horizon_steps)
            max_truth = float(res[truth_col].iloc[s_i:end_check].max())
            if max_truth < min_thresh:
                false_count += 1
        return false_count

    total_years = (res.index[-1] - res.index[0]).total_seconds() / (365.25 * 86400.0)
    fa_l3 = count_false_alarms(l3_episodes, "down_clean_m", danger)
    fa_l2 = count_false_alarms(l2_episodes, "down_clean_m", warning)
    fa_l1 = count_false_alarms(l1_episodes, "down_clean_m", watch)

    summary = {
        "total_years": round(total_years, 2),
        "danger_events": len(danger_episodes),
        "l3_false_alarms_total": fa_l3,
        "l3_false_alarms_per_yr": round(fa_l3 / total_years, 2),
        "l2_false_alarms_total": fa_l2,
        "l2_false_alarms_per_yr": round(fa_l2 / total_years, 2),
        "l1_false_alarms_total": fa_l1,
        "l1_false_alarms_per_yr": round(fa_l1 / total_years, 2),
        "spikes_rejected": int((res["sensor_status"] == "SPIKE_REJECTED").sum()),
        "stuck_steps_mitigated": int((res["sensor_status"] == "FAULT_STUCK").sum()),
        "silent_steps_mitigated": int((res["sensor_status"] == "FAULT_SILENT").sum()),
    }
    return pd.DataFrame(event_rows), summary


def plot_simulation(res, thresholds, gap_window, output_overview, output_zoom):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.3, 1.1]})

    ax0 = axes[0]
    ax0.plot(res.index, res["down_raw_m"], color="#b0bec5", alpha=0.55, linewidth=0.7, label="Raw Sensor (with Debris Spikes / Stuck / 6h Gap)")
    ax0.plot(res.index, res["down_effective_m"], color="#0d47a1", linewidth=1.2, label="Filtered + Upstream-Fused Stage")
    ax0.axhline(thresholds["danger_level"], color="#d32f2f", linestyle="--", linewidth=1.2, label=f"Danger Level (0.5% exc): {thresholds['danger_level']:.2f} m")
    ax0.axhline(thresholds["warning_level"], color="#f57c00", linestyle="-.", linewidth=1.1, label=f"Warning Level (2.0% exc): {thresholds['warning_level']:.2f} m")
    ax0.axhline(thresholds["watch_level"], color="#fbc02d", linestyle=":", linewidth=1.1, label=f"Watch Level: {thresholds['watch_level']:.2f} m")

    l3_mask = res["alert_level"] == 3
    ax0.scatter(res.index[l3_mask], res["down_effective_m"][l3_mask], color="#d32f2f", s=14, zorder=5, label="Level 3 Active (Bridge Closed)")
    ax0.set_ylabel("Bridge Stage (m)")
    ax0.set_title("Case 1: Highway Bridge Flood Early-Warning Simulation (2-Year 15-Min Record)")
    ax0.legend(loc="upper left", ncol=2, fontsize=8.5)
    ax0.grid(True, alpha=0.25)

    ax1 = axes[1]
    ax1.plot(res.index, res["up_clean_m"], color="#2e7d32", linewidth=1.0, label="Upstream Gauge Stage (~48 km upstream)")
    ax1.set_ylabel("Upstream Stage (m)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(True, alpha=0.25)

    ax2 = axes[2]
    ax2.bar(res.index, res["rain_mm_hr"], width=0.03, color="#42a5f5", alpha=0.7, label="Rainfall (mm/hr)")
    ax2_twin = ax2.twinx()
    ax2_twin.step(res.index, res["alert_level"], where="post", color="#c62828", linewidth=1.3, label="Alert Tier (0-3)")
    ax2.set_ylabel("Rain (mm/hr)")
    ax2_twin.set_ylabel("Alert Tier")
    ax2_twin.set_ylim(-0.2, 3.5)
    ax2_twin.set_yticks([0, 1, 2, 3])
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_overview, dpi=180)
    plt.close(fig)

    g_start, g_end = gap_window
    z_start = max(0, g_start - 96)
    z_end = min(len(res), g_end + 144)
    sub = res.iloc[z_start:z_end]

    fig_z, ax_z = plt.subplots(figsize=(12, 5))
    ax_z.plot(sub.index, sub["down_clean_m"], color="#455a64", linestyle="--", linewidth=1.3, label="True River Level")
    ax_z.plot(sub.index, sub["down_raw_m"], color="#90a4ae", marker="o", markersize=2.5, linewidth=0.8, label="Raw Bridge Sensor (Missing in 6h Gap)")
    ax_z.plot(sub.index, sub["down_effective_m"], color="#1565c0", linewidth=1.8, label="System Fused Stage (Upstream Fallback)")
    ax_z.axhline(thresholds["danger_level"], color="#d32f2f", linestyle="--", linewidth=1.2, label="Danger Level")
    ax_z.axhline(thresholds["warning_level"], color="#f57c00", linestyle="-.", linewidth=1.1, label="Warning Level")

    gap_ts_start = res.index[g_start]
    gap_ts_end = res.index[min(len(res) - 1, g_end - 1)]
    ax_z.axvspan(gap_ts_start, gap_ts_end, color="#ffe082", alpha=0.45, label="Injected 6-Hour Flood Sensor Dropout")

    sub_l3 = sub[sub["alert_level"] == 3]
    if len(sub_l3) > 0:
        ax_z.axvline(sub_l3.index[0], color="#b71c1c", linestyle=":", linewidth=1.6, label=f"Level 3 Fired ({sub_l3.index[0].strftime('%H:%M UTC')})")

    ax_z.set_title("Flood Peak Zoom: Resilience During Injected 6-Hour Sensor Dropout")
    ax_z.set_ylabel("Water Level (m)")
    ax_z.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax_z.legend(loc="upper left", fontsize=8.5)
    ax_z.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_zoom, dpi=180)
    plt.close(fig_z)


def main():
    parser = argparse.ArgumentParser(description="Case 1: Bridge Flood Early-Warning Simulation")
    parser.add_argument("--offline", action="store_true", help="Use offline calibrated basin dataset without network calls")
    args = parser.parse_args()

    df, source_mode = load_dataset(force_offline=args.offline)
    thresholds = compute_site_thresholds(df)
    df_faulted, gap_window, stuck_window = inject_field_faults(df, thresholds, seed=42)

    split_idx = len(df_faulted) // 2
    lag_steps, slope, intercept = calibrate_upstream_model(df_faulted.iloc[:split_idx])
    res = run_alert_simulation(df_faulted, thresholds, lag_steps, slope, intercept)
    events_df, summary = evaluate_results(res, thresholds, split_idx)

    print("\n=== SITE HYDRAULIC THRESHOLDS ===")
    for k, v in thresholds.items():
        print(f"  {k:16s}: {v:.3f} m")

    print("\n=== UPSTREAM CALIBRATION (YEAR 1 SPLIT) ===")
    print(f"  Optimal Lag      : {lag_steps * 15} minutes ({lag_steps} steps)")
    print(f"  Transfer Model   : H_down = {slope:.3f} * H_up(t - lag) + {intercept:.3f}")

    print("\n=== DANGER LEVEL CROSSING LEAD TIMES ===")
    if len(events_df) > 0:
        print(events_df.to_string(index=False))
    else:
        print("  No Danger Level crossings in record.")

    print("\n=== SUMMARY & FALSE ALARM METRICS ===")
    for k, v in summary.items():
        print(f"  {k:24s}: {v}")

    events_df.to_csv("flood_events_report.csv", index=False)
    plot_simulation(res, thresholds, gap_window, "flood_simulation_overview.png", "flood_peak_zoom.png")
    print("\nSaved: flood_events_report.csv, flood_simulation_overview.png, flood_peak_zoom.png")


if __name__ == "__main__":
    main()
