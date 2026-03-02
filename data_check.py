"""
Bridge Sensor Anomaly Detector Module
=====================================
Scans CSV files containing sensor data (time-series), analyzes each column 
for specific anomalies (Flat, Trend, Step Change, Missing, Oscillation), 
and generates a JSON report and CSV score matrix.

Usage (CLI):
    python bridge_anomaly_detector.py --input "./data/raw" --output "./data/reports"

Usage (Import):
    from bridge_anomaly_detector import BridgeAnomalyDetector
    detector = BridgeAnomalyDetector(input_dir="./in", output_dir="./out")
    detector.run()
"""

import os
import sys
import json
import logging
import argparse
import traceback
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Any, Optional

# ══════════════════════════════════════════════════════════
#  CONFIGURATION & CONSTANTS
# ══════════════════════════════════════════════════════════

DEFAULT_CONFIG = {
    "fs": 100,                      # Sampling Frequency (Hz)
    # 1. Flat signal
    "flat_window_sec": 5,           # Sliding window size
    "flat_std_ratio": 0.05,         # Threshold: std < 5% of global std
    "min_flat_duration_sec": 2.0,   # Min duration to flag
    # 2. Trend
    "trend_window_sec": 30,         # Window for linear fit
    "trend_slope_ratio": 0.10,      # Slope threshold ratio
    # 3. Step change (CUSUM)
    "cusum_window_sec": 5,
    "cusum_k_factor": 0.5,
    "cusum_h_factor": 10.0,
    # 4. Missing data
    "nan_high_threshold": 0.10,     # > 10% NaN
    "nan_low_threshold": 0.01,
    # 6. Abnormal oscillation
    "osc_window_sec": 10,
    "osc_zcr_std_ratio": 5.0,
    "osc_energy_std_ratio": 5.0,
    "osc_min_duration_sec": 1.0,
}

CHECK_POINTS = {
    "FLAT_SIGNAL":          4,
    "TREND":                1,
    "STEP_CHANGE":          3,
    "MISSING_DATA_HIGH":    2,
    "MISSING_DATA_MEDIUM":  1,
    "INSUFFICIENT_DATA":    5,
    "ABNORMAL_OSCILLATION": 3,
}

SCORE_BANDS = [
    (0, 0,   1, "CLEAN"),
    (1, 2,   2, "MINOR"),
    (3, 5,   3, "MODERATE"),
    (6, 9,   4, "SEVERE"),
    (10, 999, 5, "CRITICAL")
]

SCORE_LABEL = {1: "CLEAN", 2: "MINOR", 3: "MODERATE", 4: "SEVERE", 5: "CRITICAL"}
SCORE_ICON  = {1: "✅", 2: "🟡", 3: "🟠", 4: "🔴", 5: "🚨"}


class BridgeAnomalyDetector:
    def __init__(self, input_dir: str, output_dir: str, config: Dict = None, file_limit: int = None):
        """
        Initialize the detector with directories and configuration.
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.file_limit = file_limit
        
        # Merge default config with user provided config
        self.cfg = DEFAULT_CONFIG.copy()
        if config:
            self.cfg.update(config)

        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger("BridgeSensor")
        logger.setLevel(logging.DEBUG)
        logger.handlers.clear()

        # File Handler
        fh = logging.FileHandler(self.output_dir / "anomaly_log.txt", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        ))
        
        # Console Handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter("%(levelname)-8s | %(message)s"))
        
        logger.addHandler(fh)
        logger.addHandler(ch)
        return logger

    def pts_to_score(self, pts: int) -> Tuple[int, str]:
        for lo, hi, sc, lb in SCORE_BANDS:
            if lo <= pts <= hi:
                return sc, lb
        return 5, "CRITICAL"

    # ══════════════════════════════════════════════════════════
    #  INDIVIDUAL CHECKS
    # ══════════════════════════════════════════════════════════

    def check_flat(self, signal: np.ndarray, timestamps: pd.Series, global_std: float) -> List[Dict]:
        """CHECK 1 — Flat / frozen signal."""
        issues = []
        n = len(signal)
        fs = self.cfg["fs"]
        win = int(self.cfg["flat_window_sec"] * fs)
        step = win // 2
        flat_thresh = max(global_std * self.cfg["flat_std_ratio"], 1e-9)
        min_samp = int(self.cfg["min_flat_duration_sec"] * fs)
        flat_flags = np.zeros(n, dtype=bool)

        for s in range(0, n - win, step):
            if np.std(signal[s:s + win]) < flat_thresh:
                flat_flags[s:s + win] = True

        in_flat, seg_s = False, 0
        segments = []
        for i in range(n):
            if flat_flags[i] and not in_flat:
                in_flat, seg_s = True, i
            elif not flat_flags[i] and in_flat:
                in_flat = False
                if i - seg_s >= min_samp:
                    segments.append((seg_s, i - 1))
        if in_flat and n - seg_s >= min_samp:
            segments.append((seg_s, n - 1))

        for s, e in segments:
            issues.append({
                "check":        "FLAT_SIGNAL",
                "pts":          CHECK_POINTS["FLAT_SIGNAL"],
                "message":      "The signal is flat — sensor may be dead or disconnected",
                "start_time":   str(timestamps.iloc[s]),
                "end_time":     str(timestamps.iloc[e]),
                "duration_sec": round((e - s) / fs, 2),
            })
        return issues

    def check_trend(self, signal: np.ndarray, timestamps: pd.Series, global_std: float) -> List[Dict]:
        """CHECK 2 — Monotonic up/down trend."""
        issues = []
        fs = self.cfg["fs"]
        win = int(self.cfg["trend_window_sec"] * fs)
        n = len(signal)
        if n < win * 2:
            return issues   

        n_wins = n // win
        means = [np.mean(signal[i * win:(i + 1) * win]) for i in range(n_wins)]
        x = np.arange(n_wins)
        slope, _ = np.polyfit(x, means, 1) # slope in units/window
        slope_per_sec = slope / self.cfg["trend_window_sec"]

        threshold = global_std * self.cfg["trend_slope_ratio"]
        if abs(slope_per_sec) > threshold:
            direction = "upward" if slope_per_sec > 0 else "downward"
            issues.append({
                "check":         "TREND",
                "pts":           CHECK_POINTS["TREND"],
                "message":       f"The trend is {direction} — slope={slope_per_sec:.4f} units/sec",
                "direction":     direction,
                "slope_per_sec": round(float(slope_per_sec), 6),
                "start_time":    str(timestamps.iloc[0]),
                "end_time":      str(timestamps.iloc[-1]),
            })
        return issues

    def check_step_change(self, signal: np.ndarray, timestamps: pd.Series, global_std: float) -> List[Dict]:
        """CHECK 3 — Sudden mean shift via CUSUM."""
        issues = []
        n = len(signal)
        fs = self.cfg["fs"]
        win = int(self.cfg["cusum_window_sec"] * fs)
        
        # Safety check for short signals
        if n < win: return issues

        mu = np.mean(signal[:win])
        k = self.cfg["cusum_k_factor"] * global_std
        h = self.cfg["cusum_h_factor"] * global_std

        cp = np.zeros(n)
        cn = np.zeros(n)
        for i in range(1, n):
            cp[i] = max(0, cp[i - 1] + (signal[i] - mu) - k)
            cn[i] = max(0, cn[i - 1] - (signal[i] - mu) - k)

        # Trigger logic
        trigger = np.where((cp > h) | (cn > h))[0]
        if len(trigger) > 0:
            idx = int(trigger[0])
            new_mean = float(np.mean(signal[idx: min(idx + win, n)]))
            issues.append({
                "check":          "STEP_CHANGE",
                "pts":            CHECK_POINTS["STEP_CHANGE"],
                "message":        f"Step change detected — mean shifted from {mu:.4f} to {new_mean:.4f}",
                "change_start_time": str(timestamps.iloc[idx]),
                "baseline_mean":  round(float(mu), 4),
                "new_mean":       round(new_mean, 4),
                "cusum_max":      round(float(max(cp.max(), cn.max())), 4),
            })
        return issues

    def check_missing(self, signal: np.ndarray) -> List[Dict]:
        """CHECK 4 — NaN / missing data."""
        issues = []
        nan_count = int(np.sum(np.isnan(signal)))
        if nan_count == 0:
            return issues
        nan_ratio = nan_count / len(signal)
        
        severity = "HIGH" if nan_ratio > self.cfg["nan_high_threshold"] else "MEDIUM"
        
        # Only flag if it exceeds low threshold
        if nan_ratio > self.cfg["nan_low_threshold"]:
            key = f"MISSING_DATA_{severity}"
            issues.append({
                "check":     "MISSING_DATA",
                "pts":       CHECK_POINTS.get(key, 1),
                "severity":  severity,
                "message":   f"Missing data — {nan_count} NaN samples ({nan_ratio*100:.1f}%)",
                "nan_count": nan_count,
                "nan_pct":   round(nan_ratio * 100, 2),
            })
        return issues

    def check_insufficient(self, signal: np.ndarray) -> List[Dict]:
        """CHECK 5 — Not enough valid samples."""
        clean = signal[~np.isnan(signal)]
        min_required = int(self.cfg["flat_window_sec"] * self.cfg["fs"])
        if len(clean) < min_required:
            return [{
                "check":   "INSUFFICIENT_DATA",
                "pts":     CHECK_POINTS["INSUFFICIENT_DATA"],
                "message": f"Insufficient data — only {len(clean)} valid samples (need ≥ {min_required})",
                "valid_samples": len(clean),
            }]
        return []

    def check_oscillation(self, signal: np.ndarray, timestamps: pd.Series, global_std: float) -> List[Dict]:
        """CHECK 6 — Abnormal oscillation density."""
        issues = []
        n = len(signal)
        fs = self.cfg["fs"]
        win = int(self.cfg["osc_window_sec"] * fs)
        step = win // 2
        min_samp = int(self.cfg["osc_min_duration_sec"] * fs)

        if n < win: return issues

        zcr_list = []
        rms_list = []
        win_starts = list(range(0, n - win, step))

        for s in win_starts:
            seg = signal[s:s + win]
            # Zero-crossing rate (per sample)
            seg_centered = seg - np.mean(seg)
            # Avoid division by zero or static signals
            if np.all(seg_centered == 0):
                zc = 0
            else:
                zc = np.sum(np.diff(np.sign(seg_centered)) != 0) / win
            zcr_list.append(zc)
            rms_list.append(np.sqrt(np.mean(seg ** 2)))

        if len(zcr_list) < 4:
            return issues

        zcr_arr = np.array(zcr_list)
        rms_arr = np.array(rms_list)

        # Robust thresholding
        def mad_threshold(arr, ratio):
            med = np.median(arr)
            mad = np.median(np.abs(arr - med))
            # Handle case where MAD is 0 (perfectly stable signal)
            if mad == 0: return float('inf') 
            return med + ratio * mad

        zcr_thresh = mad_threshold(zcr_arr, self.cfg["osc_zcr_std_ratio"])
        rms_thresh = mad_threshold(rms_arr, self.cfg["osc_energy_std_ratio"])

        # Flag windows
        zcr_flags = zcr_arr > zcr_thresh
        rms_flags = rms_arr > rms_thresh
        combined  = zcr_flags | rms_flags

        # Group flagged windows
        flag_samples = np.zeros(n, dtype=bool)
        for idx, s in enumerate(win_starts):
            if combined[idx]:
                flag_samples[s:s + win] = True

        in_seg, seg_s = False, 0
        segments = []
        for i in range(n):
            if flag_samples[i] and not in_seg:
                in_seg, seg_s = True, i
            elif not flag_samples[i] and in_seg:
                in_seg = False
                if i - seg_s >= min_samp:
                    segments.append((seg_s, i - 1))
        if in_seg and n - seg_s >= min_samp:
            segments.append((seg_s, n - 1))

        for s, e in segments:
            # Determine cause
            cause = []
            s_idx = s // step
            e_idx = e // step + 1
            if np.any(zcr_arr[s_idx:e_idx] > zcr_thresh):
                cause.append("high zero-crossing rate")
            if np.any(rms_arr[s_idx:e_idx] > rms_thresh):
                cause.append("abnormal energy level")

            issues.append({
                "check":        "ABNORMAL_OSCILLATION",
                "pts":          CHECK_POINTS["ABNORMAL_OSCILLATION"],
                "message":      f"Abnormal oscillation detected — {'; '.join(cause)}",
                "start_time":   str(timestamps.iloc[s]),
                "end_time":     str(timestamps.iloc[e]),
                "duration_sec": round((e - s) / fs, 2),
                "cause":        cause
            })
        return issues

    # ══════════════════════════════════════════════════════════
    #  CORE LOGIC
    # ══════════════════════════════════════════════════════════

    def analyze_column(self, signal: np.ndarray, timestamps: pd.Series, col_name: str) -> Dict:
        """Run all checks on a single sensor column."""
        issues = []

        # Check 5 (Insufficient) first
        insuf = self.check_insufficient(signal)
        if insuf:
            issues.extend(insuf)
            pts = sum(i["pts"] for i in issues)
            sc, lb = self.pts_to_score(pts)
            return self._col_record(col_name, sc, lb, pts, issues)

        # Prepare Signal
        clean = signal[~np.isnan(signal)]
        global_std = float(np.std(clean)) if len(clean) > 0 else 0
        
        # Fill NaNs for time-contiguous checks (Flat, Trend, Osc)
        signal_filled = pd.Series(signal).interpolate().bfill().ffill().values

        # Run checks
        issues.extend(self.check_flat(signal_filled, timestamps, global_std))       # 1
        issues.extend(self.check_trend(signal_filled, timestamps, global_std))      # 2
        issues.extend(self.check_step_change(signal_filled, timestamps, global_std))# 3
        issues.extend(self.check_missing(signal))                                   # 4
        issues.extend(self.check_oscillation(signal_filled, timestamps, global_std))# 6

        pts = sum(i["pts"] for i in issues)
        sc, lb = self.pts_to_score(pts)
        return self._col_record(col_name, sc, lb, pts, issues)

    def _col_record(self, col, score, label, pts, issues):
        return {
            "column":           col,
            "score":            score,
            "label":            label,
            "accumulated_pts":  pts,
            "total_issues":     len(issues),
            "issues":           issues,
        }

    def process_file(self, filepath: Path) -> Dict:
        """Process a single CSV file."""
        filename = filepath.name
        self.logger.info(f"{'─'*60}")
        self.logger.info(f"Processing: {filename}")

        try:
            df = pd.read_csv(filepath, header=0)
            if df.empty:
                raise ValueError("File is empty")
                
            timestamp_col = df.columns[0]
            sensor_cols = df.columns[1:].tolist()
            timestamps = df[timestamp_col]

            self.logger.info(f"  Rows: {len(df):,} | Sensor cols: {len(sensor_cols)}")

            col_records = []
            for col in sensor_cols:
                # Force numeric, coercion errors become NaNs
                signal = pd.to_numeric(df[col], errors="coerce").values
                rec = self.analyze_column(signal, timestamps, col)
                col_records.append(rec)

                # Log warnings if issues found
                if rec["score"] > 1:
                    icon = SCORE_ICON[rec["score"]]
                    checks_found = [i["check"] for i in rec["issues"]]
                    # Deduplicate check names
                    checks_found = list(dict.fromkeys(checks_found))
                    self.logger.warning(
                        f"  {icon} [{rec['label']:8s}] {col:30s} "
                        f"score={rec['score']} pts={rec['accumulated_pts']} "
                        f"| {', '.join(checks_found)}"
                    )
                else:
                    self.logger.debug(f"  ✅ [CLEAN   ] {col}")

            # Log distribution for this file
            dist = {s: 0 for s in range(1, 6)}
            for r in col_records:
                dist[r["score"]] += 1
            dist_str = "  ".join(f"{SCORE_ICON[s]}{s}×{n}" for s, n in dist.items() if n > 0)
            self.logger.info(f"  → {dist_str}")

            return {
                "file":       filename,
                "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "status":     "ok",
                "columns":    col_records,
            }

        except Exception as e:
            self.logger.error(f"  ERROR: {e}")
            self.logger.debug(traceback.format_exc())
            return {
                "file":       filename,
                "scanned_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "status":     "error",
                "error":      str(e),
                "columns":    [],
            }

    def run(self):
        """Execute the batch processing job."""
        if not self.input_dir.exists():
            self.logger.critical(f"Input directory not found: {self.input_dir}")
            return

        all_csv_files = sorted(self.input_dir.glob("*.csv"))
        if not all_csv_files:
            self.logger.warning(f"No CSV files found in {self.input_dir}")
            return

        # Apply limit if set
        csv_files = all_csv_files[:self.file_limit] if self.file_limit else all_csv_files
        
        self.logger.info("═" * 60)
        self.logger.info("SYSTEM: Bridge Sensor Anomaly Detector")
        self.logger.info(f"Input   : {self.input_dir}")
        self.logger.info(f"Output  : {self.output_dir}")
        self.logger.info(f"Queue   : {len(csv_files)} files (of {len(all_csv_files)} available)")
        self.logger.info("═" * 60)

        all_files_records = []
        global_dist = {s: 0 for s in range(1, 6)}
        csv_rows = {}
        all_cols = set()

        for i, fp in enumerate(csv_files, 1):
            self.logger.info(f"[{i}/{len(csv_files)}]")
            rec = self.process_file(fp)
            all_files_records.append(rec)

            if rec["status"] == "ok":
                row = {}
                for col_rec in rec.get("columns", []):
                    pts = col_rec.get("accumulated_pts", None)
                    sc  = col_rec.get("score", None)
                    row[col_rec["column"]] = pts
                    all_cols.add(col_rec["column"])
                    if isinstance(sc, int):
                        global_dist[sc] += 1
                
                # Attempt to parse timestamp from filename
                try:
                    stem = Path(rec["file"]).stem
                    dt_index = pd.to_datetime(stem, format="%Y-%m-%d_%H-%M-%S")
                except ValueError:
                    dt_index = rec["file"]
                csv_rows[dt_index] = row

        # ── Summary & Reporting ──
        total_cols = sum(global_dist.values())
        self.logger.info("\n" + "═" * 60)
        self.logger.info("SCAN COMPLETE")
        self.logger.info(f"  Files : {len(csv_files)}")
        self.logger.info(f"  Cols  : {total_cols} total")
        for s in range(1, 6):
            cnt = global_dist[s]
            if cnt:
                pct = round(cnt / total_cols * 100, 1) if total_cols else 0
                self.logger.info(f"  {SCORE_ICON[s]} Score {s} {SCORE_LABEL[s]:8s}: {cnt} ({pct}%)")
        self.logger.info("═" * 60)

        # ── Save JSON ──
        report = {
            "scan_info": {
                "scanned_at":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "input_dir":   str(self.input_dir),
                "total_files": len(csv_files),
                "config":      self.cfg,
            },
            "files": all_files_records,
        }

        json_path = self.output_dir / "anomaly_report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)

        # ── Save CSV ──
        if csv_rows:
            sorted_cols = sorted(all_cols)
            csv_data = []
            for fname, row in csv_rows.items():
                entry = {"datetime": fname}
                entry.update({col: row.get(col, None) for col in sorted_cols})
                csv_data.append(entry)

            score_df = pd.DataFrame(csv_data).set_index("datetime")
            # Sort by datetime index if possible
            try:
                score_df = score_df.sort_index()
            except:
                pass
            csv_path = self.output_dir / "anomaly_scores.csv"
            score_df.to_csv(csv_path)
            self.logger.info(f"CSV    → {csv_path}")
        
        self.logger.info(f"JSON   → {json_path}")


# ══════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════
def parse_arguments():
    parser = argparse.ArgumentParser(description="Bridge Sensor Anomaly Detector")
    parser.add_argument("-i", "--input", required=True, help="Input directory containing CSV files")
    parser.add_argument("-o", "--output", required=True, help="Output directory for reports")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of files to process")
    return parser.parse_args()

if __name__ == "__main__":
    try:
        args = parse_arguments()
        detector = BridgeAnomalyDetector(
            input_dir=args.input,
            output_dir=args.output,
            file_limit=args.limit
        )
        detector.run()
        sys.exit(0)
    except Exception as e:
        print(f"CRITICAL ERROR: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)