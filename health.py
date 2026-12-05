"""Apple Health.

Analyzes Apple Watch ECG files and cardiovascular metrics locally. All figures
are computed deterministically in code; a local Ollama language model only
summarizes the finished results. It does not diagnose. Usage:

python health.py ecg [--latest 3] [--no-plot] [--no-llm]
python health.py cardio [--window 3] [--baseline ls=62 --baseline hrv=50] [--chat]
"""


from __future__ import annotations
import argparse
import csv
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "smollm2:135m-instruct-q2_K")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ECG_DIR = BASE_DIR / "apple_health_export" / "electrocardiograms"
DEFAULT_WATCH_DIR = BASE_DIR / "watch_export"
DEFAULT_DB = BASE_DIR / "health.sqlite3"

DEFAULT_FS = 512            # Hz, used if the file does not state a sampling rate
MIN_AMPLITUDE_UV = 100      # below this the signal quality is "Weak"
MIN_ECG_SECONDS = 5
RR_MIN_S, RR_MAX_S = 0.3, 2.0   # physiological RR range (~200-30 beats/min)
LLM_TIMEOUT_S = 120


class LlmError(RuntimeError):
    """Error in the Ollama connection or response."""


def log(message: str) -> None:
    print(message, file=sys.stderr)


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

def ollama_generate(prompt: str, model: str, host: str, max_tokens: int = 120) -> str:
    """Requests a text completion from a local Ollama model."""
    url = f"{host.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "0",
        "options": {"temperature": 0.2, "num_predict": max_tokens},
    }
    try:
        response = requests.post(url, json=payload, timeout=LLM_TIMEOUT_S)
        response.raise_for_status()
    except requests.Timeout as exc:
        raise LlmError(f"Ollama did not respond within {LLM_TIMEOUT_S} s.") from exc
    except requests.ConnectionError as exc:
        raise LlmError(f"Could not connect to Ollama ({host}). Is it running?") from exc
    except requests.HTTPError as exc:
        body = exc.response.text[:300] if exc.response is not None else ""
        raise LlmError(
            f"Ollama returned an error: {body}. Download the model with: ollama pull {model}"
        ) from exc
    except requests.RequestException as exc:
        raise LlmError(f"Ollama request failed: {exc}") from exc

    try:
        text = response.json().get("response", "").strip()
    except ValueError as exc:
        raise LlmError("Ollama's response was not valid JSON.") from exc
    if not text:
        raise LlmError("The model returned an empty response.")
    return text


def as_float(text: str) -> float | None:
    """Converts text to a number; accepts a decimal comma and the Unicode minus."""
    try:
        return float(text.strip().strip('"').replace("−", "-").replace(",", "."))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# ECG analysis
# ---------------------------------------------------------------------------

# Header labels in Apple's ECG CSV (Finnish and English exports).
ECG_META_KEYS = {
    "date": ("Tallennuspäivä", "Recorded Date"),
    "classification": ("Luokitus", "Classification"),
    "device": ("Laite", "Device"),
    "fs": ("Näytteenottotaajuus", "Sample Rate"),
}


def parse_hz(text: str) -> int | None:
    """Extracts the sampling rate from e.g. '510,5 hertz'."""
    match = re.search(r"\d+(?:[.,]\d+)?", text)
    value = as_float(match.group()) if match else None
    return int(round(value)) if value and 100 <= value <= 2000 else None


def load_ecg(path: Path) -> tuple[np.ndarray, dict[str, str]]:
    """Reads an Apple Health ecg_*.csv file; personal details are not retained."""
    meta = {"date": "Unknown", "classification": "Unclassified", "device": "Apple Watch"}
    samples: list[float] = []

    with path.open(encoding="utf-8-sig", errors="replace") as file:
        for raw in file:
            line = raw.strip()
            if not line:
                continue
            value = as_float(line)
            if value is not None:
                samples.append(value)
                continue
            if samples:  # header info only appears before the data
                continue
            row = next(csv.reader([line]), [])
            if len(row) >= 2:
                for field, labels in ECG_META_KEYS.items():
                    if row[0].strip() in labels:
                        meta[field] = row[1].strip()

    return np.asarray(samples, dtype=float), meta


@dataclass
class EcgMeasurement:
    label: str
    signal: np.ndarray
    fs: int
    meta: dict[str, str]
    rpeaks: np.ndarray
    heart_rate: np.ndarray
    features: dict[str, Any]

    @property
    def time(self) -> np.ndarray:
        return np.arange(len(self.signal)) / self.fs


def analyze_ecg(path: Path, fs_override: int | None) -> EcgMeasurement:
    signal, meta = load_ecg(path)
    fs = fs_override or parse_hz(meta.get("fs", "")) or DEFAULT_FS
    if len(signal) < fs * MIN_ECG_SECONDS:
        raise ValueError(f"Signal too short ({len(signal)} samples)")

    try:
        from biosppy.signals import ecg as bp_ecg
    except ImportError as exc:
        raise RuntimeError("ECG analysis requires the biosppy package (pip install biosppy).") from exc

    peaks = np.asarray(bp_ecg.ecg(signal=signal, sampling_rate=fs, show=False)["rpeaks"])
    if len(peaks) < 3:
        raise ValueError(f"Too few R-peaks found ({len(peaks)})")

    # Reject physiologically impossible RR intervals (false or missed peaks).
    rr_all = np.diff(peaks) / fs
    valid = (rr_all >= RR_MIN_S) & (rr_all <= RR_MAX_S)
    rr = rr_all[valid]
    if len(rr) < 2:
        raise ValueError("Too few valid RR intervals.")
    # Differences of consecutive intervals only where both intervals are valid.
    rr_diff = np.diff(rr_all)[valid[:-1] & valid[1:]]

    mean_rr = float(np.mean(rr))
    features: dict[str, Any] = {
        "avg_hr": round(60 / mean_rr, 1),
        "hr_range": f"{60 / float(np.max(rr)):.1f} - {60 / float(np.min(rr)):.1f}",
        "rmssd": round(float(np.sqrt(np.mean(rr_diff ** 2)) * 1000), 1) if len(rr_diff) else 0.0,
        "sdnn": round(float(np.std(rr, ddof=1) * 1000), 1),
        "pnn50": round(float(np.mean(np.abs(rr_diff) > 0.05) * 100), 1) if len(rr_diff) else 0.0,
        "amplitude_uv": round(float(np.ptp(signal)), 1),
        "duration": round(len(signal) / fs, 1),
        "beats": int(len(peaks)),
        "rejected": int((~valid).sum()),
    }
    features["quality"] = "High" if features["amplitude_uv"] > MIN_AMPLITUDE_UV else "Weak"
    label = path.stem.removeprefix("ecg_")
    return EcgMeasurement(label, signal, fs, meta, peaks, 60 / rr, features)


def ecg_table(measurements: list[EcgMeasurement]) -> pd.DataFrame:
    return pd.DataFrame([{
        "measurement": m.label,
        "device_classification": m.meta["classification"],
        "avg_hr_bpm": m.features["avg_hr"],
        "hr_range_bpm": m.features["hr_range"],
        "rmssd_ms": m.features["rmssd"],
        "sdnn_ms": m.features["sdnn"],
        "pnn50_pct": m.features["pnn50"],
        "duration_s": m.features["duration"],
        "r_peaks": m.features["beats"],
        "rejected_rr": m.features["rejected"],
        "signal_quality": m.features["quality"],
    } for m in measurements])


def plot_ecg(measurements: list[EcgMeasurement]) -> None:
    """Plots the signal and instantaneous heart rate per ECG, plus an overlay."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        log("Warning: matplotlib is not installed. Plots will not be shown.")
        return

    for m in measurements:
        figure, axes = plt.subplots(2, 1, figsize=(16, 9))
        axes[0].plot(m.time, m.signal, color="#d62728", linewidth=1.2)
        axes[0].plot(m.time[m.rpeaks], m.signal[m.rpeaks], "o", color="black", markersize=4)
        axes[0].set(title=f"Apple Watch ECG and R-peaks ({m.label})", xlabel="Time (s)", ylabel="ECG (µV)")
        axes[1].plot(m.heart_rate, "o-", color="#d62728", markersize=3)
        axes[1].set(title="Instantaneous heart rate", xlabel="Beat", ylabel="BPM")
        for axis in axes:
            axis.grid(alpha=0.3)
        figure.tight_layout()

    if len(measurements) > 1:
        figure, axis = plt.subplots(figsize=(16, 6))
        for m in measurements:
            axis.plot(m.time, m.signal, linewidth=1.8, alpha=0.8, label=m.label)
        axis.set(title="All Apple Watch ECGs", xlabel="Time (s)", ylabel="ECG (µV)")
        axis.legend()  # background grid intentionally omitted
        figure.tight_layout()

    try:
        plt.show()
    except Exception as exc:  # e.g. no display (headless)
        log(f"Could not show plots: {exc}")
    finally:
        plt.close("all")


def ecg_prompt(table: pd.DataFrame) -> str:
    return f"""You are a cautious cardiac health data assistant. Answer in English, concisely.
The following are anonymous, technically computed metrics from single-lead
Apple Watch ECG recordings:\n{table.to_csv(index=False)}

Report the device classifications as they are, describe the heart rate and RMSSD
variation, and the technical limitations (30 s, single lead, automatic R-peak
detection). Do not diagnose, confirm the device classification or invent data.
If there are symptoms or concerns, refer the person to a healthcare professional."""


def resolve_ecg_files(args: argparse.Namespace) -> list[Path]:
    if args.file:
        path = args.file.expanduser()
        if not path.exists() and not path.is_absolute():
            path = args.dir.expanduser() / path
        return [path]
    files = sorted(args.dir.expanduser().glob("ecg_*.csv"))
    return files[-args.latest:] if args.latest else files


def run_ecg(args: argparse.Namespace) -> int:
    files = resolve_ecg_files(args)
    if not files or not all(p.exists() for p in files):
        log("Error: ECG file not found. Check the directory or file path.")
        return 1

    measurements: list[EcgMeasurement] = []
    for path in files:
        try:
            measurements.append(analyze_ecg(path, args.fs))
        except RuntimeError as exc:  # missing dependency: do not continue
            log(f"Error: {exc}")
            return 1
        except Exception as exc:
            log(f"Skipping {path.name}: {exc}")

    if not measurements:
        log("Error: No valid ECG measurement could be analyzed.")
        return 1

    table = ecg_table(measurements)
    print("\nECG METRICS\n" + table.to_string(index=False))

    if not args.no_plot:
        plot_ecg(measurements)
    if args.no_llm:
        return 0

    try:
        report = ollama_generate(ecg_prompt(table), args.model, args.host, max_tokens=250)
    except LlmError as exc:
        log(f"Error: {exc}")
        return 1
    print("\nAGENT SUMMARY\n" + "-" * 22 + "\n" + report)
    return 0


# ---------------------------------------------------------------------------
# Other health metrics
# ---------------------------------------------------------------------------

# Matches Shortcuts export lines such as "5.3.2025 klo 7.45, 62" ("klo" = Finnish "at").
LINE_RE = re.compile(
    r"^(\d{1,2})\.(\d{1,2})\.(\d{4})\s+klo\s+(\d{1,2})\.(\d{2}),\s*([−\-]?[\d.,]+)\s*$"
)


@dataclass(frozen=True)
class MetricConfig:
    key: str
    label: str
    unit: str
    direction: str                 # "high" = a rise is a deviation, "low" = a drop
    abs_threshold: float | None    # absolute threshold (in the metric's unit)
    rel_threshold: float | None    # relative threshold (0.20 = 20 %)
    manual_baseline: float | None  # SET BASELINE MANUALLY (or use --baseline)


METRICS = {
    "ls":  MetricConfig("ls",  "Resting heart rate", "/min", "high", 6.0, None, 65.0),
    "hrv": MetricConfig("hrv", "Heart rate variability (HRV)", "ms", "low", None, 0.20, 45.0),
    "rl":  MetricConfig("rl",  "Wrist temperature", "°C", "high", 0.3, None, 36.0),
    "ht":  MetricConfig("ht",  "Respiratory rate", "/min", "high", 2.0, None, 15.0),
    "spo": MetricConfig("spo", "Blood oxygen saturation", "%", "low", 2.0, None, 97.0),
}


def parse_baselines(items: list[str]) -> dict[str, float]:
    """Parses --baseline KEY=VALUE arguments."""
    result: dict[str, float] = {}
    for item in items:
        key, _, raw = item.partition("=")
        value = as_float(raw)
        if key not in METRICS or value is None:
            raise ValueError(f"Invalid baseline '{item}'. Use key=value; keys: {', '.join(METRICS)}")
        result[key] = value
    return result


def load_metric(path: Path) -> pd.Series:
    rows: list[tuple[datetime, float]] = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            match = LINE_RE.match(line.strip())
            if not match:
                continue
            day, month, year, hour, minute, raw = match.groups()
            value = as_float(raw)
            if value is None:
                continue
            try:
                rows.append((datetime(int(year), int(month), int(day), int(hour), int(minute)), value))
            except ValueError:
                continue  # impossible date

    if not rows:
        raise ValueError(f"No parsable data in file: {path}")

    frame = pd.DataFrame(rows, columns=["timestamp", "value"])
    return frame.groupby(frame.timestamp.dt.date).value.mean().rename(path.stem)


def store_metric_series(db_path: Path, series_by_key: dict[str, pd.Series]) -> None:
    """Persist parsed daily observations in a local SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS metric_observations (
                metric_key TEXT NOT NULL,
                observed_on TEXT NOT NULL,
                value REAL NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (metric_key, observed_on)
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_metric_observations_date
            ON metric_observations(observed_on, metric_key)
        """)
        for key, series in series_by_key.items():
            # Each supplied export is authoritative for its metric, so removed
            # rows in a refreshed export do not linger in the database.
            connection.execute("DELETE FROM metric_observations WHERE metric_key = ?", (key,))
            connection.executemany("""
                INSERT INTO metric_observations(metric_key, observed_on, value, source)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(metric_key, observed_on) DO UPDATE SET
                    value=excluded.value, source=excluded.source
            """, [
                (key, pd.Timestamp(day).date().isoformat(), float(value), key)
                for day, value in series.items()
            ])


def read_metric_series(db_path: Path, keys: list[str]) -> dict[str, pd.Series]:
    """Load persisted observations from SQLite, ordered by date."""
    placeholders = ",".join("?" for _ in keys)
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            f"SELECT metric_key, observed_on, value FROM metric_observations "
            f"WHERE metric_key IN ({placeholders}) ORDER BY observed_on",
            keys,
        ).fetchall()
    grouped: dict[str, list[tuple[date, float]]] = {key: [] for key in keys}
    for key, observed_on, value in rows:
        grouped[key].append((date.fromisoformat(observed_on), value))
    return {
        key: pd.Series(
            [value for _, value in observations],
            index=[day for day, _ in observations],
            name=key,
            dtype="float64",
        )
        for key, observations in grouped.items() if observations
    }


def load_metrics(data_dir: Path, db_path: Path = DEFAULT_DB) -> dict[str, pd.Series]:
    data: dict[str, pd.Series] = {}
    for key in METRICS:
        path = data_dir / f"{key}.txt"
        if not path.exists():
            continue
        try:
            data[key] = load_metric(path)
        except ValueError as exc:
            log(f"Skipping {key}: {exc}")
    # Keep the text exports as the import source of truth; SQLite provides the
    # queryable, deduplicated store used by the analysis.
    store_metric_series(db_path, data)
    stored = read_metric_series(db_path, list(METRICS)) if db_path.exists() else {}
    if not stored:
        raise FileNotFoundError(f"No valid metric files found in '{data_dir}' or '{db_path}'.")
    return stored


def is_flagged(cfg: MetricConfig, delta: float, baseline: float) -> bool:
    """Deviation by direction: the absolute or relative threshold is exceeded."""
    worsening = delta if cfg.direction == "high" else -delta
    if cfg.abs_threshold is not None and worsening >= cfg.abs_threshold:
        return True
    return bool(cfg.rel_threshold and baseline and worsening / abs(baseline) >= cfg.rel_threshold)


def evaluate(cfg: MetricConfig, series: pd.Series, window: int) -> dict[str, Any]:
    dated = pd.Series(series.to_numpy(), index=pd.to_datetime(series.index)).sort_index().dropna()
    latest = dated.index.max()
    cutoff = latest - timedelta(days=window - 1)
    recent = dated[dated.index >= cutoff]  # always includes the latest day

    if cfg.manual_baseline is not None:
        baseline, source = cfg.manual_baseline, "manual"
    else:
        pool = dated[dated.index < cutoff]
        baseline = float((pool if len(pool) else dated).mean())
        source = f"from data ({len(pool)} d)"

    current = float(recent.mean())
    delta = current - baseline
    return {
        "key": cfg.key,
        "label": cfg.label,
        "unit": cfg.unit,
        "baseline": round(baseline, 2),
        "baseline_source": source,
        "recent": round(current, 2),
        "delta": round(delta, 2),
        "flagged": is_flagged(cfg, delta, baseline),
        "recent_days": len(recent),
        "latest": latest.date().isoformat(),
        "stale": (date.today() - latest.date()).days > window,
    }


def status_line(count: int) -> str:
    if count >= 2:
        return "🔴 Combined alert"
    return "🟡 One deviation" if count else "🟢 No deviations"


def deterministic_report(results: list[dict[str, Any]]) -> str:
    lines = ["HEALTH DATA DEVIATION ANALYSIS", "=" * 36]
    for r in results:
        marker = " ⚠ DEVIATION" if r["flagged"] else ""
        stale = f" (outdated, latest {r['latest']})" if r["stale"] else ""
        lines.append(
            f"{r['label']}: baseline {r['baseline']} {r['unit']} ({r['baseline_source']}), "
            f"latest period {r['recent']} {r['unit']} ({r['recent_days']} d), "
            f"change {r['delta']:+} {r['unit']}{marker}{stale}"
        )
    lines.append(status_line(sum(r["flagged"] for r in results)))
    return "\n".join(lines)


def cardio_prompt(results: list[dict[str, Any]], question: str) -> str:
    flagged = [r["label"] for r in results if r["flagged"]]
    summary = json.dumps(
        [{k: r[k] for k in ("label", "unit", "baseline", "recent", "delta", "flagged")} for r in results],
        ensure_ascii=False,
    )
    return f"""Answer in English in at most two short sentences.
Use only these computed results: {summary}
There are {len(flagged)} deviation(s){': ' + ', '.join(flagged) if flagged else ''}.
State the number of deviations and one general next step. Do not diagnose.
Request: {question}"""


def run_cardio(args: argparse.Namespace) -> int:
    try:
        overrides = parse_baselines(args.baseline)
        data = load_metrics(args.dir.expanduser(), args.db.expanduser())
    except (FileNotFoundError, ValueError) as exc:
        log(f"Error: {exc}")
        return 1

    configs = {k: replace(c, manual_baseline=overrides[k]) if k in overrides else c for k, c in METRICS.items()}
    results = [evaluate(configs[key], series, args.window) for key, series in data.items()]
    print(deterministic_report(results))

    if args.no_llm:
        if args.chat:
            log("Note: --chat requires the language model, so it is skipped (--no-llm).")
        return 0

    def ask(question: str) -> str:
        prompt = cardio_prompt(results, question)
        if args.rag:
            try:
                from rag import answer_with_rag
                return answer_with_rag(
                    question=question,
                    health_data=deterministic_report(results),
                    model=args.model,
                    host=args.host,
                    embedding_model=args.embedding_model,
                )
            except (ImportError, RuntimeError, ValueError) as exc:
                raise LlmError(str(exc)) from exc
        return ollama_generate(prompt, args.model, args.host)

    question = args.question or f"Summarize the data from the last {args.window} days and give the next step."
    try:
        summary = ask(question)
    except LlmError as exc:
        log(f"Error: {exc}")
        return 1
    print("\nAGENT SUMMARY\n" + "-" * 22 + "\n" + summary)

    if args.chat:
        print("\nChat mode; quit with 'exit' or 'quit'.")
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in {"exit", "quit", "q"}:
                break
            if not question:
                continue
            try:
                print("Agent:", ask(question))
            except LlmError as exc:
                print(f"[error] {exc}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apple Watch health agent")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Ollama server address")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    ecg = sub.add_parser("ecg", help="Analyze ECG files")
    ecg.add_argument("--dir", type=Path, default=DEFAULT_ECG_DIR, help="ECG file directory")
    ecg.add_argument("--file", type=Path, help="Path to a single ECG file")
    ecg.add_argument("--latest", type=positive_int, help="Analyze only the N most recent files")
    ecg.add_argument("--fs", type=positive_int, help="Sampling rate (Hz); by default read from the file")
    ecg.add_argument("--no-plot", action="store_true", help="Do not show plots")
    ecg.add_argument("--no-llm", action="store_true", help="Skip the language model report")
    ecg.set_defaults(func=run_ecg)

    cardio = sub.add_parser("cardio", help="Analyze general health metrics")
    cardio.add_argument("--dir", type=Path, default=DEFAULT_WATCH_DIR, help="Health metrics directory")
    cardio.add_argument("--db", type=Path, default=DEFAULT_DB,
                        help="Local SQLite database for imported metric observations")
    cardio.add_argument("--window", type=positive_int, default=3, help="Number of days to analyze")
    cardio.add_argument("--baseline", action="append", default=[], metavar="KEY=VALUE",
                        help="Override the baseline in code, e.g. --baseline ls=62 (repeatable)")
    cardio.add_argument("--question", help="Question for the language model")
    cardio.add_argument("--chat", action="store_true", help="Start an interactive chat")
    cardio.add_argument("--rag", action="store_true",
                        help="Use the local LangChain + Chroma knowledge retriever")
    cardio.add_argument("--embedding-model", default="nomic-embed-text",
                        help="Ollama embedding model used by the RAG index")
    cardio.add_argument("--no-llm", action="store_true", help="Skip the language model report")
    cardio.set_defaults(func=run_cardio)

    ingest = sub.add_parser("ingest", help="Build the local RAG index from knowledge/")
    ingest.add_argument("--host", default=DEFAULT_HOST, help="Ollama server address")
    ingest.add_argument("--embedding-model", default="nomic-embed-text",
                        help="Ollama embedding model")
    ingest.set_defaults(func=run_ingest)
    return parser


def run_ingest(args: argparse.Namespace) -> int:
    try:
        from rag import ingest_knowledge
        count = ingest_knowledge(args.host, args.embedding_model)
    except (ImportError, RuntimeError, ValueError) as exc:
        log(f"Error: {exc}")
        return 1
    print(f"Indexed {count} text chunks in the local Chroma database.")
    return 0


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
