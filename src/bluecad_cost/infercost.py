"""Statistics helpers for inference-cost measurement.

Standard-library only. The GPU measurement scripts import this module for
percentiles, latency summaries, power integration, cumulative-cost curves,
and the small YAML subset used by configs/infer_cost.yaml. Nothing here
imports torch, so the functions are unit-testable on a CPU-only machine.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
import subprocess
import threading
import time
from pathlib import Path


def percentile(values, q):
    """Linear-interpolation percentile (NumPy's default method).

    q is in [0, 100]. Raises ValueError on empty input or bad q.
    """
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("percentile of empty sequence")
    if not 0.0 <= q <= 100.0:
        raise ValueError("q must be in [0, 100]")
    if len(vals) == 1:
        return vals[0]
    rank = (q / 100.0) * (len(vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return vals[int(rank)]
    frac = rank - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def summarize_latencies(latencies_ms, pass_wall_seconds=None):
    """Summarize per-query latencies (ms) for one measured pass.

    Throughput is n_items / pass_wall_seconds when the pass wall time is
    given (the protocol definition: 1,000 / measured pass total), else it
    falls back to n / sum(latencies). Returns plain floats; JSON-friendly.
    """
    vals = [float(v) for v in latencies_ms]
    if not vals:
        raise ValueError("no latencies to summarize")
    total_ms = sum(vals)
    wall = pass_wall_seconds if pass_wall_seconds is not None else total_ms / 1000.0
    if wall <= 0:
        raise ValueError("pass wall time must be positive")
    return {
        "n_items": len(vals),
        "latency_mean_ms": total_ms / len(vals),
        "latency_p50_ms": percentile(vals, 50),
        "latency_p95_ms": percentile(vals, 95),
        "latency_min_ms": min(vals),
        "latency_max_ms": max(vals),
        "pass_wall_seconds": wall,
        "throughput_qps": len(vals) / wall,
    }


def trapezoid_energy_joules(samples):
    """Integrate (timestamp_seconds, power_watts) samples to joules.

    Timestamps must be non-decreasing. Fewer than two samples give 0.0.
    """
    pts = [(float(t), float(p)) for t, p in samples]
    energy = 0.0
    for (t0, p0), (t1, p1) in zip(pts, pts[1:]):
        if t1 < t0:
            raise ValueError("power sample timestamps must be non-decreasing")
        energy += 0.5 * (p0 + p1) * (t1 - t0)
    return energy


def mean_power_watts(samples):
    """Time-weighted mean power over the sampled interval, or None."""
    pts = [(float(t), float(p)) for t, p in samples]
    if len(pts) < 2:
        return None
    span = pts[-1][0] - pts[0][0]
    if span <= 0:
        return None
    return trapezoid_energy_joules(pts) / span


def energy_per_query(samples, n_items, idle_power_watts=None, duration_seconds=None):
    """Gross (and optionally idle-subtracted net) joules per query.

    Returns a dict with None values when energy cannot be computed, so
    unmeasured energy is recorded as missing rather than estimated.
    """
    if n_items <= 0:
        raise ValueError("n_items must be positive")
    pts = [(float(t), float(p)) for t, p in samples]
    if len(pts) < 2:
        return {"energy_j_per_query_gross": None, "energy_j_per_query_net": None,
                "mean_power_watts": None, "n_power_samples": len(pts)}
    gross = trapezoid_energy_joules(pts)
    duration = duration_seconds if duration_seconds is not None else pts[-1][0] - pts[0][0]
    net = None
    if idle_power_watts is not None and duration is not None:
        net = gross - float(idle_power_watts) * float(duration)
    return {
        "energy_j_per_query_gross": gross / n_items,
        "energy_j_per_query_net": (net / n_items) if net is not None else None,
        "mean_power_watts": mean_power_watts(pts),
        "n_power_samples": len(pts),
    }


def cumulative_cost(upfront_seconds, per_query_seconds, n_queries):
    """Total GPU-seconds after n_queries: upfront + n * per-query."""
    if n_queries < 0:
        raise ValueError("n_queries must be >= 0")
    return float(upfront_seconds) + float(per_query_seconds) * int(n_queries)


def cumulative_costs(upfront_seconds, per_query_seconds, query_counts):
    """Cumulative-cost curve rows for the given query counts."""
    rows = []
    for n in query_counts:
        total = cumulative_cost(upfront_seconds, per_query_seconds, n)
        rows.append({
            "n_queries": int(n),
            "total_seconds": total,
            "total_gpu_hours": total / 3600.0,
            "per_query_seconds_amortized": (total / n) if n else None,
        })
    return rows


def breakeven_query_count(upfront_a, per_query_a, upfront_b, per_query_b):
    """Query count where total costs of A and B cross, or None.

    Solves upfront_a + n*per_query_a == upfront_b + n*per_query_b.
    Returns None when the lines are parallel or cross at n < 0 (one side
    is cheaper at every non-negative volume). The returned float is the
    exact crossing; use math.ceil for the first whole query count at
    which the initially-more-expensive side becomes no more expensive.
    """
    denom = float(per_query_a) - float(per_query_b)
    if denom == 0.0:
        return None
    n = (float(upfront_b) - float(upfront_a)) / denom
    return n if n >= 0 else None


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_fingerprint(payload):
    """Stable hash of a JSON-serializable config payload."""
    return sha256_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def write_csv_atomic(path, fieldnames, rows):
    """Write CSV via a temp file + rename so a crash cannot truncate it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def read_csv_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _yaml_scalar(text):
    text = text.strip()
    if text in ("", "null", "~"):
        return None
    if text in ("true", "True"):
        return True
    if text in ("false", "False"):
        return False
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [_yaml_scalar(part) for part in inner.split(",")] if inner else []
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def load_simple_yaml(path):
    """Parse the restricted YAML subset used by configs/infer_cost.yaml.

    Supports nested mappings by indentation, scalar values, inline lists,
    and block lists of scalars. No anchors, tags, or multiline strings.
    """
    lines = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, stripped))

    def parse_block(start, indent):
        if start >= len(lines):
            return None, start
        if lines[start][1].startswith("- "):
            items = []
            i = start
            while i < len(lines) and lines[i][0] == indent and lines[i][1].startswith("- "):
                items.append(_yaml_scalar(lines[i][1][2:]))
                i += 1
            return items, i
        mapping = {}
        i = start
        while i < len(lines) and lines[i][0] == indent and not lines[i][1].startswith("- "):
            key, sep, rest = lines[i][1].partition(":")
            if not sep:
                raise ValueError(f"bad YAML line: {lines[i][1]!r}")
            key = key.strip()
            rest = rest.strip()
            # Strip trailing comments on scalar lines.
            if rest and not rest.startswith(("[", '"', "'")) and " #" in rest:
                rest = rest.split(" #", 1)[0].strip()
            if rest:
                mapping[key] = _yaml_scalar(rest)
                i += 1
            elif i + 1 < len(lines) and lines[i + 1][0] > indent:
                value, i = parse_block(i + 1, lines[i + 1][0])
                mapping[key] = value
            else:
                mapping[key] = None
                i += 1
        return mapping, i

    if not lines:
        return {}
    result, _ = parse_block(0, lines[0][0])
    return result


class PowerSampler:
    """Poll GPU power draw in a background thread (~20 Hz by default).

    Prefers NVML (pynvml) and falls back to `nvidia-smi` streaming. When
    neither works, `method` is "unavailable" and no samples are recorded;
    callers must then report energy as unmeasured.
    """

    def __init__(self, interval_seconds=0.05, device_index=0):
        self.interval = float(interval_seconds)
        self.device_index = int(device_index)
        self.samples = []  # (perf_counter_seconds, watts)
        self.method = "unavailable"
        self._stop = threading.Event()
        self._thread = None
        self._nvml = None
        self._handle = None
        self._proc = None

    def _try_nvml(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            pynvml.nvmlDeviceGetPowerUsage(self._handle)
            self._nvml = pynvml
            self.method = "nvml"
            return True
        except Exception:
            self._nvml = None
            self._handle = None
            return False

    def _try_nvidia_smi(self):
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", f"--id={self.device_index}",
                 "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                 f"-lms={max(1, int(self.interval * 1000))}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self.method = "nvidia-smi"
            return True
        except Exception:
            self._proc = None
            return False

    def start(self):
        self.samples = []
        self._stop.clear()
        if self._try_nvml():
            self._thread = threading.Thread(target=self._poll_nvml, daemon=True)
        elif self._try_nvidia_smi():
            self._thread = threading.Thread(target=self._poll_smi, daemon=True)
        else:
            self.method = "unavailable"
            return self
        self._thread.start()
        return self

    def _poll_nvml(self):
        while not self._stop.is_set():
            try:
                watts = self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                self.samples.append((time.perf_counter(), watts))
            except Exception:
                break
            self._stop.wait(self.interval)

    def _poll_smi(self):
        try:
            for line in self._proc.stdout:
                if self._stop.is_set():
                    break
                try:
                    self.samples.append((time.perf_counter(), float(line.strip())))
                except ValueError:
                    continue
        except Exception:
            pass

    def stop(self):
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
        return list(self.samples)


def measure_idle_power(seconds=5.0, interval_seconds=0.05, device_index=0):
    """Measure idle GPU power for `seconds`; returns (watts_or_None, method)."""
    sampler = PowerSampler(interval_seconds=interval_seconds, device_index=device_index).start()
    if sampler.method == "unavailable":
        return None, sampler.method
    time.sleep(max(0.0, float(seconds)))
    samples = sampler.stop()
    return mean_power_watts(samples), sampler.method


# ---------------------------------------------------------------------------
# Adapter-application smoke verification (Qwen FT guard).
#
# The v3 FT measurement silently ran with the 32-sample smoke adapter
# instead of the Phase 4-2 adapter (notebook copy-cell selection bug;
# see docs/INFER_COST_PLAN.md §3.3). These helpers let the measurement
# script prove, before any block runs, that the adapter file's LoRA
# modules were all matched and loaded with trained (non-negligible)
# weights and that merging changed the model's outputs.
# ---------------------------------------------------------------------------

# Minimum median LoRA B-matrix norm for a trained adapter. The Phase 4-2
# adapter measures min 0.094 / median 0.43 over its 369 B matrices; a
# 2-step smoke adapter sits orders of magnitude below 0.01.
ADAPTER_B_NORM_MEDIAN_MIN = 0.01
# Minimum max-abs first-token logit change (base vs merged) on the fixed
# probe item. A trained adapter shifts logits by O(1); an unapplied or
# 2-step adapter leaves them unchanged up to bf16 noise (~1e-3).
PROBE_LOGIT_DIFF_MIN = 1e-2


def safetensors_keys(path):
    """Tensor names in a safetensors file, from the header only."""
    with Path(path).open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"safetensors header too short: {path}")
        (header_len,) = struct.unpack("<Q", raw)
        header = json.loads(stream.read(header_len))
    return [key for key in header if key != "__metadata__"]


def adapter_module_paths(keys):
    """LoRA target module paths named by adapter state-dict keys.

    Keys look like ``base_model.model.<module>.lora_A.weight`` (or
    ``.lora_B.weight``, ``.lora_embedding_A`` ...). The returned paths
    strip the PEFT ``base_model.model.`` prefix and the LoRA suffix, so
    they can be compared with module names in the wrapped base model
    (e.g. ``model.language_model.layers.0.self_attn.q_proj``).
    """
    paths = set()
    for key in keys:
        if ".lora_" not in key:
            continue
        path = key.split(".lora_", 1)[0]
        for prefix in ("base_model.model.", "base_model."):
            if path.startswith(prefix):
                path = path[len(prefix):]
                break
        paths.add(path)
    return sorted(paths)


def median_float(values):
    """Median of a non-empty numeric sequence (mean of middle pair)."""
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("median of empty sequence")
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def adapter_smoke_check(expected_modules, matched_modules, b_norms, probe_logit_diff,
                        b_norm_median_min=ADAPTER_B_NORM_MEDIAN_MIN,
                        probe_diff_min=PROBE_LOGIT_DIFF_MIN):
    """Decide whether an adapter demonstrably took effect.

    expected_modules / matched_modules: iterables of module paths (from
    the adapter file and from the loaded PEFT model). b_norms: LoRA B
    matrix norms after loading. probe_logit_diff: max-abs first-token
    logit change between base and merged model on the probe item.
    Returns (ok, reasons, stats); reasons lists every failed check.
    """
    expected = set(expected_modules)
    matched = set(matched_modules)
    reasons = []
    if not expected:
        reasons.append("adapter file names no LoRA target modules")
    missing = sorted(expected - matched)
    extra = sorted(matched - expected)
    if missing:
        reasons.append(f"{len(missing)} adapter target modules not matched "
                       f"(e.g. {missing[0]})")
    if extra:
        reasons.append(f"{len(extra)} matched modules absent from adapter file "
                       f"(e.g. {extra[0]})")
    b_median = median_float(b_norms) if b_norms else 0.0
    if not b_norms:
        reasons.append("no LoRA B matrices found after loading")
    elif b_median <= float(b_norm_median_min):
        reasons.append(f"median LoRA B norm {b_median:.3g} <= {b_norm_median_min:g} "
                       "(adapter weights look untrained)")
    if probe_logit_diff is None or float(probe_logit_diff) <= float(probe_diff_min):
        reasons.append(f"probe logit max-abs diff {probe_logit_diff} <= {probe_diff_min:g} "
                       "(merged model behaves like the base model)")
    stats = {
        "adapter_modules_expected": len(expected),
        "adapter_modules_matched": len(matched & expected),
        "adapter_b_norm_median": b_median,
        "adapter_b_norm_min": min((float(v) for v in b_norms), default=0.0),
        "probe_logit_max_abs_diff": (None if probe_logit_diff is None
                                      else float(probe_logit_diff)),
    }
    return (not reasons), reasons, stats
