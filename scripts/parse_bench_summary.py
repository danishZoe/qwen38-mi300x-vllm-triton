"""Summarize vllm bench JSON results in a directory."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(target_dir: str) -> None:
    p_dir = Path(target_dir)
    rows = {}
    for p in sorted(p_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "output_throughput" not in d:
            continue
        rows[p.stem] = {
            "output_throughput": round(float(d.get("output_throughput", 0.0)), 2),
            "total_token_throughput": round(float(d.get("total_token_throughput", 0.0)), 2),
            "mean_ttft_ms": round(float(d.get("mean_ttft_ms", 0.0)), 2),
            "mean_tpot_ms": round(float(d.get("mean_tpot_ms", 0.0)), 2),
            "median_tpot_ms": round(float(d.get("median_tpot_ms", 0.0)), 2),
            "mean_itl_ms": round(float(d.get("mean_itl_ms", 0.0)), 2),
            "median_itl_ms": round(float(d.get("median_itl_ms", 0.0)), 2),
            "p99_itl_ms": round(float(d.get("p99_itl_ms", 0.0)), 2),
            "mean_e2el_ms": round(float(d.get("mean_e2el_ms", 0.0)), 2),
        }
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
