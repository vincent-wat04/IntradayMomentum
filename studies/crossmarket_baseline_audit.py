"""Fresh v5 baseline and canonical-input manifest gate for cross-market research."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TAB = REPO / "outputs" / "tables"
TOLERANCE = 0.03
REFERENCE = {"全 19-26": 2.260, "dev 19-22": 1.706, "test 23-26": 2.877}


def manifest_audit(root):
    manifest = REPO / "data" / "MANIFEST_sandbox_2026-10.md5"
    rows = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        path = root / rel
        actual = hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else ""
        rows.append(dict(path=rel, expected_md5=expected, actual_md5=actual,
                         exists=path.exists(), matched=(actual == expected)))
    return pd.DataFrame(rows)


def fresh_tearsheet(root):
    env = dict(os.environ)
    env["ETFT_DATA"] = str(root)
    # tearsheet_v5.py writes ../outputs relative to studies/. Its cwd must therefore
    # be HERE, otherwise a sibling worktree output is refreshed while this audit
    # reads the repository-local stale artifact.
    subprocess.run([sys.executable, str(HERE / "tearsheet_v5.py")], cwd=HERE, env=env, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="run tearsheet_v5.py before evaluating artifacts")
    args = parser.parse_args()
    root = Path(os.environ.get("ETFT_DATA", "/projects/sandbox/data")).resolve()
    if not root.exists():
        raise FileNotFoundError(f"ETFT_DATA root missing: {root}")
    if args.fresh:
        fresh_tearsheet(root)
    periods_path = TAB / "tearsheet_v5_periods.csv"
    periods = pd.read_csv(periods_path)
    values = periods[periods["序列"].eq("① v5")].set_index("期间")["Sharpe"]
    manifest = manifest_audit(root)
    manifest.to_csv(TAB / "cross_market_input_manifest_audit.csv", index=False)
    rows = []
    for period, reference in REFERENCE.items():
        actual = float(values.loc[period])
        rows.append(dict(configuration="① v5", period=period, reference_sharpe=reference,
                         reproduced_sharpe=actual, difference=actual - reference,
                         tolerance=TOLERANCE, reproduction_passed=abs(actual - reference) <= TOLERANCE,
                         manifest_passed=bool(manifest.matched.all()), fresh_run=args.fresh))
    result = pd.DataFrame(rows)
    result["overall_gate_passed"] = result.reproduction_passed & result.manifest_passed & result.fresh_run
    result.to_csv(TAB / "cross_market_v5_baseline_reproduction.csv", index=False)
    metadata = dict(
        generated_at=datetime.now(timezone.utc).isoformat(), fresh_run=bool(args.fresh),
        resolved_etft_data=str(root), output_file=str(periods_path), manifest_file=str(REPO / "data" / "MANIFEST_sandbox_2026-10.md5"),
        manifest_matches=int(manifest.matched.sum()), manifest_total=len(manifest),
    )
    (TAB / "cross_market_v5_baseline_reproduction.json").write_text(json.dumps(metadata, indent=2))
    print(result.to_string(index=False))
    print(f"manifest matches {metadata['manifest_matches']}/{metadata['manifest_total']}")


if __name__ == "__main__":
    main()
