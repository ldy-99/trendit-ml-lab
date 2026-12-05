"""같은 이벤트에 두 모델을 적용하는 실험. compare_24h.py에서 공통 행 선택과 학습 과정을 확인한다."""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trendit_lab.compare_24h import run_comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two forests on the same 24h-observed events")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.toml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("comparison_24h_%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "reports" / "runs" / stamp
    run_comparison(ROOT, args.config.resolve(), output.resolve())
