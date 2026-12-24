"""把 factor-research skill 與 qfr 框架打包成可獨立使用的 zip。"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".claude" / "skills" / "factor-research"
FRAMEWORK = ["run_research.py", "requirements.txt", "tickers_tw.txt", "src/qfr", "tests"]


def files(path: Path):
    found = [path] if path.is_file() else sorted(path.rglob("*"))
    return [f for f in found if f.is_file() and "__pycache__" not in f.parts]


def main() -> None:
    out = ROOT / "dist" / "factor-research.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files(SKILL):
            z.write(f, Path("factor-research") / f.relative_to(SKILL))
        for item in FRAMEWORK:
            for f in files(ROOT / item):
                z.write(f, Path("factor-research/framework") / f.relative_to(ROOT))
    print(f"Generated {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
