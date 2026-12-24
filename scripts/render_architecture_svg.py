"""Render the repository's architecture diagram JSON for docs and GitHub Pages."""

from __future__ import annotations

import argparse
import html
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIAGRAM_PATH = (
    ROOT / ".github" / "extensions" / "quant-factor-research-architecture" / "diagram.json"
)
DATA_PATH = ROOT / "docs" / "diagram.json"
SVG_PATH = ROOT / "docs" / "architecture" / "quant-factor-research-architecture.svg"
WIDTH = 1000
HEIGHT = 960
NODE_WIDTH = 190
NODE_HEIGHT = 96


def escape(value: str) -> str:
    return html.escape(value, quote=True)


def center(node: dict) -> tuple[float, float]:
    return node["x"] * 10, 145 + (node["y"] - 10) * 9


def render_svg(diagram: dict) -> str:
    nodes = diagram["nodes"]
    node_by_id = {node["id"]: node for node in nodes}
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title description">',
        f'  <title id="title">{escape(diagram["projectName"])}</title>',
        f'  <desc id="description">{escape(diagram["summary"])}</desc>',
        "  <defs>",
        '    <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">',
        '      <path d="M0,0 L8,4 L0,8 z" fill="#91a6bf"/>',
        "    </marker>",
        "  </defs>",
        '  <rect width="100%" height="100%" rx="18" fill="#f3f6fb"/>',
        '  <text x="30" y="52" fill="#17263c" font-family="Segoe UI, Microsoft JhengHei, sans-serif" font-size="26" font-weight="700">',
        f"    {escape(diagram['projectName'])}",
        "  </text>",
        '  <text x="30" y="80" fill="#52647e" font-family="Segoe UI, Microsoft JhengHei, sans-serif" font-size="14">',
        f"    {escape(diagram['summary'])}",
        "  </text>",
    ]

    for edge in diagram["edges"]:
        source = node_by_id[edge["source"]]
        target = node_by_id[edge["target"]]
        start = center(source)
        end = center(target)
        dx, dy = end[0] - start[0], end[1] - start[1]
        scale = min(90 / max(abs(dx), 1), 54 / max(abs(dy), 1))
        x1, y1 = start[0] + dx * scale, start[1] + dy * scale
        x2, y2 = end[0] - dx * scale, end[1] - dy * scale
        bend = y1 + (y2 - y1) / 2
        parts.append(
            f'  <path d="M{x1:.1f},{y1:.1f} C{x1:.1f},{bend:.1f} {x2:.1f},{bend:.1f} {x2:.1f},{y2:.1f}" '
            'fill="none" stroke="#91a6bf" stroke-width="2.2" marker-end="url(#arrow)"/>'
        )

    for node in nodes:
        cx, cy = center(node)
        x, y = cx - NODE_WIDTH / 2, cy - NODE_HEIGHT / 2
        parts.extend(
            [
                f'  <g aria-label="{escape(node["title"])}">',
                f'    <rect x="{x:.1f}" y="{y:.1f}" width="{NODE_WIDTH}" height="{NODE_HEIGHT}" rx="13" fill="#fff" stroke="#c9d8e9" stroke-width="1.5"/>',
                f'    <path d="M{x + 3:.1f},{y + 14:.1f} v{NODE_HEIGHT - 28} a5,5 0 0 0 5,5 h0" stroke="#3978c5" stroke-width="5" fill="none"/>',
            ]
        )
        title_lines = textwrap.wrap(node["title"], width=11, break_long_words=True) or [
            node["title"]
        ]
        title_lines = title_lines[:2]
        first_y = cy - 5 if len(title_lines) == 1 else cy - 13
        parts.append(
            f'    <text x="{cx:.1f}" y="{first_y:.1f}" text-anchor="middle" fill="#17263c" '
            'font-family="Segoe UI, Microsoft JhengHei, sans-serif" font-size="15" font-weight="700">'
        )
        for index, line in enumerate(title_lines):
            dy = "0" if index == 0 else "18"
            parts.append(f'      <tspan x="{cx:.1f}" dy="{dy}">{escape(line)}</tspan>')
        parts.extend(
            [
                "    </text>",
                f'    <text x="{cx:.1f}" y="{cy + 25:.1f}" text-anchor="middle" fill="#667992" '
                f'font-family="Segoe UI, Microsoft JhengHei, sans-serif" font-size="12">{escape(node["group"])}</text>',
                "  </g>",
            ]
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_json(diagram: dict) -> str:
    return json.dumps(diagram, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="check whether generated docs files match diagram.json without writing files",
    )
    args = parser.parse_args()

    diagram = json.loads(DIAGRAM_PATH.read_text(encoding="utf-8"))
    expected_files = {
        SVG_PATH: render_svg(diagram),
        DATA_PATH: render_json(diagram),
    }

    if args.check:
        for path, expected in expected_files.items():
            if not path.exists():
                print(f"Generated file is missing: {path.relative_to(ROOT)}")
                return 1
            if path.read_text(encoding="utf-8") != expected:
                print(
                    f"{path.relative_to(ROOT)} is out of date; run python scripts/render_architecture_svg.py"
                )
                return 1
        print("GitHub Pages diagram data and architecture SVG match diagram.json.")
        return 0

    for path, content in expected_files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"Generated {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
