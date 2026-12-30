"""Write reports/card.json, the portfolio card, from results.json.

The text comes from tokens and the thumbnail is drawn from the 25 CAPM and three-factor intercepts of the paper's
period, so the card carries no typed number.

    python tools/make_card.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

DESC = ("Built the market, size and value factors the paper's way and rebuilt Tables 1 to 11 on 25 size and "
        "book-to-market portfolios, 1963-1991, with the bond factors priced off FRED yields. Three-factor slopes "
        "within {{results.regressions_vs_paper.three_factor.s.mean_abs_gap:.2f}} of the paper's and all "
        "{{results.prose.claims_n}} claims hold. Run unchanged to {{results.prose.oos_end}}: the factors still "
        "explain {{results.out_of_sample.regressions.three_factor.mean_R2:.0%}} of monthly variation, but the size "
        "premium and the January effect are gone and the model is rejected.")


def thumb(res: dict) -> str:
    capm = np.asarray(res["paper_period"]["regressions"]["capm"]["a"])
    ff3 = np.asarray(res["paper_period"]["regressions"]["three_factor"]["a"])
    top = max(np.abs(capm).max(), np.abs(ff3).max())
    mid, half = 88.0, 58.0
    y = lambda v: mid - v / top * half  # noqa: E731
    parts = []
    for i in range(25):
        x0 = 22 + i * 11.2
        for dx, v, col in ((0, capm[i], "#B5432F"), (4.4, ff3[i], "#1F5C3E")):
            y0, y1 = sorted((y(0), y(v)))
            parts.append(f'<rect x="{x0 + dx:.1f}" y="{y0:.1f}" width="3.8" height="{max(y1 - y0, 0.4):.1f}" fill="{col}"/>')
    return ('<svg viewBox="0 0 320 160" preserveAspectRatio="none">'
            '<text x="160" y="16" font-family="IBM Plex Mono,monospace" font-size="8.5" fill="rgba(20,30,20,.45)" '
            'text-anchor="middle">INTERCEPTS OF 25 PORTFOLIOS: CAPM vs THREE-FACTOR</text>'
            f'<line x1="18" y1="{mid}" x2="304" y2="{mid}" stroke="#9aa5b1" stroke-width="0.8"/>'
            + "".join(parts) + "</svg>")


if __name__ == "__main__":
    ctx = load_context(ROOT)
    card = {"tag": "Replication",
            "title": "Do Size and Value Stand for Real Risks? Replicating Fama & French (1993)",
            "desc": render_text(DESC, ctx),
            "stack": ["Python", "pandas", "OLS", "GRS test"],
            "page": "projects/fama-french-1993-three-factor-replication.html",
            "thumb": thumb(ctx["results"])}
    out = ROOT / "reports" / "card.json"
    out.write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out.relative_to(ROOT))
