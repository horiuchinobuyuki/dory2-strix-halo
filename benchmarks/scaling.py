"""Generate benchmarks/scaling.svg from benchmarks/serving/*.json (standard library only)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVING = HERE / "serving"

C_D2S = "#059669"
C_P95 = "#475569"
C_MIX = "#0284c7"


def load_serving():
    concs = [1, 2, 4, 8, 16, 32]
    rows = []
    for c in concs:
        d = json.loads((SERVING / f"c{c}.json").read_text())
        rows.append(
            {
                "c": c,
                "tps": float(d["throughput"]),
                "ttft_p50_s": float(d["ttft_ms"][0]) / 1000.0,
                "ttft_p95_s": float(d["ttft_ms"][1]) / 1000.0,
            }
        )
    mix = json.loads((SERVING / "mixed.json").read_text())
    mixed = {
        "c": 8,
        "tps": float(mix["throughput"]),
        "ttft_p50_s": float(mix["ttft_ms"][0]) / 1000.0,
        "ttft_p95_s": float(mix["ttft_ms"][1]) / 1000.0,
    }
    return rows, mixed


def render():
    rows, mixed = load_serving()
    W, H = 880, 340
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="d2s concurrency throughput and TTFT latency on Radeon 8060S">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #1f2328; font-size: 11px; }',
        "    .title { font-size: 13.5px; font-weight: 600; }",
        "    .tick { font-size: 10px; fill: #57606a; }",
        "    .axis { font-size: 11px; font-weight: 500; fill: #24292f; }",
        "    .lbl { font-size: 10.5px; font-weight: 600; }",
        "    .lbl-sub { font-size: 10px; fill: #57606a; font-weight: 400; }",
        "  </style>",
        f'  <rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#d0d7de" stroke-width="1.2"/>',
        '  <line x1="440" y1="48" x2="440" y2="322" stroke="#eaeef2" stroke-width="1.2"/>',
        # Top legend
        f'  <path d="M26 26 h24" stroke="{C_D2S}" stroke-width="2.4"/>',
        f'  <circle cx="38" cy="26" r="3.6" stroke="{C_D2S}" stroke-width="1.6" fill="{C_D2S}"/>',
        f'  <text x="56" y="30" style="font-weight:600;fill:{C_D2S}">d2s Q5H · Fixed K=2 (throughput / TTFT p50)</text>',
        f'  <path d="M352 26 h24" stroke="{C_P95}" stroke-width="2.0" stroke-dasharray="5 3"/>',
        f'  <circle cx="364" cy="26" r="3.4" stroke="{C_P95}" stroke-width="1.6" fill="#ffffff"/>',
        f'  <text x="382" y="30" style="font-weight:500;fill:{C_P95}">d2s Q5H · TTFT P95</text>',
        f'  <polygon points="552,21.5 556.5,26 552,30.5 547.5,26" fill="{C_MIX}" stroke="#ffffff" stroke-width="1"/>',
        f'  <text x="564" y="30" style="font-weight:600;fill:{C_MIX}">Mixed K=1..4 (C=8)</text>',
    ]

    # Left Panel: Aggregate output throughput (tok/s), step = 35 -> 0..140
    l_left = 58
    l_step = 35
    parts.append(f'  <text class="title" x="{l_left}" y="66">Aggregate output throughput (tok/s)</text>')
    for t in range(5):
        y = 274 - t * 46
        parts.append(
            f'  <path d="M{l_left} {y} h345" stroke="#eaeef2"/><text class="tick" x="{l_left - 9}" y="{y + 3.5}" text-anchor="end">{t * l_step}</text>'
        )
    parts.append(f'  <line x1="{l_left}" y1="90" x2="{l_left}" y2="274" stroke="#8c959f" stroke-width="1.1"/>')
    parts.append(f'  <line x1="{l_left}" y1="274" x2="{l_left + 345}" y2="274" stroke="#8c959f" stroke-width="1.1"/>')

    l_pts = []
    for i, r in enumerate(rows):
        xp = l_left + i * 69
        yp = 274 - 46 * (r["tps"] / l_step)
        l_pts.append((xp, yp, r["tps"]))
        parts.append(
            f'  <line x1="{xp}" y1="274" x2="{xp}" y2="278" stroke="#8c959f"/><text class="tick" x="{xp}" y="292" text-anchor="middle">{r["c"]}</text>'
        )

    parts.append(
        f'  <polyline fill="none" stroke="{C_D2S}" stroke-width="2.5" points="{" ".join(f"{x},{y:.2f}" for x, y, _ in l_pts)}"/>'
    )
    for idx, (x, y, v) in enumerate(l_pts):
        parts.append(
            f'  <circle cx="{x}" cy="{y:.2f}" r="3.9" stroke="#ffffff" stroke-width="1.2" fill="{C_D2S}"><title>C={rows[idx]["c"]}: {v:.2f} tok/s</title></circle>'
        )
        if idx in (0, 3, 5):
            dy = -10 if idx != 0 else -9
            anchor = "start" if idx == 0 else ("end" if idx == 5 else "middle")
            dx = 4 if idx == 0 else (-4 if idx == 5 else 0)
            parts.append(
                f'  <text x="{x + dx}" y="{y + dy:.1f}" text-anchor="{anchor}" class="lbl" style="fill:{C_D2S}">{v:.1f}</text>'
            )

    # Mixed-K diamond at C=8 (i=3)
    mx = l_left + 3 * 69
    my = 274 - 46 * (mixed["tps"] / l_step)
    parts += [
        f'  <polygon points="{mx},{my - 5.2:.2f} {mx + 5.2},{my:.2f} {mx},{my + 5.2:.2f} {mx - 5.2},{my:.2f}" fill="{C_MIX}" stroke="#ffffff" stroke-width="1.2"><title>Mixed K=1..4 (C=8): {mixed["tps"]:.2f} tok/s</title></polygon>',
        f'  <text x="{mx + 9}" y="{my + 4:.1f}" class="lbl" style="fill:{C_MIX}">Mixed-K {mixed["tps"]:.1f}</text>',
        f'  <text class="axis" x="{l_left + 172}" y="318" text-anchor="middle">Concurrent requests (C)</text>',
    ]

    # Right Panel: TTFT p50 & p95 (seconds, lower is faster), step = 12 -> 0..48s
    r_left = 498
    r_step = 12
    parts.append(f'  <text class="title" x="{r_left}" y="66">TTFT median &amp; P95 (seconds, lower is faster)</text>')
    for t in range(5):
        y = 274 - t * 46
        parts.append(
            f'  <path d="M{r_left} {y} h345" stroke="#eaeef2"/><text class="tick" x="{r_left - 9}" y="{y + 3.5}" text-anchor="end">{t * r_step}</text>'
        )
    parts.append(f'  <line x1="{r_left}" y1="90" x2="{r_left}" y2="274" stroke="#8c959f" stroke-width="1.1"/>')
    parts.append(f'  <line x1="{r_left}" y1="274" x2="{r_left + 345}" y2="274" stroke="#8c959f" stroke-width="1.1"/>')

    p50_pts = []
    p95_pts = []
    for i, r in enumerate(rows):
        xp = r_left + i * 69
        y50 = 274 - 46 * (r["ttft_p50_s"] / r_step)
        y95 = 274 - 46 * (r["ttft_p95_s"] / r_step)
        p50_pts.append((xp, y50, r["ttft_p50_s"]))
        p95_pts.append((xp, y95, r["ttft_p95_s"]))
        parts.append(
            f'  <line x1="{xp}" y1="274" x2="{xp}" y2="278" stroke="#8c959f"/><text class="tick" x="{xp}" y="292" text-anchor="middle">{r["c"]}</text>'
        )

    parts.append(
        f'  <polyline fill="none" stroke="{C_P95}" stroke-width="2.0" stroke-dasharray="5 3" points="{" ".join(f"{x},{y:.2f}" for x, y, _ in p95_pts)}"/>'
    )
    for idx, (x, y, v) in enumerate(p95_pts):
        parts.append(
            f'  <circle cx="{x}" cy="{y:.2f}" r="3.6" stroke="{C_P95}" stroke-width="1.7" fill="#ffffff"><title>C={rows[idx]["c"]} P95: {v:.2f}s</title></circle>'
        )
    parts.append(
        f'  <text x="{p95_pts[-1][0] - 8}" y="{p95_pts[-1][1] - 8:.1f}" text-anchor="end" class="lbl-sub" style="fill:{C_P95};font-weight:600">P95: {p95_pts[-1][2]:.1f}s</text>'
    )

    parts.append(
        f'  <polyline fill="none" stroke="{C_D2S}" stroke-width="2.4" points="{" ".join(f"{x},{y:.2f}" for x, y, _ in p50_pts)}"/>'
    )
    for idx, (x, y, v) in enumerate(p50_pts):
        parts.append(
            f'  <circle cx="{x}" cy="{y:.2f}" r="3.8" stroke="#ffffff" stroke-width="1.1" fill="{C_D2S}"><title>C={rows[idx]["c"]} p50: {v:.2f}s</title></circle>'
        )
    parts.append(
        f'  <text x="{p50_pts[-1][0] - 6}" y="{p50_pts[-1][1] - 9:.1f}" text-anchor="end" class="lbl" style="fill:{C_D2S}">p50: {p50_pts[-1][2]:.2f}s</text>'
    )

    # Mixed-K p95 diamond at C=8 (i=3)
    rx8 = r_left + 3 * 69
    ry8_95 = 274 - 46 * (mixed["ttft_p95_s"] / r_step)
    parts += [
        f'  <polygon points="{rx8},{ry8_95 - 4.8:.2f} {rx8 + 4.8},{ry8_95:.2f} {rx8},{ry8_95 + 4.8:.2f} {rx8 - 4.8},{ry8_95:.2f}" fill="{C_MIX}" stroke="#ffffff" stroke-width="1.1"><title>Mixed K=1..4 (C=8) P95: {mixed["ttft_p95_s"]:.2f}s</title></polygon>',
        f'  <text class="axis" x="{r_left + 172}" y="318" text-anchor="middle">Concurrent requests (C)</text>',
    ]

    parts.append("</svg>\n")
    (HERE / "scaling.svg").write_text("\n".join(parts))


if __name__ == "__main__":
    render()
