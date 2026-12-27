"""Generate benchmarks/overview.svg from measured CSV files (standard library only)."""

import csv
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent

C_D2S = "#059669"
C_VLLM = "#d97706"
C_LLAMA = "#7e22ce"


def read_csv(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def load_engine_points():
    speed = read_csv("engines.csv")
    greedy = read_csv("greedy.csv")
    sampling = read_csv("sampling.csv")

    def decode_tps(cfg):
        vals = [float(r["tokens_per_second"]) for r in speed if r["config"] == cfg]
        assert len(vals) == 3
        return median(vals)

    def acc60(rows, cfg):
        vals = [int(r["exact"]) for r in rows if r["config"] == cfg]
        assert len(vals) == 60
        return 100.0 * sum(vals) / len(vals)

    specs = [
        ("llama-bf16", "BF16", C_LLAMA),
        ("vllm-bf16", "BF16", C_VLLM),
        ("d2s-bf16", "BF16", C_D2S),
        ("llama-q5", "Q5_K_M", C_LLAMA),
        ("d2s-q5h", "Q5H", C_D2S),
    ]
    out = {}
    for cfg, quant, color in specs:
        out[cfg] = {
            "id": cfg,
            "quant": quant,
            "color": color,
            "tps": decode_tps(cfg),
            "greedy": acc60(greedy, cfg),
            "sampling": acc60(sampling, cfg),
        }
    return out


def load_loop_points():
    speed = read_csv("speed.csv")
    depth = read_csv("depth.csv")

    by_cfg_f1 = {}
    by_cfg_em = {}
    for r in depth:
        if r["study"] == "long-greedy" and r["id"].split("/")[0] in ("hotpotqa", "qasper"):
            by_cfg_f1.setdefault(r["config"], []).append(float(r["f1"]))
            by_cfg_em.setdefault(r["config"], []).append(int(r["exact"]))

    out = {}
    for cfg in ["11", "22", "33", "44", "14", "24"]:
        t16 = [r for r in speed if r["config"] == cfg and int(r["input"]) == 16384]
        assert len(t16) == 3
        f1s = by_cfg_f1[cfg]
        ems = by_cfg_em[cfg]
        assert len(f1s) == 200 and len(ems) == 200
        out[cfg] = {
            "cfg": cfg,
            "ttft_s": median(float(r["ttft_ms"]) for r in t16) / 1000.0,
            "tps_16k": median(float(r["tokens_per_second"]) for r in t16),
            "em": 100.0 * mean(ems),
            "f1": 100.0 * mean(f1s),
        }
    return out


def render_svg():
    engines = load_engine_points()
    loops = load_loop_points()

    W, H = 880, 405
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="d2s speed and accuracy benchmarks on AMD Radeon 8060S">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; fill: #1f2328; }',
        "    .title { font-size: 13.5px; font-weight: 600; }",
        "    .sub { font-size: 11px; fill: #57606a; }",
        "    .axis { font-size: 11px; font-weight: 500; fill: #24292f; }",
        "    .tick { font-size: 10px; fill: #57606a; }",
        "    .lbl { font-size: 11px; font-weight: 600; }",
        "    .lbl-sub { font-size: 10px; fill: #57606a; font-weight: 400; }",
        "    .legend { font-size: 10.5px; fill: #24292f; }",
        "    .eng-leg { font-size: 11px; font-weight: 600; }",
        "    .badge { font-size: 10.5px; font-weight: 600; fill: #065f46; }",
        "  </style>",
        "  <defs>",
        '    <marker id="arrow-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_D2S}"/>',
        "    </marker>",
        "  </defs>",
        f'  <rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#d0d7de" stroke-width="1.2"/>',
        '  <line x1="440" y1="20" x2="440" y2="385" stroke="#eaeef2" stroke-width="1.2"/>',
    ]

    # ---------------- Left Panel: Decode Throughput vs 60-Q Cross-Engine Accuracy ----------------
    lx0, lx1 = 52, 418
    ly0, ly1 = 80, 338
    x_min, x_max = 8.0, 66.0
    y_min, y_max = 60.0, 100.0

    def lx(v):
        return lx0 + (v - x_min) / (x_max - x_min) * (lx1 - lx0)

    def ly(v):
        return ly1 - (v - y_min) / (y_max - y_min) * (ly1 - ly0)

    lines += [
        '  <text x="22" y="30" class="title">Decode throughput vs. 60-question accuracy (K=2)</text>',
        '  <text x="22" y="47" class="sub">4,096 + 256 tokens · JCommonsenseQA + GSM8K · Radeon 8060S</text>',
        f'  <rect x="22" y="57" width="9" height="9" rx="2" fill="{C_D2S}"/>',
        f'  <text x="35" y="65.5" class="eng-leg" style="fill:{C_D2S}">d2s</text>',
        f'  <rect x="68" y="57" width="9" height="9" rx="2" fill="{C_VLLM}"/>',
        f'  <text x="81" y="65.5" class="eng-leg" style="fill:{C_VLLM}">vLLM</text>',
        f'  <rect x="124" y="57" width="9" height="9" rx="2" fill="{C_LLAMA}"/>',
        f'  <text x="137" y="65.5" class="eng-leg" style="fill:{C_LLAMA}">llama.cpp</text>',
        '  <line x1="204" y1="56" x2="204" y2="68" stroke="#d0d7de" stroke-width="1.2"/>',
        '  <circle cx="218" cy="61.5" r="3.6" fill="#24292f"/>',
        '  <text x="226" y="65.5" class="legend">Greedy</text>',
        '  <circle cx="277" cy="61.5" r="3.4" fill="#ffffff" stroke="#24292f" stroke-width="1.8"/>',
        '  <text x="285" y="65.5" class="legend">Sampling (1×)</text>',
        f'  <rect x="{lx0}" y="{ly(89.2):.1f}" width="{lx1 - lx0}" height="{ly(80.8) - ly(89.2):.1f}" fill="#f0fdf4" opacity="0.85"/>',
    ]

    for yv in [60, 70, 80, 90, 100]:
        yp = ly(yv)
        lines.append(
            f'  <line x1="{lx0}" y1="{yp:.1f}" x2="{lx1}" y2="{yp:.1f}" stroke="#eaeef2" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{lx0 - 6}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>'
        )

    for xv in [10, 20, 30, 40, 50, 60]:
        xp = lx(xv)
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{ly0}" x2="{xp:.1f}" y2="{ly1}" stroke="#f3f5f7" stroke-width="1"/>'
        )
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{ly1}" x2="{xp:.1f}" y2="{ly1 + 4}" stroke="#8c959f" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{xp:.1f}" y="{ly1 + 16}" text-anchor="middle" class="tick">{xv}</text>'
        )

    lines += [
        f'  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly1}" stroke="#8c959f" stroke-width="1.2"/>',
        f'  <line x1="{lx0}" y1="{ly1}" x2="{lx1}" y2="{ly1}" stroke="#8c959f" stroke-width="1.2"/>',
        f'  <text x="{(lx0 + lx1) / 2:.1f}" y="380" text-anchor="middle" class="axis">Decode throughput (tok/s, higher is faster →)</text>',
        f'  <text x="15" y="{(ly0 + ly1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 15 {(ly0 + ly1) / 2:.1f})" class="axis">Accuracy (%)</text>',
    ]

    # Fair quantized-to-quantized speedup arrow: llama.cpp Q5_K_M -> d2s Q5H
    p_lq = engines["llama-q5"]
    p_q5h = engines["d2s-q5h"]
    ratio_q = p_q5h["tps"] / p_lq["tps"]
    ay = ly(70.0)
    mid_x = (lx(p_lq["tps"]) + lx(p_q5h["tps"])) / 2
    lines += [
        f'  <line x1="{lx(p_lq["tps"]) + 4:.1f}" y1="{ay:.1f}" x2="{lx(p_q5h["tps"]) - 6:.1f}" y2="{ay:.1f}" stroke="{C_D2S}" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arrow-green)"/>',
        f'  <rect x="{mid_x - 68:.1f}" y="{ay - 21:.1f}" width="136" height="17" rx="4" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>',
        f'  <text x="{mid_x:.1f}" y="{ay - 9:.1f}" text-anchor="middle" class="badge">{ratio_q:.2f}× vs llama Q5_K_M</text>',
    ]

    for e in engines.values():
        xp = lx(e["tps"])
        yg, ys = ly(e["greedy"]), ly(e["sampling"])
        c = e["color"]
        if e["id"] == "d2s-q5h":
            lines.append(
                f'  <circle cx="{xp:.1f}" cy="{yg:.1f}" r="9.5" fill="{c}" opacity="0.16"/>'
            )
            lines.append(
                f'  <circle cx="{xp:.1f}" cy="{ys:.1f}" r="9.5" fill="{c}" opacity="0.16"/>'
            )
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{yg:.1f}" x2="{xp:.1f}" y2="{ys:.1f}" stroke="{c}" stroke-width="1.4" opacity="0.45"/>'
        )
        lines.append(
            f'  <circle cx="{xp:.1f}" cy="{yg:.1f}" r="4.3" fill="{c}" stroke="#ffffff" stroke-width="1.1"/>'
        )
        lines.append(
            f'  <circle cx="{xp:.1f}" cy="{ys:.1f}" r="4.0" fill="#ffffff" stroke="{c}" stroke-width="1.9"/>'
        )

    def callout(eng_id, side, dx_line, dy_line, anchor, label_text=None):
        e = engines[eng_id]
        xp = lx(e["tps"])
        y_ref = ly(e["greedy"]) if side == "top" else ly(e["sampling"])
        y_start = y_ref - 6 if side == "top" else y_ref + 6
        tx, ty_line = xp + dx_line, y_ref + dy_line
        lbl = label_text or e["quant"]
        sub = f'{e["tps"]:.1f} tok/s'
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{y_start:.1f}" x2="{tx:.1f}" y2="{ty_line:.1f}" stroke="{e["color"]}" stroke-width="1" opacity="0.7"/>'
        )
        if side == "top":
            lines.append(
                f'  <text x="{tx:.1f}" y="{ty_line - 14:.1f}" text-anchor="{anchor}" class="lbl" style="fill:{e["color"]}">{lbl}</text>'
            )
            lines.append(
                f'  <text x="{tx:.1f}" y="{ty_line - 3:.1f}" text-anchor="{anchor}" class="lbl-sub">{sub}</text>'
            )
        else:
            lines.append(
                f'  <text x="{tx:.1f}" y="{ty_line + 11:.1f}" text-anchor="{anchor}" class="lbl" style="fill:{e["color"]}">{lbl}</text>'
            )
            lines.append(
                f'  <text x="{tx:.1f}" y="{ty_line + 22:.1f}" text-anchor="{anchor}" class="lbl-sub">{sub}</text>'
            )

    # Alternate callouts so zero labels collide across 14.7 .. 59.6 tok/s
    callout("llama-bf16", "bottom", -8, 18, "middle")
    callout("vllm-bf16", "top", -2, -16, "middle")
    callout("d2s-bf16", "bottom", 0, 18, "middle")
    callout("llama-q5", "top", 10, -16, "middle")
    callout("d2s-q5h", "top", -10, -16, "end", "Q5H (default)")

    # ---------------- Right Panel: 16K Prefill Latency vs 200-Q LongBench F1 ----------------
    rx0, rx1 = 498, 858
    ry0, ry1 = 80, 338
    rx_min, rx_max = 3.5, 10.6
    ry_min, ry_max = 48.0, 63.0

    def rx(v):
        return rx0 + (v - rx_min) / (rx_max - rx_min) * (rx1 - rx0)

    def ry(v):
        return ry1 - (v - ry_min) / (ry_max - ry_min) * (ry1 - ry0)

    lines += [
        '  <text x="462" y="30" class="title">16K prefill latency vs. LongBench F1 (d2s Q5H)</text>',
        '  <text x="462" y="47" class="sub">16,384-token TTFT · 200 questions (HotpotQA + Qasper) · last_loop</text>',
        '  <circle cx="468" cy="61.5" r="3.8" fill="#475569"/>',
        '  <text x="476" y="65.5" class="legend">Fixed K (prefix = tail/decode)</text>',
        f'  <circle cx="642" cy="61.5" r="4.2" fill="{C_D2S}"/>',
        '  <text x="650" y="65.5" class="legend">Split-K (fast prefix + K=4 tail/decode)</text>',
    ]

    for yv in [48, 52, 56, 60]:
        yp = ry(yv)
        lines.append(
            f'  <line x1="{rx0}" y1="{yp:.1f}" x2="{rx1}" y2="{yp:.1f}" stroke="#eaeef2" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{rx0 - 7}" y="{yp + 3.5:.1f}" text-anchor="end" class="tick">{yv}%</text>'
        )

    for xv in [4, 5, 6, 7, 8, 9, 10]:
        xp = rx(xv)
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{ry0}" x2="{xp:.1f}" y2="{ry1}" stroke="#f3f5f7" stroke-width="1"/>'
        )
        lines.append(
            f'  <line x1="{xp:.1f}" y1="{ry1}" x2="{xp:.1f}" y2="{ry1 + 4}" stroke="#8c959f" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{xp:.1f}" y="{ry1 + 16}" text-anchor="middle" class="tick">{xv}s</text>'
        )

    lines += [
        f'  <line x1="{rx0}" y1="{ry0}" x2="{rx0}" y2="{ry1}" stroke="#8c959f" stroke-width="1.2"/>',
        f'  <line x1="{rx0}" y1="{ry1}" x2="{rx1}" y2="{ry1}" stroke="#8c959f" stroke-width="1.2"/>',
        f'  <text x="{(rx0 + rx1) / 2:.1f}" y="380" text-anchor="middle" class="axis">16K-token TTFT (seconds, ← faster first token)</text>',
        f'  <text x="458" y="{(ry0 + ry1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 458 {(ry0 + ry1) / 2:.1f})" class="axis">LongBench F1 (%)</text>',
    ]

    poly = " ".join(
        f"{rx(loops[c]['ttft_s']):.1f},{ry(loops[c]['f1']):.1f}"
        for c in ["11", "22", "33", "44"]
    )
    lines.append(
        f'  <polyline points="{poly}" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="4 3"/>'
    )

    p44 = loops["44"]
    p24 = loops["24"]
    p14 = loops["14"]
    x44, y44 = rx(p44["ttft_s"]), ry(p44["f1"])
    x24, y24 = rx(p24["ttft_s"]), ry(p24["f1"])
    x14, y14 = rx(p14["ttft_s"]), ry(p14["f1"])

    arch_ctrl_x = rx(8.45)
    arch_ctrl_y = ry(62.2)
    badge_x = rx(8.45)
    badge_y = ry(61.2)
    pct_drop = 100.0 * (1.0 - p24["ttft_s"] / p44["ttft_s"])
    lines += [
        f'  <path d="M {x44 - 3:.1f} {y44 - 8:.1f} Q {arch_ctrl_x:.1f} {arch_ctrl_y:.1f} {x24 + 9:.1f} {y24 - 6:.1f}" fill="none" stroke="{C_D2S}" stroke-width="1.6" marker-end="url(#arrow-green)"/>',
        f'  <rect x="{badge_x - 56:.1f}" y="{badge_y - 12:.1f}" width="112" height="17" rx="4" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1"/>',
        f'  <text x="{badge_x:.1f}" y="{badge_y:.1f}" text-anchor="middle" class="badge">−{pct_drop:.0f}% TTFT vs K=4</text>',
    ]

    for cfg in ["11", "22", "33", "44"]:
        p = loops[cfg]
        lines.append(
            f'  <circle cx="{rx(p["ttft_s"]):.1f}" cy="{ry(p["f1"]):.1f}" r="4.5" fill="#475569" stroke="#ffffff" stroke-width="1.2"/>'
        )

    # K=1 label below
    p11 = loops["11"]
    x11, y11 = rx(p11["ttft_s"]), ry(p11["f1"])
    lines += [
        f'  <line x1="{x11:.1f}" y1="{y11 + 6:.1f}" x2="{x11 + 14:.1f}" y2="{y11 + 18:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        f'  <text x="{x11 + 2:.1f}" y="{y11 + 30:.1f}" class="lbl" style="fill:#475569">K=1</text>',
        f'  <text x="{x11 + 2:.1f}" y="{y11 + 41:.1f}" class="lbl-sub">{p11["ttft_s"]:.2f}s · {p11["f1"]:.1f}%</text>',
    ]

    # K=2 label below
    p22 = loops["22"]
    x22, y22 = rx(p22["ttft_s"]), ry(p22["f1"])
    lines += [
        f'  <line x1="{x22:.1f}" y1="{y22 + 6:.1f}" x2="{x22:.1f}" y2="{y22 + 22:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        f'  <text x="{x22:.1f}" y="{y22 + 34:.1f}" text-anchor="middle" class="lbl" style="fill:#475569">K=2 (default)</text>',
        f'  <text x="{x22:.1f}" y="{y22 + 45:.1f}" text-anchor="middle" class="lbl-sub">{p22["ttft_s"]:.2f}s · {p22["f1"]:.1f}%</text>',
    ]

    # K=3 label below
    p33 = loops["33"]
    x33, y33 = rx(p33["ttft_s"]), ry(p33["f1"])
    lines += [
        f'  <line x1="{x33:.1f}" y1="{y33 + 6:.1f}" x2="{x33:.1f}" y2="{y33 + 18:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        f'  <text x="{x33:.1f}" y="{y33 + 30:.1f}" text-anchor="middle" class="lbl" style="fill:#475569">K=3</text>',
        f'  <text x="{x33:.1f}" y="{y33 + 41:.1f}" text-anchor="middle" class="lbl-sub">{p33["ttft_s"]:.2f}s · {p33["f1"]:.1f}%</text>',
    ]

    # K=4 label below-right
    lines += [
        f'  <line x1="{x44:.1f}" y1="{y44 + 6:.1f}" x2="{x44 + 4:.1f}" y2="{y44 + 18:.1f}" stroke="#94a3b8" stroke-width="1"/>',
        f'  <text x="{rx1 - 4:.1f}" y="{y44 + 30:.1f}" text-anchor="end" class="lbl" style="fill:#475569">K=4</text>',
        f'  <text x="{rx1 - 4:.1f}" y="{y44 + 41:.1f}" text-anchor="end" class="lbl-sub">{p44["ttft_s"]:.2f}s · {p44["f1"]:.1f}%</text>',
    ]

    # Split-K 1->4 label above-left, clear of the K=2 dot
    lines += [
        f'  <circle cx="{x14:.1f}" cy="{y14:.1f}" r="4.8" fill="{C_D2S}" stroke="#ffffff" stroke-width="1.2"/>',
        f'  <line x1="{x14:.1f}" y1="{y14 - 6:.1f}" x2="{x14 + 4:.1f}" y2="{y14 - 30:.1f}" stroke="{C_D2S}" stroke-width="1"/>',
        f'  <text x="{rx0 + 6:.1f}" y="{y14 - 44:.1f}" class="lbl" style="fill:#047857">K=1→4 (−57% TTFT)</text>',
        f'  <text x="{rx0 + 6:.1f}" y="{y14 - 33:.1f}" class="lbl-sub">{p14["ttft_s"]:.2f}s · {p14["f1"]:.1f}% F1</text>',
    ]

    # Split-K 2->4 highlighted above-left with neutral trade-off label
    lbl24_y = ry(61.4)
    lines += [
        f'  <circle cx="{x24:.1f}" cy="{y24:.1f}" r="10.5" fill="{C_D2S}" opacity="0.16"/>',
        f'  <circle cx="{x24:.1f}" cy="{y24:.1f}" r="5.6" fill="{C_D2S}" stroke="#ffffff" stroke-width="1.5"/>',
        f'  <line x1="{x24 - 2:.1f}" y1="{y24 - 8:.1f}" x2="{rx0 + 96:.1f}" y2="{lbl24_y + 16:.1f}" stroke="{C_D2S}" stroke-width="1.1"/>',
        f'  <text x="{rx0 + 10:.1f}" y="{lbl24_y:.1f}" class="lbl" style="fill:#047857">K=2→4 (−38% TTFT)</text>',
        f'  <text x="{rx0 + 10:.1f}" y="{lbl24_y + 12:.1f}" class="lbl-sub">{p24["ttft_s"]:.2f}s · {p24["f1"]:.1f}% F1 · {p24["em"]:.0f}% EM</text>',
    ]

    lines.append("</svg>\n")
    (HERE / "overview.svg").write_text("\n".join(lines))


if __name__ == "__main__":
    render_svg()
