"""Pure-SVG templates for the Caught-Oblivious v1.1.0 README (hero, architecture, terminal).

Every text run is measured with matplotlib's DejaVu font metrics (a deliberately
wide fallback font) and the build fails if any string overflows its container.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from xml.sax.saxutils import escape

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, 'DejaVu Sans', sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'DejaVu Sans Mono', monospace"

BG0, BG1, PANEL = "#0D1117", "#161B22", "#1C2128"
BORDER, GRID = "#30363D", "#21262D"
TEXT, MUTED, DIM = "#E6EDF3", "#8B949E", "#6E7681"
CYAN, GREEN, AMBER, RED, PURPLE = "#58A6FF", "#3FB950", "#D29922", "#F85149", "#BC8CFF"


class SvgOverflowError(ValueError):
    """Raised when a text run would overflow its declared container width."""


@lru_cache(maxsize=4096)
def text_width(s: str, size: float, bold: bool = False, mono: bool = False) -> float:
    family = "DejaVu Sans Mono" if mono else "DejaVu Sans"
    prop = FontProperties(family=family, weight="bold" if bold else "normal")
    if not s.strip():
        return 0.0
    return float(TextPath((0, 0), s, size=size, prop=prop).get_extents().width)


@dataclass(frozen=True)
class Txt:
    x: float
    y: float
    s: str
    size: float
    fill: str = TEXT
    bold: bool = False
    mono: bool = False
    anchor: str = "start"
    max_w: float | None = None
    opacity: float = 1.0
    spacing: float = 0.0


class Svg:
    def __init__(self, width: int, height: int, title: str) -> None:
        self.w, self.h = width, height
        self.title = title
        self.defs: list[str] = []
        self.body: list[str] = []

    def add(self, raw: str) -> None:
        self.body.append(raw)

    def text(self, t: Txt) -> None:
        width = text_width(t.s, t.size, t.bold, t.mono) + t.spacing * max(0, len(t.s) - 1)
        if t.max_w is not None and width > t.max_w:
            raise SvgOverflowError(f"{self.title}: '{t.s}' is {width:.0f}px > max {t.max_w:.0f}px")
        left = t.x - (width if t.anchor == "end" else width / 2 if t.anchor == "middle" else 0)
        if left < 0 or left + width > self.w:
            raise SvgOverflowError(f"{self.title}: '{t.s}' spans {left:.0f}..{left + width:.0f} outside 0..{self.w}")
        fam = MONO if t.mono else SANS
        attrs = [
            f'x="{t.x:.1f}"', f'y="{t.y:.1f}"', f'font-family="{fam}"', f'font-size="{t.size}"',
            f'fill="{t.fill}"', f'text-anchor="{t.anchor}"',
        ]
        if t.bold:
            attrs.append('font-weight="700"')
        if t.opacity < 1.0:
            attrs.append(f'opacity="{t.opacity}"')
        if t.spacing:
            attrs.append(f'letter-spacing="{t.spacing}"')
        if t.mono:
            attrs.append('xml:space="preserve"')
        self.body.append(f"<text {' '.join(attrs)}>{escape(t.s)}</text>")

    def rich_line(self, x: float, y: float, runs: list[tuple[str, str, bool]], size: float, max_w: float) -> None:
        full = "".join(r[0] for r in runs)
        width = text_width(full, size, False, True)
        if width > max_w:
            raise SvgOverflowError(f"{self.title}: line '{full}' is {width:.0f}px > {max_w:.0f}px")
        bold_attr = ' font-weight="700"'
        spans = "".join(
            f'<tspan fill="{c}"{bold_attr if b else ""}>{escape(s)}</tspan>' for s, c, b in runs
        )
        self.body.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{MONO}" font-size="{size}" xml:space="preserve">{spans}</text>'
        )

    def render(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{escape(self.title)}">\n'
            f"<title>{escape(self.title)}</title>\n<defs>{''.join(self.defs)}</defs>\n"
            + "\n".join(self.body)
            + "\n</svg>\n"
        )


def _grid_defs(svg: Svg, pid: str, step: int, color: str) -> None:
    svg.defs.append(
        f'<pattern id="{pid}" width="{step}" height="{step}" patternUnits="userSpaceOnUse">'
        f'<path d="M {step} 0 L 0 0 0 {step}" fill="none" stroke="{color}" stroke-width="1"/></pattern>'
    )


def hero_banner(m: dict[str, Any]) -> str:
    l4 = m["l4"]
    l4_s, l4_c = l4["test4b"]["stock"], l4["test4b"]["caught"]
    l4_a = l4["test4a"]
    svg = Svg(1200, 300, "Caught-Oblivious v1.1.0: Zero-Fork Differentially Private KV-Cache Isolation for Multi-Tenant vLLM")
    svg.defs.append(
        f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{BG0}"/>'
        f'<stop offset="1" stop-color="{BG1}"/></linearGradient>'
        f'<radialGradient id="glow" cx="0.82" cy="0.48" r="0.44"><stop offset="0" stop-color="{GREEN}" stop-opacity="0.14"/>'
        f'<stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></radialGradient>'
    )
    _grid_defs(svg, "grid", 30, GRID)
    svg.add('<rect width="1200" height="300" rx="14" fill="url(#bg)"/>')
    svg.add('<rect width="1200" height="300" rx="14" fill="url(#grid)" opacity="0.55"/>')
    svg.add('<rect width="1200" height="300" rx="14" fill="url(#glow)"/>')
    svg.add(f'<rect x="0.5" y="0.5" width="1199" height="299" rx="14" fill="none" stroke="{BORDER}"/>')

    # Left headline + v1.1.0 pill
    svg.text(Txt(56, 62, "OPEN-SOURCE  ·  APACHE-2.0  ·  RUST + PYTHON", 11.5, CYAN, bold=True, spacing=1.3, max_w=540))
    svg.text(Txt(54, 128, "Caught-Oblivious", 54, TEXT, bold=True, max_w=560))
    # v1.1.0 pill
    px, py, pw, ph = 590, 96, 86, 30
    svg.add(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="15" fill="{GREEN}" fill-opacity="0.16" stroke="{GREEN}"/>')
    svg.text(Txt(px + pw / 2, py + 20, "v1.1.0", 13.5, GREEN, bold=True, mono=True, anchor="middle", max_w=pw - 8))

    svg.text(Txt(56, 174, "Zero-Fork Differentially Private KV-Cache Isolation", 20, "#C9D1D9", max_w=640))
    svg.text(Txt(56, 202, "for Multi-Tenant vLLM (0.19 – 0.35+)", 20, "#C9D1D9", max_w=640))

    # Subtle bottom-left status strip
    svg.add(f'<circle cx="62" cy="248" r="5" fill="{GREEN}"/>')
    svg.text(Txt(76, 252, "CI Green · 8/8 Rust + 25/25 Python · Live 4 GB & 24 GB CUDA Verified", 12.5, MUTED, max_w=620))

    # Right 3 stacked high-contrast metric cards
    cards = [
        ("24 GB L4 7B VERIFIED", f"GT R²: {l4_s['gt_r2_post']:.3f} → {l4_c['gt_r2_post']:.3f}", GREEN),
        (f"{l4_a['delta_sync_4a']} / {l4_a['delta_emerg_4a']} EMERGENCY BORROWS", f"{l4['num_blocks']:,}-Block Pool · 0 Crashes", CYAN),
        ("PREBUILT cp310-abi3 WHEEL", "No Rust Compiler Needed · Py 3.10–3.14", PURPLE),
    ]
    cx, cy, cw, ch, gap = 758, 42, 388, 66, 11
    for i, (top_lbl, sub_lbl, col) in enumerate(cards):
        y = cy + i * (ch + gap)
        svg.add(f'<rect x="{cx}" y="{y}" width="{cw}" height="{ch}" rx="12" fill="{PANEL}" stroke="{col}" stroke-opacity="0.72" stroke-width="1.3"/>')
        svg.add(f'<rect x="{cx}" y="{y + 12}" width="3.5" height="{ch - 24}" rx="1.75" fill="{col}"/>')
        svg.text(Txt(cx + 20, y + 28, top_lbl, 11.5, col, bold=True, spacing=0.9, max_w=cw - 34))
        svg.text(Txt(cx + 20, y + 51, sub_lbl, 15.5, TEXT, bold=True, mono=True, max_w=cw - 34))
    return svg.render()


def _card(svg: Svg, x: float, y: float, w: float, h: float, color: str, title: str, lines: list[str],
          tag: str | None = None, title_size: float = 14) -> None:
    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" fill="{PANEL}" stroke="{color}" stroke-opacity="0.82" stroke-width="1.3"/>')
    svg.add(f'<rect x="{x}" y="{y + 11}" width="3" height="{h - 22}" rx="1.5" fill="{color}"/>')
    inner = w - 30
    ty = y + 27
    if tag:
        svg.text(Txt(x + 15, ty - 4, tag, 9.8, color, bold=True, spacing=0.9, max_w=inner))
        ty += 17
    svg.text(Txt(x + 15, ty, title, title_size, TEXT, bold=True, mono=title.endswith(".rs"), max_w=inner))
    for i, ln in enumerate(lines):
        svg.text(Txt(x + 15, ty + 19 + i * 16.5, ln, 11.5, MUTED, max_w=inner))


def _arrow(svg: Svg, x1: float, y1: float, x2: float, y2: float, color: str, dashed: bool = False) -> None:
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    mid = "arrowA" if color == AMBER else "arrowC"
    svg.add(f'<path d="M {x1} {y1} L {x2} {y2}" stroke="{color}" stroke-width="1.8" fill="none"{dash} marker-end="url(#{mid})"/>')


def architecture(m: dict[str, Any]) -> str:
    l4 = m["l4"]
    elastic = l4["elastic_cap"]
    scratch = l4["scratch_reserve"]
    svg = Svg(1150, 420, "Caught-Oblivious v1.1.0 end-to-end architecture")
    _grid_defs(svg, "g2", 28, GRID)
    for mid, col in (("arrowC", CYAN), ("arrowA", AMBER)):
        svg.defs.append(
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{col}"/></marker>'
        )
    svg.add(f'<rect width="1150" height="420" rx="14" fill="{BG0}"/>')
    svg.add('<rect width="1150" height="420" rx="14" fill="url(#g2)" opacity="0.55"/>')
    svg.add(f'<rect x="0.5" y="0.5" width="1149" height="419" rx="14" fill="none" stroke="{BORDER}"/>')

    # Column 1: Tenant Request -> HMAC Gateway -> vLLM V1
    _card(svg, 22, 54, 174, 102, CYAN, "Tenant Request", ["Prompts + auth", "Untrusted salt"], tag="CLIENT")
    _card(svg, 22, 186, 174, 128, GREEN, "HMAC Proxy", ["Overwrites cache_salt", "Strips control fields", "Blocks /metrics, /load"], tag="docs/gateway/")
    _arrow(svg, 109, 156, 109, 184, CYAN)

    # Column 2: vLLM V1 Adapter + Fail-Closed escape
    _card(svg, 224, 126, 200, 144, CYAN, "vLLM V1 BlockPool", ["0.19 – 0.35 Adapter", "adapters.py probes", "vllm.general_plugins", "(zero fork)"], tag="UPSTREAM + BOUNDARY")
    _arrow(svg, 196, 240, 222, 224, CYAN)

    svg.add(f'<rect x="224" y="324" width="200" height="62" rx="10" fill="{BG1}" stroke="{AMBER}" stroke-dasharray="5 4"/>')
    svg.text(Txt(324, 349, "Stock vLLM LRU", 13, AMBER, bold=True, anchor="middle", max_w=182))
    svg.text(Txt(324, 369, "Fail-closed · 0 dropped reqs", 11, MUTED, anchor="middle", max_w=186))
    _arrow(svg, 324, 270, 324, 320, AMBER, dashed=True)
    svg.text(Txt(334, 300, "on error / drift", 10.5, AMBER, mono=True, max_w=120))

    # Column 3: Rust cp310-abi3 core
    rx, ry, rw, rh = 456, 28, 412, 364
    svg.add(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="14" fill="{BG1}" stroke="{PURPLE}" stroke-opacity="0.72"/>')
    svg.text(Txt(rx + 20, ry + 28, "RUST cp310-abi3 CORE", 11, PURPLE, bold=True, spacing=1.1, max_w=220))
    svg.text(Txt(rx + rw - 20, ry + 28, "caught_kv_pyo3", 11.5, MUTED, mono=True, anchor="end", max_w=180))
    cards = [
        ("lease.rs", CYAN, ["KV-Cgroups Lease Plane", f"L4 profile: {elastic:,} elastic + {scratch:,} scratch"]),
        ("dp_epoch.rs", GREEN, ["Exogenous-Clock DP Rebalancer", "Laplace demand · ε budget freeze"]),
        ("sentinel.rs", AMBER, ["Zero-PII 2-Track Probe Detector", "Mirror-sweep + eviction churn locks"]),
    ]
    for i, (title, col, lines) in enumerate(cards):
        _card(svg, rx + 18, ry + 48 + i * 102, rw - 36, 90, col, title, lines)
    _arrow(svg, 424, 198, 454, 198, CYAN)

    # Column 4: Zero-PII Telemetry & Surface Audit
    _card(svg, 900, 96, 224, 114, PURPLE, "Zero-PII Telemetry", ["caught_oblivious_* Prom", "caught-top live viewer", "No prompts or tenant text"], tag="OBSERVABILITY")
    _card(svg, 900, 238, 224, 114, GREEN, "--audit-surface", ["Checks /metrics, /load,", "cache_salt passthrough,", "kv_transfer_params & TLS"], tag="CI GATE")
    _arrow(svg, 868, 176, 898, 152, CYAN)
    _arrow(svg, 868, 240, 898, 286, CYAN)
    return svg.render()


def terminal_demo(m: dict[str, Any]) -> str:
    l4_sn = m["l4_snapshot"]
    w, h, size, lh = 980, 400, 12.2, 16.0
    svg = Svg(w, h, "caught-check --audit-surface and caught-top --once terminal showcase")
    svg.add(f'<rect width="{w}" height="{h}" rx="12" fill="{BG0}"/>')
    svg.add(f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="none" stroke="{BORDER}"/>')
    svg.add(f'<path d="M 0.5 12.5 A 12 12 0 0 1 12.5 0.5 L {w - 12.5} 0.5 A 12 12 0 0 1 {w - 0.5} 12.5 L {w - 0.5} 34 L 0.5 34 Z" fill="{BG1}"/>')
    svg.add(f'<line x1="0" y1="34" x2="{w}" y2="34" stroke="{BORDER}"/>')
    for i, col in enumerate(("#FF5F57", "#FEBC2E", "#28C840")):
        svg.add(f'<circle cx="{20 + i * 20}" cy="17" r="6" fill="{col}"/>')
    svg.text(Txt(w / 2, 22, "caught-check --audit-surface  &&  caught-top --once", 12.5, MUTED, mono=True, anchor="middle", max_w=640))

    x, y, max_w = 22.0, 56.0, w - 44.0
    prompt = ("$ ", GREEN, True)
    lines: list[list[tuple[str, str, bool]]] = [
        [prompt, ("caught-check --audit-surface https://staging.example.com", TEXT, True)],
        [("{", MUTED, False)],
        [('  "ok": ', CYAN, False), ("true", GREEN, True), (', "abi3_wheel": ', CYAN, False), ("true", GREEN, True),
         (', "caught_kv_pyo3_version": ', CYAN, False), ('"1.1.0"', AMBER, False), (",", MUTED, False)],
        [('  "detected_vllm_adapter": ', CYAN, False), ('"v1_blockpool_legacy"', PURPLE, False),
         (', "shadowing_sos": ', CYAN, False), ("[]", GREEN, True), (",", MUTED, False)],
        [('  "surface_ok": ', CYAN, False), ("true", GREEN, True), ("   # /metrics, /load, cache_salt, kv_transfer_params, TLS", DIM, False)],
        [("}", MUTED, False)],
        [("", MUTED, False)],
        [prompt, ("caught-top --source docs/benchmarks/repro_l4_7b/telemetry_snapshot.json --once", TEXT, True)],
    ]
    reasons = l4_sn.get("lock_reasons") or {}
    cap_str = f"{l4_sn['sum_leases_blocks']} / {l4_sn['total_blocks']}"
    fb_str = f"{l4_sn['fail_closed_fallbacks']} / {l4_sn['sync_fallbacks']} / {l4_sn['emergency_fallbacks']}"
    top_lines = [
        "+----------------------------------+----------------------+",
        "| Caught-Oblivious Live Audit      | Value                |",
        "+----------------------------------+----------------------+",
        f"| Mode                             | {l4_sn['mode']:<20} |",
        f"| DP Epochs                        | {int(l4_sn['dp_epochs_total']):<20} |",
        f"| Active / Locked Tenants          | {int(l4_sn['active_tenants'])} / {int(l4_sn['locked_tenants']):<16} |",
        f"| Lease Blocks (sum / total)       | {cap_str:<20} |",
        f"| Fallbacks (fail_closed/sync/emg) | {fb_str:<20} |",
        "+----------------------------------+----------------------+",
        "Sentinel Locks (zero-PII hash -> reason):",
    ] + [f"  - {k}: {v}" for k, v in sorted(reasons.items())]

    for ln in top_lines:
        if ln.startswith("+"):
            lines.append([(ln, BORDER, False)])
        elif ln.startswith("|"):
            cells = ln.split("|")
            runs: list[tuple[str, str, bool]] = [("|", BORDER, False)]
            for j, c in enumerate(cells[1:-1]):
                hdr = "Live Audit" in ln or c.strip() == "Value"
                col = TEXT if hdr else (CYAN if j == 0 else GREEN)
                runs += [(c, col, hdr), ("|", BORDER, False)]
            lines.append(runs)
        elif ln.startswith("  - "):
            k, _, v = ln[4:].partition(": ")
            lines.append([("  - ", DIM, False), (k, PURPLE, False), (": ", DIM, False), (v, AMBER, True)])
        else:
            lines.append([(ln, MUTED, False)])

    if y + (len(lines) - 1) * lh > h - 10:
        raise SvgOverflowError(f"terminal: {len(lines)} lines overflow {h}px")
    for i, runs in enumerate(lines):
        svg.rich_line(x, y + i * lh, runs, size, max_w)
    return svg.render()
