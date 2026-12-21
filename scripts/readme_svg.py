"""Studio-grade pure-SVG templates for Caught-Oblivious v1.1.0.

Unified dark-slate design system (#0D1117 base, #161B22/#1C2128 glass panels,
3px #58A6FF -> #3FB950 -> #BC8CFF top accent, Bezier connectors, vector table).
Every text run is overflow-checked against wide DejaVu font metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from xml.sax.saxutils import escape

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, 'DejaVu Sans', sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'DejaVu Sans Mono', monospace"

BG0, BG1, PANEL = "#0D1117", "#141921", "#1A2029"
BORDER, GRID = "#2B333E", "#1F2630"
TEXT, MUTED, DIM = "#F0F6FC", "#8B949E", "#6E7681"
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


def _brand_defs(svg: Svg, grid_step: int = 32) -> None:
    svg.defs.append(
        f'<pattern id="grid" width="{grid_step}" height="{grid_step}" patternUnits="userSpaceOnUse">'
        f'<path d="M {grid_step} 0 L 0 0 0 {grid_step}" fill="none" stroke="{GRID}" stroke-width="0.9"/></pattern>'
        f'<linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0" stop-color="{CYAN}"/>'
        f'<stop offset="0.5" stop-color="{GREEN}"/>'
        f'<stop offset="1" stop-color="{PURPLE}"/></linearGradient>'
        f'<linearGradient id="cardGrad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="#202733" stop-opacity="0.92"/>'
        f'<stop offset="1" stop-color="#141922" stop-opacity="0.96"/></linearGradient>'
        f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="#0B0F15"/><stop offset="1" stop-color="#131922"/></linearGradient>'
        f'<clipPath id="frame"><rect width="{svg.w}" height="{svg.h}" rx="16"/></clipPath>'
    )


def _brand_frame(svg: Svg) -> None:
    svg.add(f'<g clip-path="url(#frame)">')
    svg.add(f'<rect width="{svg.w}" height="{svg.h}" fill="url(#bg)"/>')
    svg.add(f'<rect width="{svg.w}" height="{svg.h}" fill="url(#grid)" opacity="0.58"/>')
    if "glowL" in "".join(svg.defs):
        svg.add(f'<rect width="{svg.w}" height="{svg.h}" fill="url(#glowL)"/>')
    if "glowR" in "".join(svg.defs):
        svg.add(f'<rect width="{svg.w}" height="{svg.h}" fill="url(#glowR)"/>')
    svg.add(f'<rect x="0" y="0" width="{svg.w}" height="4" fill="url(#accent)"/>')
    svg.add("</g>")
    svg.add(f'<rect x="0.75" y="0.75" width="{svg.w - 1.5}" height="{svg.h - 1.5}" rx="15.5" fill="none" stroke="{BORDER}" stroke-width="1.2"/>')


def hero_banner(m: dict[str, Any]) -> str:
    l4 = m["l4"]
    l4_s, l4_c = l4["test4b"]["stock"], l4["test4b"]["caught"]
    l4_a = l4["test4a"]
    svg = Svg(1200, 300, "Caught-Oblivious v1.1.0: Zero-Fork Differentially Private KV-Cache Isolation for Multi-Tenant vLLM")
    _brand_defs(svg, 30)
    svg.defs.append(
        f'<radialGradient id="glowL" cx="0.14" cy="0.18" r="0.48">'
        f'<stop offset="0" stop-color="{CYAN}" stop-opacity="0.16"/><stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></radialGradient>'
        f'<radialGradient id="glowR" cx="0.86" cy="0.72" r="0.46">'
        f'<stop offset="0" stop-color="{GREEN}" stop-opacity="0.16"/><stop offset="1" stop-color="{GREEN}" stop-opacity="0"/></radialGradient>'
    )
    _brand_frame(svg)

    # Top eyebrow pill
    svg.text(Txt(56, 62, "OPEN-SOURCE  ·  APACHE-2.0  ·  RUST + PYTHON", 11.2, CYAN, bold=True, spacing=1.5, max_w=540))

    # Main wordmark + tight v1.1.0 pill
    title = "Caught-Oblivious"
    tw = text_width(title, 54, bold=True)
    svg.text(Txt(54, 128, title, 54, TEXT, bold=True, max_w=560))
    px, py, pw, ph = 54 + tw + 18, 95, 84, 30
    svg.add(f'<rect x="{px:.1f}" y="{py}" width="{pw}" height="{ph}" rx="15" fill="{GREEN}" fill-opacity="0.16" stroke="{GREEN}" stroke-opacity="0.9"/>')
    svg.add(f'<circle cx="{px + 15:.1f}" cy="{py + 15}" r="3.2" fill="{GREEN}"/>')
    svg.text(Txt(px + 25, py + 20, "v1.1.0", 13, GREEN, bold=True, mono=True, max_w=56))

    svg.text(Txt(56, 174, "Zero-Fork Differentially Private KV-Cache Isolation", 20.5, "#D0D7DE", max_w=640))
    svg.text(Txt(56, 203, "for Multi-Tenant vLLM (0.19 – 0.35+)", 20.5, "#8B949E", max_w=640))

    # Bottom status pill
    svg.add(f'<rect x="56" y="232" width="494" height="30" rx="15" fill="{PANEL}" stroke="{BORDER}"/>')
    svg.add(f'<circle cx="72" cy="247" r="4.5" fill="{GREEN}"/>')
    svg.text(Txt(84, 251.5, "CI Green  ·  8/8 Rust + 25/25 Python  ·  4 GB & 24 GB Verified", 12, "#C9D1D9", max_w=456))

    # Right 3 stacked glassmorphic metric cards
    cards = [
        ("24 GB L4 7B VERIFIED", f"GT R²: {l4_s['gt_r2_post']:.3f} → {l4_c['gt_r2_post']:.3f}", GREEN),
        (f"{l4_a['delta_sync_4a']} / {l4_a['delta_emerg_4a']} EMERGENCY BORROWS", f"{l4['num_blocks']:,}-Block Pool · 0 Crashes", CYAN),
        ("PREBUILT cp310-abi3 WHEEL", "No Rust Compiler · Py 3.10–3.14", PURPLE),
    ]
    cx, cy, cw, ch, gap = 748, 42, 398, 66, 11
    for i, (top_lbl, sub_lbl, col) in enumerate(cards):
        y = cy + i * (ch + gap)
        svg.add(f'<rect x="{cx}" y="{y}" width="{cw}" height="{ch}" rx="12" fill="url(#cardGrad)" stroke="{col}" stroke-opacity="0.62" stroke-width="1.2"/>')
        svg.add(f'<line x1="{cx + 16}" y1="{y + 0.8}" x2="{cx + cw - 16}" y2="{y + 0.8}" stroke="{col}" stroke-opacity="0.35" stroke-width="1"/>')
        svg.add(f'<rect x="{cx + 12}" y="{y + 15}" width="3.5" height="{ch - 30}" rx="1.75" fill="{col}"/>')
        svg.text(Txt(cx + 28, y + 28, top_lbl, 11, col, bold=True, spacing=1.0, max_w=cw - 44))
        svg.text(Txt(cx + 28, y + 51, sub_lbl, 15.5, TEXT, bold=True, mono=True, max_w=cw - 44))
    return svg.render()


def _card(svg: Svg, x: float, y: float, w: float, h: float, color: str, title: str, lines: list[str],
          tag: str | None = None, title_size: float = 14) -> None:
    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="url(#cardGrad)" stroke="{color}" stroke-opacity="0.68" stroke-width="1.2"/>')
    svg.add(f'<line x1="{x + 14}" y1="{y + 0.8}" x2="{x + w - 14}" y2="{y + 0.8}" stroke="{color}" stroke-opacity="0.35" stroke-width="1"/>')
    svg.add(f'<rect x="{x + 10}" y="{y + 14}" width="3" height="{h - 28}" rx="1.5" fill="{color}"/>')
    inner = w - 34
    ty = y + 27
    if tag:
        svg.text(Txt(x + 22, ty - 4, tag, 9.6, color, bold=True, spacing=1.0, max_w=inner))
        ty += 17
    svg.text(Txt(x + 22, ty, title, title_size, TEXT, bold=True, mono=title.endswith(".rs"), max_w=inner))
    for i, ln in enumerate(lines):
        svg.text(Txt(x + 22, ty + 19 + i * 16.5, ln, 11.4, MUTED, max_w=inner))


def _bezier_arrow(svg: Svg, d: str, color: str, dashed: bool = False) -> None:
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    mid = "arrowA" if color == AMBER else ("arrowP" if color == PURPLE else "arrowC")
    svg.add(f'<path d="{d}" stroke="{color}" stroke-width="1.8" fill="none"{dash} marker-end="url(#{mid})"/>')


def architecture(m: dict[str, Any]) -> str:
    l4 = m["l4"]
    elastic = l4["elastic_cap"]
    scratch = l4["scratch_reserve"]
    svg = Svg(1150, 424, "Caught-Oblivious v1.1.0 end-to-end architecture")
    _brand_defs(svg, 28)
    svg.defs.append(
        f'<radialGradient id="glowL" cx="0.62" cy="0.5" r="0.45">'
        f'<stop offset="0" stop-color="{PURPLE}" stop-opacity="0.11"/><stop offset="1" stop-color="{PURPLE}" stop-opacity="0"/></radialGradient>'
        f'<radialGradient id="glowR" cx="0.90" cy="0.25" r="0.35">'
        f'<stop offset="0" stop-color="{CYAN}" stop-opacity="0.09"/><stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></radialGradient>'
    )
    for mid, col in (("arrowC", CYAN), ("arrowA", AMBER), ("arrowP", PURPLE)):
        svg.defs.append(
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{col}"/></marker>'
        )
    _brand_frame(svg)

    # Column 1: Tenant Request -> HMAC Proxy
    _card(svg, 24, 52, 178, 102, CYAN, "Tenant Request", ["Prompts + auth", "Untrusted salt"], tag="CLIENT")
    _card(svg, 24, 186, 178, 128, GREEN, "HMAC Proxy", ["Overwrites cache_salt", "Strips control fields", "Blocks /metrics, /load"], tag="docs/gateway/")
    _bezier_arrow(svg, "M 113 154 L 113 184", CYAN)

    # Column 2: vLLM V1 Adapter + Fail-Closed escape
    _card(svg, 232, 124, 198, 146, CYAN, "vLLM V1 BlockPool", ["0.19 – 0.35 Adapter", "adapters.py probes", "vllm.general_plugins", "(zero fork)"], tag="UPSTREAM + BOUNDARY")
    _bezier_arrow(svg, "M 202 250 C 218 250, 214 197, 230 197", CYAN)

    svg.add(f'<rect x="232" y="328" width="198" height="62" rx="11" fill="#1A1710" stroke="{AMBER}" stroke-opacity="0.85" stroke-dasharray="5 4"/>')
    svg.text(Txt(331, 353, "Stock vLLM LRU", 13, AMBER, bold=True, anchor="middle", max_w=180))
    svg.text(Txt(331, 373, "Fail-closed · 0 dropped reqs", 11, MUTED, anchor="middle", max_w=184))
    _bezier_arrow(svg, "M 331 270 L 331 325", AMBER, dashed=True)
    # Pill behind arrow label
    svg.add(f'<rect x="273" y="287" width="116" height="20" rx="10" fill="{BG0}" stroke="{AMBER}" stroke-opacity="0.5"/>')
    svg.text(Txt(331, 300.5, "on error / drift", 9.8, AMBER, mono=True, anchor="middle", max_w=108))

    # Column 3: Rust cp310-abi3 core
    rx, ry, rw, rh = 464, 30, 404, 366
    svg.add(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="15" fill="#121620" fill-opacity="0.92" stroke="{PURPLE}" stroke-opacity="0.65" stroke-width="1.3"/>')
    svg.text(Txt(rx + 20, ry + 27, "RUST cp310-abi3 CORE", 10.8, PURPLE, bold=True, spacing=1.1, max_w=210))
    svg.text(Txt(rx + rw - 20, ry + 27, "caught_kv_pyo3", 11.2, MUTED, mono=True, anchor="end", max_w=170))
    cards = [
        ("lease.rs", CYAN, ["KV-Cgroups Lease Plane", f"L4 profile: {elastic:,} elastic + {scratch:,} scratch"]),
        ("dp_epoch.rs", GREEN, ["Exogenous-Clock DP Rebalancer", "Laplace demand · ε budget freeze"]),
        ("sentinel.rs", AMBER, ["Zero-PII 2-Track Probe Detector", "Mirror-sweep + eviction churn locks"]),
    ]
    for i, (title, col, lines) in enumerate(cards):
        cy = ry + 44 + i * 105
        _card(svg, rx + 18, cy, rw - 36, 86, col, title, lines)
        if i < 2:
            _bezier_arrow(svg, f"M {rx + rw / 2:.0f} {cy + 86} L {rx + rw / 2:.0f} {cy + 103}", PURPLE)
    _bezier_arrow(svg, "M 430 197 L 462 197", CYAN)

    # Column 4: Zero-PII Telemetry & Surface Audit
    _card(svg, 902, 88, 224, 114, PURPLE, "Zero-PII Telemetry", ["caught_oblivious_* Prom", "caught-top live viewer", "No prompts or tenant text"], tag="OBSERVABILITY")
    _card(svg, 902, 232, 224, 114, GREEN, "--audit-surface", ["Checks /metrics, /load,", "cache_salt passthrough,", "kv_transfer_params & TLS"], tag="CI GATE")
    _bezier_arrow(svg, "M 868 182 C 885 182, 882 145, 900 145", CYAN)
    _bezier_arrow(svg, "M 868 238 C 885 238, 882 289, 900 289", CYAN)
    return svg.render()


def terminal_demo(m: dict[str, Any]) -> str:
    """Crisp macOS-style terminal with a true vector table (zero ASCII misalignment)."""
    l4_sn = m["l4_snapshot"]
    w, h = 980, 412
    svg = Svg(w, h, "caught-check --audit-surface and caught-top --once terminal showcase")
    _brand_defs(svg, 36)
    svg.defs.append(
        f'<radialGradient id="glowL" cx="0.1" cy="0.1" r="0.35">'
        f'<stop offset="0" stop-color="{GREEN}" stop-opacity="0.06"/><stop offset="1" stop-color="{GREEN}" stop-opacity="0"/></radialGradient>'
    )
    _brand_frame(svg)

    # Window titlebar
    svg.add(f'<g clip-path="url(#frame)"><rect x="0" y="4" width="{w}" height="34" fill="#161C24"/></g>')
    svg.add(f'<line x1="0" y1="38" x2="{w}" y2="38" stroke="{BORDER}"/>')
    for i, col in enumerate(("#FF5F57", "#FEBC2E", "#28C840")):
        svg.add(f'<circle cx="{22 + i * 20}" cy="21" r="5.8" fill="{col}"/>')
    svg.text(Txt(w / 2, 25.5, "caught-check --audit-surface  &&  caught-top --once", 12, MUTED, mono=True, anchor="middle", max_w=640))

    # Command 1: caught-check --audit-surface
    x = 28.0
    svg.rich_line(x, 66, [("$ ", GREEN, True), ("caught-check --audit-surface https://staging.example.com", TEXT, True)], 12.6, w - 56)
    svg.add(f'<rect x="{x}" y="78" width="{w - 56}" height="92" rx="10" fill="#11161E" stroke="{BORDER}"/>')
    json_lines = [
        [("{", DIM, False)],
        [('  "ok": ', CYAN, False), ("true", GREEN, True), (',  "abi3_wheel": ', CYAN, False), ("true", GREEN, True),
         (',  "caught_kv_pyo3_version": ', CYAN, False), ('"1.1.0"', AMBER, False), (",", DIM, False)],
        [('  "detected_vllm_adapter": ', CYAN, False), ('"v1_blockpool_legacy"', PURPLE, False),
         (',  "shadowing_sos": ', CYAN, False), ("[]", GREEN, True), (",", DIM, False)],
        [('  "surface_ok": ', CYAN, False), ("true", GREEN, True), ("   # /metrics · /load · cache_salt · kv_transfer_params · TLS", DIM, False)],
        [("}", DIM, False)],
    ]
    for i, runs in enumerate(json_lines):
        svg.rich_line(x + 16, 98 + i * 16.5, runs, 11.8, w - 88)
    # Green PASS badge inside command 1 card
    svg.add(f'<rect x="{w - 148}" y="90" width="104" height="24" rx="12" fill="{GREEN}" fill-opacity="0.15" stroke="{GREEN}" stroke-opacity="0.8"/>')
    svg.text(Txt(w - 96, 106, "PASS · EXIT 0", 10.2, GREEN, bold=True, mono=True, anchor="middle", max_w=96))

    # Command 2: caught-top --once rendered as a true aligned vector table
    svg.rich_line(x, 198, [("$ ", GREEN, True), ("caught-top --source docs/benchmarks/repro_l4_7b/telemetry_snapshot.json --once", TEXT, True)], 12.6, w - 56)

    tx, ty, tw = x, 210, 620
    row_h = 26
    rows = [
        ("Mode", str(l4_sn["mode"]), GREEN),
        ("DP Epochs", str(int(l4_sn["dp_epochs_total"])), CYAN),
        ("Active / Locked Tenants", f"{int(l4_sn['active_tenants'])} / {int(l4_sn['locked_tenants'])}", TEXT),
        ("Lease Blocks  (sum / total)", f"{l4_sn['sum_leases_blocks']} / {l4_sn['total_blocks']}", CYAN),
        ("Fallbacks  (fail_closed / sync / emg)", f"{l4_sn['fail_closed_fallbacks']} / {l4_sn['sync_fallbacks']} / {l4_sn['emergency_fallbacks']}", GREEN),
    ]
    th = 32 + len(rows) * row_h
    svg.add(f'<rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="10" fill="#11161E" stroke="{BORDER}"/>')
    svg.add(f'<rect x="{tx}" y="{ty}" width="{tw}" height="32" rx="10" fill="#19212C"/>')
    svg.add(f'<rect x="{tx}" y="{ty + 20}" width="{tw}" height="12" fill="#19212C"/>')
    svg.add(f'<line x1="{tx}" y1="{ty + 32}" x2="{tx + tw}" y2="{ty + 32}" stroke="{BORDER}"/>')
    svg.text(Txt(tx + 18, ty + 20.5, "Caught-Oblivious Live Audit  (L4 7B Snapshot)", 11.5, TEXT, bold=True, max_w=380))
    svg.text(Txt(tx + tw - 18, ty + 20.5, "VALUE", 10.2, MUTED, bold=True, mono=True, anchor="end", spacing=1.0, max_w=120))
    for i, (label, val, col) in enumerate(rows):
        ry = ty + 32 + i * row_h
        if i > 0:
            svg.add(f'<line x1="{tx + 12}" y1="{ry}" x2="{tx + tw - 12}" y2="{ry}" stroke="{GRID}"/>')
        svg.text(Txt(tx + 18, ry + 17.5, label, 11.8, MUTED, max_w=380))
        svg.text(Txt(tx + tw - 18, ry + 17.5, val, 12.2, col, bold=True, mono=True, anchor="end", max_w=200))

    # Right side Sentinel lock panel
    sx, sy, sw, sh = tx + tw + 18, ty, w - 28 - (tx + tw + 18), th
    svg.add(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="10" fill="#11161E" stroke="{AMBER}" stroke-opacity="0.55"/>')
    svg.add(f'<rect x="{sx + 10}" y="{sy + 14}" width="3" height="22" rx="1.5" fill="{AMBER}"/>')
    svg.text(Txt(sx + 22, sy + 29, "SENTINEL LOCKS (ZERO-PII)", 10.2, AMBER, bold=True, spacing=0.9, max_w=sw - 34))
    reasons = l4_sn.get("lock_reasons") or {}
    for i, (hkey, reason) in enumerate(sorted(reasons.items())):
        ry = sy + 64 + i * 44
        svg.text(Txt(sx + 22, ry, hkey, 12.5, PURPLE, bold=True, mono=True, max_w=sw - 40))
        svg.add(f'<rect x="{sx + 22}" y="{ry + 10}" width="{sw - 44}" height="24" rx="12" fill="{AMBER}" fill-opacity="0.14" stroke="{AMBER}" stroke-opacity="0.6"/>')
        svg.text(Txt(sx + sw / 2, ry + 26, reason, 11, AMBER, bold=True, mono=True, anchor="middle", max_w=sw - 54))
    svg.text(Txt(sx + 22, sy + sh - 18, "No prompts, tokens, or tenant IDs stored.", 10.5, DIM, max_w=sw - 36))
    return svg.render()
