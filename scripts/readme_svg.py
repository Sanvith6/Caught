"""Pure-SVG templates for the Caught-Oblivious README (hero, architecture, terminal).

Every text run is measured with matplotlib's DejaVu font metrics (a deliberately
wide fallback font) and the build fails if any string overflows its container,
so GitHub's narrower system fonts can never clip it either.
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
    """Measure rendered width (px) of ``s`` in DejaVu Sans / Sans Mono."""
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
    """Minimal SVG builder with overflow-checked text."""

    def __init__(self, width: int, height: int, title: str) -> None:
        self.w, self.h = width, height
        self.title = title
        self.defs: list[str] = []
        self.body: list[str] = []
        self.texts: list[tuple[str, float, float]] = []  # (string, left, right)

    def add(self, raw: str) -> None:
        self.body.append(raw)

    def text(self, t: Txt) -> None:
        width = text_width(t.s, t.size, t.bold, t.mono) + t.spacing * max(0, len(t.s) - 1)
        if t.max_w is not None and width > t.max_w:
            raise SvgOverflowError(f"{self.title}: '{t.s}' is {width:.0f}px > max {t.max_w:.0f}px")
        left = t.x - (width if t.anchor == "end" else width / 2 if t.anchor == "middle" else 0)
        if left < 0 or left + width > self.w:
            raise SvgOverflowError(f"{self.title}: '{t.s}' spans {left:.0f}..{left + width:.0f} outside 0..{self.w}")
        self.texts.append((t.s, left, left + width))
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
        """Monospace line made of (text, color, bold) runs, overflow-checked as a whole."""
        full = "".join(r[0] for r in runs)
        width = text_width(full, size, False, True)
        if width > max_w:
            raise SvgOverflowError(f"{self.title}: terminal line '{full}' is {width:.0f}px > {max_w:.0f}px")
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


def _chip(svg: Svg, x: float, y: float, label: str, value: str, color: str) -> float:
    """Draw a stat chip; returns its width."""
    pad, gap = 14, 10
    lw = text_width(label, 12.5, True)
    vw = text_width(value, 13.5, True, True)
    w = pad + lw + gap + vw + pad
    svg.add(f'<rect x="{x}" y="{y}" width="{w:.1f}" height="32" rx="16" fill="{BG1}" stroke="{color}" stroke-opacity="0.55"/>')
    svg.text(Txt(x + pad, y + 21, label, 12.5, MUTED, bold=True))
    svg.text(Txt(x + pad + lw + gap, y + 21.5, value, 13.5, color, bold=True, mono=True))
    return w


# --------------------------------------------------------------------------- hero


def hero_banner(m: dict[str, Any]) -> str:
    t4b = m["test4b"]
    svg = Svg(1200, 320, "Caught-Oblivious: Zero-Fork Differentially Private KV-Cache Isolation for Multi-Tenant vLLM")
    svg.defs.append(
        f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{BG0}"/>'
        f'<stop offset="1" stop-color="{BG1}"/></linearGradient>'
        f'<radialGradient id="glow" cx="0.78" cy="0.45" r="0.45"><stop offset="0" stop-color="{CYAN}" stop-opacity="0.16"/>'
        f'<stop offset="1" stop-color="{CYAN}" stop-opacity="0"/></radialGradient>'
    )
    _grid_defs(svg, "grid", 32, GRID)
    svg.add('<rect width="1200" height="320" rx="14" fill="url(#bg)"/>')
    svg.add('<rect width="1200" height="320" rx="14" fill="url(#grid)" opacity="0.55"/>')
    svg.add('<rect width="1200" height="320" rx="14" fill="url(#glow)"/>')
    svg.add(f'<rect x="0.5" y="0.5" width="1199" height="319" rx="14" fill="none" stroke="{BORDER}"/>')

    svg.text(Txt(64, 70, "OPEN-SOURCE  ·  APACHE-2.0  ·  v1.0.0", 12, CYAN, bold=True, spacing=1.5, max_w=560))
    svg.text(Txt(62, 132, "Caught-Oblivious", 54, TEXT, bold=True, max_w=640))
    svg.text(Txt(64, 172, "Zero-Fork Differentially Private KV-Cache Isolation", 20, "#C9D1D9", max_w=640))
    svg.text(Txt(64, 200, "for Multi-Tenant vLLM", 20, "#C9D1D9", max_w=640))

    gt_s, gt_c = t4b["stock"]["gt_r2_post"], t4b["caught"]["gt_r2_post"]
    c5_s, c5_c = t4b["stock"]["cls5_pct"], t4b["caught"]["cls5_pct"]
    x = 64.0
    x += _chip(svg, x, 244, "GT R²", f"{gt_s:.3f} → {gt_c:.3f}", GREEN) + 12
    x += _chip(svg, x, 244, "5-Class Spy", f"{c5_s:.0f}% → {c5_c:.1f}%", GREEN) + 12
    _chip(svg, x, 244, "vLLM Plugin", "Zero-Fork", CYAN)

    _hero_lanes(svg, m)
    return svg.render()


def _hero_lanes(svg: Svg, m: dict[str, Any]) -> None:
    """Isolated tenant KV lanes guarded by a DP-clock shield; the spy lane is sandboxed."""
    x0, y0, cell, gap, lane_h = 836, 74, 15, 4, 34
    lanes = [("tenant-a", CYAN, 13), ("tenant-b", GREEN, 10), ("tenant-c", PURPLE, 12), ("spy", RED, 5)]
    svg.add(f'<rect x="{x0 - 20}" y="{y0 - 22}" width="356" height="{len(lanes) * lane_h + 30}" rx="12" '
            f'fill="{BG0}" fill-opacity="0.55" stroke="{BORDER}"/>')
    for i, (name, color, n) in enumerate(lanes):
        y = y0 + i * lane_h
        svg.text(Txt(x0, y + 12, name, 10.5, MUTED, mono=True))
        bx = x0 + 70
        for k in range(14):
            filled = k < n
            op = 0.9 if filled else 0.12
            svg.add(f'<rect x="{bx + k * (cell + gap)}" y="{y}" width="{cell}" height="{cell}" rx="3" '
                    f'fill="{color}" fill-opacity="{op}"/>')
        if name == "spy":
            lx = bx + 5 * (cell + gap) + 6
            svg.add(f'<rect x="{lx - 3}" y="{y - 4}" width="{9 * (cell + gap) + 2}" height="{cell + 8}" rx="5" '
                    f'fill="none" stroke="{AMBER}" stroke-dasharray="4 3"/>')
            svg.text(Txt(lx + 6, y + 12, "sandboxed · fixed lease", 10.5, AMBER, mono=True))
        if i < len(lanes) - 1:
            svg.add(f'<line x1="{x0}" y1="{y + lane_h - 9}" x2="{x0 + 330}" y2="{y + lane_h - 9}" '
                    f'stroke="{BORDER}" stroke-dasharray="2 4"/>')
    # DP clock shield
    cx, cy = 1100, 228
    svg.add(f'<path d="M {cx} {cy - 44} L {cx + 36} {cy - 30} L {cx + 36} {cy + 2} '
            f'C {cx + 36} {cy + 26} {cx + 18} {cy + 40} {cx} {cy + 48} '
            f'C {cx - 18} {cy + 40} {cx - 36} {cy + 26} {cx - 36} {cy + 2} L {cx - 36} {cy - 30} Z" '
            f'fill="{BG1}" stroke="{CYAN}" stroke-width="2"/>')
    svg.add(f'<circle cx="{cx}" cy="{cy}" r="19" fill="none" stroke="{GREEN}" stroke-width="2"/>')
    for k in range(12):
        a = math.radians(k * 30)
        r1, r2 = (15, 19) if k % 3 else (12, 19)
        svg.add(f'<line x1="{cx + r1 * math.sin(a):.1f}" y1="{cy - r1 * math.cos(a):.1f}" '
                f'x2="{cx + r2 * math.sin(a):.1f}" y2="{cy - r2 * math.cos(a):.1f}" stroke="{GREEN}" stroke-width="1.5"/>')
    svg.add(f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - 11}" stroke="{TEXT}" stroke-width="2" stroke-linecap="round"/>')
    svg.add(f'<line x1="{cx}" y1="{cy}" x2="{cx + 8}" y2="{cy + 4}" stroke="{TEXT}" stroke-width="2" stroke-linecap="round"/>')
    svg.text(Txt(cx - 50, cy + 6, "DP epoch", 10.5, MUTED, mono=True, anchor="end"))
    svg.text(Txt(cx - 50, cy + 21, f"ε={m['config']['epsilon']:.2f}", 10.5, CYAN, mono=True, anchor="end"))


# ------------------------------------------------------------------- architecture


def _card(svg: Svg, x: float, y: float, w: float, h: float, color: str, title: str, lines: list[str],
          tag: str | None = None, title_size: float = 15) -> None:
    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{PANEL}" stroke="{color}" stroke-opacity="0.8" stroke-width="1.4"/>')
    svg.add(f'<rect x="{x}" y="{y + 12}" width="3" height="{h - 24}" rx="1.5" fill="{color}"/>')
    inner = w - 36
    ty = y + 30
    if tag:
        svg.text(Txt(x + 18, ty - 4, tag, 10.5, color, bold=True, spacing=1.0, max_w=inner))
        ty += 18
    svg.text(Txt(x + 18, ty, title, title_size, TEXT, bold=True, mono=title.endswith(".rs"), max_w=inner))
    for i, ln in enumerate(lines):
        svg.text(Txt(x + 18, ty + 21 + i * 18, ln, 12.5, MUTED, max_w=inner))


def _arrow(svg: Svg, x1: float, y1: float, x2: float, y2: float, color: str, dashed: bool = False) -> None:
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    mid = "arrowA" if color == AMBER else "arrowC"
    svg.add(f'<path d="M {x1} {y1} L {x2} {y2}" stroke="{color}" stroke-width="1.8" fill="none"{dash} marker-end="url(#{mid})"/>')


def architecture(m: dict[str, Any]) -> str:
    total = m["telemetry"]["total_blocks"]
    elastic = m["telemetry"]["sum_leases_blocks"]
    scratch = total - elastic
    svg = Svg(1100, 420, "Caught-Oblivious architecture: vLLM BlockPool, fail-closed plugin boundary, Rust PyO3 core, zero-PII telemetry")
    _grid_defs(svg, "g2", 28, GRID)
    for mid, col in (("arrowC", CYAN), ("arrowA", AMBER)):
        svg.defs.append(
            f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{col}"/></marker>'
        )
    svg.add(f'<rect width="1100" height="420" rx="14" fill="{BG0}"/>')
    svg.add('<rect width="1100" height="420" rx="14" fill="url(#g2)" opacity="0.6"/>')
    svg.add(f'<rect x="0.5" y="0.5" width="1099" height="419" rx="14" fill="none" stroke="{BORDER}"/>')

    _card(svg, 24, 128, 196, 132, CYAN, "vLLM V1", ["BlockPool +", "FreeKVCacheBlockQueue", "(unmodified)"], tag="UPSTREAM")
    _card(svg, 254, 128, 196, 132, GREEN, "caught_vllm", ["Fail-closed plugin", "boundary via", "vllm.general_plugins"], tag="PYTHON")
    _arrow(svg, 220, 194, 252, 194, CYAN)

    # Fail-closed escape hatch
    svg.add(f'<rect x="254" y="322" width="196" height="56" rx="10" fill="{BG1}" stroke="{AMBER}" stroke-dasharray="5 4"/>')
    svg.text(Txt(352, 345, "Stock vLLM LRU", 13.5, AMBER, bold=True, anchor="middle", max_w=180))
    svg.text(Txt(352, 364, "On fault → 0 dropped reqs", 11.5, MUTED, anchor="middle", max_w=184))
    _arrow(svg, 352, 262, 352, 318, AMBER, dashed=True)
    svg.text(Txt(360, 296, "on error / drift", 11, AMBER, mono=True, max_w=120))

    # Rust core container
    rx, ry, rw, rh = 484, 30, 376, 360
    svg.add(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="14" fill="{BG1}" stroke="{PURPLE}" stroke-opacity="0.7" stroke-dasharray="2 0"/>')
    svg.text(Txt(rx + 20, ry + 28, "RUST PYO3 CORE", 11, PURPLE, bold=True, spacing=1.2, max_w=200))
    svg.text(Txt(rx + rw - 20, ry + 28, "caught_kv_pyo3", 12, MUTED, mono=True, anchor="end", max_w=180))
    cards = [
        ("lease.rs", CYAN, ["KV-Cgroups Lease Plane", f"{elastic} elastic + {scratch} scratch blocks"]),
        ("dp_epoch.rs", GREEN, ["Exogenous-Clock DP Rebalancer", "Laplace demand · ε budget freeze"]),
        ("sentinel.rs", AMBER, ["Zero-PII Probe Detector", "Track 1 mirror-sweep · Track 2 churn"]),
    ]
    for i, (title, col, lines) in enumerate(cards):
        _card(svg, rx + 18, ry + 46 + i * 102, rw - 36, 90, col, title, lines)
    _arrow(svg, 450, 194, 482, 194, CYAN)

    _card(svg, 894, 128, 176, 132, PURPLE, "Telemetry", ["caught_oblivious_*", "Prometheus +", "caught-top CLI"], tag="ZERO-PII")
    _arrow(svg, 860, 194, 892, 194, CYAN)
    return svg.render()


# ----------------------------------------------------------------------- terminal


def terminal_demo(m: dict[str, Any]) -> str:
    chk = m["caught_check"]
    top_lines = m["caught_top_table"].splitlines()
    w, h, size, lh = 960, 380, 12.5, 15.6
    svg = Svg(w, h, "caught-check and caught-top --once terminal output")
    svg.add(f'<rect width="{w}" height="{h}" rx="12" fill="{BG0}"/>')
    svg.add(f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="none" stroke="{BORDER}"/>')
    svg.add(f'<path d="M 0.5 12.5 A 12 12 0 0 1 12.5 0.5 L {w - 12.5} 0.5 A 12 12 0 0 1 {w - 0.5} 12.5 L {w - 0.5} 34 L 0.5 34 Z" fill="{BG1}"/>')
    svg.add(f'<line x1="0" y1="34" x2="{w}" y2="34" stroke="{BORDER}"/>')
    for i, col in enumerate(("#FF5F57", "#FEBC2E", "#28C840")):
        svg.add(f'<circle cx="{20 + i * 20}" cy="17" r="6" fill="{col}"/>')
    svg.text(Txt(w / 2, 22, "caught-check && caught-top --once", 12.5, MUTED, mono=True, anchor="middle", max_w=500))

    x, y, max_w = 22.0, 58.0, w - 44.0
    prompt = ("$ ", GREEN, True)
    lines: list[list[tuple[str, str, bool]]] = [
        [prompt, ("caught-check", TEXT, True), ("   # wheel, .so shadowing, vLLM hooks, config", DIM, False)],
        [("{", MUTED, False)],
        [('  "ok": ', CYAN, False), (str(chk["ok"]).lower(), GREEN, True), (",", MUTED, False),
         (f"                      PASS · exit {chk['exit_code']}", GREEN, True)],
        [('  "caught_kv_pyo3_version": ', CYAN, False), (f'"{chk["caught_kv_pyo3_version"]}"', AMBER, False), (",", MUTED, False)],
        [('  "shadowing_sos": ', CYAN, False), ("[]" if chk["shadowing_sos_count"] == 0 else f"[{chk['shadowing_sos_count']} paths]", GREEN, True), (",", MUTED, False)],
        [('  "vllm": ', CYAN, False), (f'{{ "version": "{chk["vllm_version"]}", "hooks_compatible": ', MUTED, False),
         (str(chk["hooks_compatible"]).lower(), GREEN, True), (" },", MUTED, False)],
        [('  "errors": ', CYAN, False), ("[]" if chk["errors_count"] == 0 else f"[{chk['errors_count']}]", GREEN, True),
         ("   ...", DIM, False)],
        [("}", MUTED, False)],
        [prompt, ("caught-top --source telemetry_snapshot.json --once", TEXT, True)],
    ]
    for ln in top_lines:
        if ln.startswith("+"):
            lines.append([(ln, BORDER, False)])
        elif ln.startswith("|"):
            cells = ln.split("|")
            runs: list[tuple[str, str, bool]] = [("|", BORDER, False)]
            for j, c in enumerate(cells[1:-1]):
                header = "Live Audit" in ln or c.strip() == "Value"
                col = TEXT if header else (CYAN if j == 0 else GREEN)
                runs += [(c, col, header), ("|", BORDER, False)]
            lines.append(runs)
        elif ln.startswith("  - "):
            k, _, v = ln[4:].partition(": ")
            lines.append([("  - ", DIM, False), (k, PURPLE, False), (": ", DIM, False), (v, AMBER, True)])
        else:
            lines.append([(ln, MUTED, False)])
    if y + (len(lines) - 1) * lh > h - 12:
        raise SvgOverflowError(f"terminal: {len(lines)} lines do not fit in {h}px")
    for i, runs in enumerate(lines):
        svg.rich_line(x, y + i * lh, runs, size, max_w)
    return svg.render()
