"""Draw a rink snapshot as SVG (for showing the game inside Streamlit, e.g. on Streamlit Cloud)."""

from __future__ import annotations

from html import escape

W, H, R = 1200, 600, 120
TEAM = {"Red": "#d62828", "Blue": "#2563eb"}


def _static() -> str:
    dots = "".join(
        f'<circle cx="{x}" cy="{y}" r="60" fill="none" stroke="#c8102e" stroke-width="2"/>'
        f'<circle cx="{x}" cy="{y}" r="5" fill="#c8102e"/>'
        for x, y in ((240, 170), (240, 430), (960, 170), (960, 430))
    )
    return (
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="{R}" fill="#f4f8fb"/>'
        '<rect x="597" y="0" width="6" height="600" fill="#c8102e"/>'
        '<rect x="446" y="0" width="8" height="600" fill="#1d4ed8"/>'
        '<rect x="746" y="0" width="8" height="600" fill="#1d4ed8"/>'
        '<rect x="88" y="0" width="3" height="600" fill="#c8102e"/>'
        '<rect x="1109" y="0" width="3" height="600" fill="#c8102e"/>'
        '<circle cx="600" cy="300" r="60" fill="none" stroke="#1d4ed8" stroke-width="2"/>'
        + dots +
        '<path d="M90 248 A52 52 0 0 1 90 352 Z" fill="#96c8ff" opacity="0.8"/>'
        '<path d="M1110 248 A52 52 0 0 0 1110 352 Z" fill="#96c8ff" opacity="0.8"/>'
        '<rect x="64" y="268" width="26" height="64" fill="none" stroke="#333" stroke-width="3"/>'
        '<rect x="1110" y="268" width="26" height="64" fill="none" stroke="#333" stroke-width="3"/>'
        f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="{R}" fill="none" stroke="#ffd166" stroke-width="5"/>'
    )


_STATIC = _static()


def render_svg(state: dict, banner: str = "") -> str:
    parts = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
             'style="width:100%;height:auto;font-family:Arial,sans-serif">', _STATIC]
    for p in (state.get("players") or {}).values():
        r = 20 if p.get("position") == "Goalie" else 13
        x, y = float(p["x"]), float(p["y"])
        colour = TEAM.get(p.get("team"), "#777")
        ring = f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r + 3}" fill="none" stroke="#111" stroke-width="3"/>' if p.get("has_puck") else ""
        parts.append(
            f'{ring}<circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" fill="{colour}"/>'
            f'<text x="{x:.0f}" y="{y + 4:.0f}" font-size="12" font-weight="bold" fill="#fff" text-anchor="middle">'
            f'{escape(str(p.get("position", "?"))[:1])}</text>'
            f'<text x="{x:.0f}" y="{y - r - 6:.0f}" font-size="12" fill="#222" text-anchor="middle">'
            f'{escape(str(p.get("name", "")))}</text>'
        )
    puck = state.get("puck") or {}
    parts.append(f'<circle cx="{float(puck.get("x", 600)):.0f}" cy="{float(puck.get("y", 300)):.0f}" r="5" fill="#111"/>')
    if banner:
        parts.append(f'<text x="600" y="130" font-size="64" font-weight="bold" fill="#c8102e" '
                     f'stroke="#fff" stroke-width="2" text-anchor="middle">{escape(banner)}</text>')
    parts.append("</svg>")
    return "".join(parts)
