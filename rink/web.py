"""Browser pages served by The Rink.

* ``/scoreboard``               live box score + play-by-play (auto refresh)
* ``/api/scoreboard/download``  markdown game report
* ``/rink``                     live canvas viewer -- watch from any laptop on the LAN,
                                or when the server runs with ``--headless``
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, PlainTextResponse

router = APIRouter()


def _sm():
    from rink import api  # late import avoids a cycle
    return api.state_manager


def game_report_markdown(summary: dict) -> str:
    score = summary.get("score", {})
    shots = summary.get("shots", {})
    lines = [
        f"# Agentic Hockey - Game {summary.get('game_number', 1)} report",
        "",
        f"**Final/Current score:** Red {score.get('Red', 0)} - {score.get('Blue', 0)} Blue  ",
        f"**Shots:** Red {shots.get('Red', 0)} - {shots.get('Blue', 0)} Blue  ",
        f"**Status:** {summary.get('phase', '')}",
        "",
        "## Box score",
        "",
        "| Player | Team | Pos | G | A | S | SV | Hits | Blocks | Passes | Turnovers |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in summary.get("players", {}).values():
        lines.append(
            f"| {p['name']} | {p['team']} | {p['position']} | {p['goals']} | {p['assists']} | "
            f"{p['shots']} | {p['saves']} | {p['hits']} | {p['blocks']} | {p['passes']} | {p['turnovers']} |"
        )
    lines += ["", "## Play-by-play", ""]
    for e in summary.get("events", []):
        lines.append(f"- P{e['period']} {e['clock']} - {e['text']}")
    return "\n".join(lines) + "\n"


@router.get("/api/scoreboard/download")
def download_report() -> PlainTextResponse:
    sm = _sm()
    if not sm.acquire():
        return PlainTextResponse("busy", status_code=503)
    try:
        md = game_report_markdown(sm.export_summary())
    finally:
        sm.release()
    return PlainTextResponse(
        md, media_type="text/markdown",
        headers={"Content-Disposition": "attachment; filename=hockey_game_report.md"},
    )


_SCOREBOARD_HTML = """<!doctype html><html><head><meta charset="utf-8">
<title>Agentic Hockey - Scoreboard</title>
<style>
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;background:#0d1b2a;color:#e0e6ed;margin:0;padding:24px}
 h1{margin:0 0 4px} .big{font-size:44px;font-weight:700;letter-spacing:1px}
 .red{color:#ff6b6b}.blue{color:#6ba8ff} table{border-collapse:collapse;width:100%;margin-top:12px}
 th,td{padding:6px 8px;border-bottom:1px solid #22344a;text-align:left;font-size:14px}
 th{color:#9fb3c8;font-weight:600} .grid{display:grid;grid-template-columns:1.4fr 1fr;gap:24px}
 .pbp{max-height:70vh;overflow:auto;font-size:14px;line-height:1.5}
 a.btn{display:inline-block;margin-top:8px;padding:8px 14px;background:#1f6feb;color:#fff;border-radius:6px;text-decoration:none}
</style></head><body>
<h1>Agentic Hockey</h1><div id="hdr" class="big"></div><div id="sub"></div>
<a class="btn" href="/api/scoreboard/download">Download game report (.md)</a>
<a class="btn" href="/rink">Watch live</a>
<div class="grid"><div><h3>Box score</h3><table id="box"></table></div>
<div><h3>Play-by-play</h3><div id="pbp" class="pbp"></div></div></div>
<script>
async function tick(){
 try{
  const s=await (await fetch('/api/scoreboard')).json();
  const ev=(await (await fetch('/api/events')).json()).events;
  const m=Math.floor(s.clock/60), sec=String(Math.floor(s.clock%60)).padStart(2,'0');
  document.getElementById('hdr').innerHTML=`<span class=red>RED ${s.score.Red}</span> &ndash; <span class=blue>${s.score.Blue} BLUE</span>`;
  document.getElementById('sub').textContent=`${s.phase} | Period ${s.period} | ${m}:${sec} | Shots ${s.shots.Red}-${s.shots.Blue}`;
  let rows='<tr><th>Player</th><th>Team</th><th>Pos</th><th>G</th><th>A</th><th>S</th><th>SV</th><th>Hits</th><th>TO</th></tr>';
  for(const p of Object.values(s.players)){rows+=`<tr><td>${p.name}</td><td class=${p.team.toLowerCase()}>${p.team}</td><td>${p.position}</td><td>${p.goals}</td><td>${p.assists}</td><td>${p.shots}</td><td>${p.saves}</td><td>${p.hits}</td><td>${p.turnovers}</td></tr>`}
  document.getElementById('box').innerHTML=rows;
  document.getElementById('pbp').innerHTML=ev.slice().reverse().map(e=>`<div>P${e.period} ${e.clock} &mdash; ${e.text}</div>`).join('');
 }catch(e){}
}
tick(); setInterval(tick,1500);
</script></body></html>"""


@router.get("/scoreboard", response_class=HTMLResponse)
def scoreboard_page() -> str:
    return _SCOREBOARD_HTML


_VIEWER_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Agentic Hockey - Live</title>
<style>body{margin:0;background:#0d1b2a;color:#e0e6ed;font-family:system-ui,Arial}
#hud{padding:8px 14px;font-size:20px;font-weight:600}canvas{display:block;margin:0 auto;max-width:100%}
#last{padding:6px 14px;color:#9fb3c8}</style></head><body>
<div id="hud">connecting...</div><canvas id="c" width="1200" height="600"></canvas><div id="last"></div>
<script>
const c=document.getElementById('c'),g=c.getContext('2d');
const W=1200,H=600,R=120;
function rr(){g.beginPath();g.moveTo(R,0);g.lineTo(W-R,0);g.arcTo(W,0,W,R,R);g.lineTo(W,H-R);g.arcTo(W,H,W-R,H,R);g.lineTo(R,H);g.arcTo(0,H,0,H-R,R);g.lineTo(0,R);g.arcTo(0,0,R,0,R);g.closePath();}
function rink(){g.fillStyle='#0d1b2a';g.fillRect(0,0,W,H);rr();g.fillStyle='#f4f8fb';g.fill();g.save();rr();g.clip();
 g.fillStyle='#c8102e';g.fillRect(597,0,6,H);g.fillStyle='#1d4ed8';g.fillRect(447,0,8,H);g.fillRect(745,0,8,H);
 g.fillStyle='#c8102e';g.fillRect(88,0,3,H);g.fillRect(1109,0,3,H);
 g.strokeStyle='#1d4ed8';g.lineWidth=2;g.beginPath();g.arc(600,300,60,0,7);g.stroke();
 g.strokeStyle='#c8102e';for(const[x,y] of [[240,170],[240,430],[960,170],[960,430]]){g.beginPath();g.arc(x,y,60,0,7);g.stroke();g.fillStyle='#c8102e';g.beginPath();g.arc(x,y,5,0,7);g.fill();}
 g.fillStyle='rgba(80,160,255,.35)';g.beginPath();g.arc(90,300,52,-Math.PI/2,Math.PI/2);g.fill();g.beginPath();g.arc(1110,300,52,Math.PI/2,3*Math.PI/2);g.fill();
 g.strokeStyle='#333';g.lineWidth=3;g.strokeRect(64,268,26,64);g.strokeRect(1110,268,26,64);g.restore();
 rr();g.strokeStyle='#ffd166';g.lineWidth=5;g.stroke();}
async function tick(){try{const s=await (await fetch('/api/state')).json();rink();
 for(const[k,p] of Object.entries(s.players)){const r=p.position==='Goalie'?20:13;g.fillStyle=p.team==='Red'?'#d62828':'#2563eb';
  g.beginPath();g.arc(p.x,p.y,r,0,7);g.fill();if(p.has_puck){g.strokeStyle='#111';g.lineWidth=3;g.stroke();}
  g.fillStyle='#fff';g.font='bold 12px Arial';g.textAlign='center';g.fillText(p.position[0],p.x,p.y+4);
  g.fillStyle='#111';g.font='11px Arial';g.fillText(p.name,p.x,p.y-r-5);}
 g.fillStyle='#111';g.beginPath();g.arc(s.puck.x,s.puck.y,5,0,7);g.fill();
 const m=Math.floor(s.clock/60),sec=String(Math.floor(s.clock%60)).padStart(2,'0');
 document.getElementById('hud').textContent=`RED ${s.score.Red} - ${s.score.Blue} BLUE   |   P${s.period}  ${m}:${sec}   |   ${s.match_state}   |   SOG ${s.shots.Red}-${s.shots.Blue}`;
 document.getElementById('last').textContent=s.last_event||'';}catch(e){document.getElementById('hud').textContent='server not reachable';}}
setInterval(tick,100);
</script></body></html>"""


@router.get("/rink", response_class=HTMLResponse)
def viewer_page() -> str:
    return _VIEWER_HTML
