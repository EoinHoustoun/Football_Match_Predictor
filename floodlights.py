"""Floodlights: the match posters that open Home.

One match at a time: both clubs' colours, two players and one number, the draws
our model expects in 100 games, next to the bookies' count. Read-only: it draws
what `matchday_state` and the portfolios already say and never places anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

import matchday as md

FACES = Path(__file__).resolve().parent / "assets" / "club_faces.json"

# (shirt colour, change colour). Every one keeps white and yellow text readable.
COLOURS = {
    "Arsenal": ("#c8102e", "#14213d"), "Aston Villa": ("#6b1237", "#2a6f97"),
    "Bournemouth": ("#b01020", "#16181d"), "Brentford": ("#c4122f", "#16181d"),
    "Brighton": ("#0a4da8", "#0f6e5a"), "Chelsea": ("#123a9c", "#16181d"),
    "Coventry": ("#176d92", "#16181d"), "Crystal Palace": ("#1b458f", "#a3122a"),
    "Everton": ("#12309a", "#16181d"), "Fulham": ("#23262e", "#a3122a"),
    "Hull": ("#1f1a14", "#8a4b08"), "Ipswich": ("#1741b4", "#8c1526"),
    "Leeds": ("#1d3f8a", "#16181d"), "Liverpool": ("#b80f2a", "#0f5c50"),
    "Man City": ("#1f6ba6", "#16181d"), "Man United": ("#c0141f", "#16181d"),
    "Newcastle": ("#23262e", "#2b6a4d"), "Nott'm Forest": ("#b8101c", "#1a2340"),
    "Sunderland": ("#c21329", "#16181d"), "Tottenham": ("#14224f", "#3b2a78"),
}
DEFAULT = ("#2a3558", "#4a2a63")


def _rgb(c: str) -> tuple[int, int, int]:
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def dark_badge(url: str) -> str:
    """ESPN's version for dark backgrounds. Coventry has none, so it keeps its own."""
    return url if url.endswith("/388.png") else url.replace("/soccer/500/", "/soccer/500-dark/")


def pair_colours(home: str, away: str) -> tuple[str, str]:
    """Home in its shirt; away changes colour when the two would clash."""
    h, (a, change) = COLOURS.get(home, DEFAULT)[0], COLOURS.get(away, DEFAULT)
    gap = sum((x - y) ** 2 for x, y in zip(_rgb(h), _rgb(a))) ** 0.5
    return h, (change if gap < 90 else a)


def matches(state: dict, lines: list[tuple[str, dict]], badges: dict, faces: dict) -> list[dict]:
    """The next matchday as posters, the ones we have backed first."""
    out = []
    for q in state["preds"]:
        h, a, day = q["home"], q["away"], str(q["fix_date"])[:10]
        market = md.market_probs(state["odds"].get((h, a)))
        ko = md.kickoff_local(q.get("time_utc"))
        ch, ca = pair_colours(h, a)
        bets = [{"line": name, "stake": f"£{b['stake']:,.0f}", "odds": f"{b['odds']:.2f}",
                 "on": md.MARKET_LABELS.get(b["market"], b["market"]).lower()}
                for name, p in lines for b in p["bets"]
                if b["status"] == "pending" and b.get("home") == h and b.get("away") == a
                and str(b.get("date"))[:10] == day]

        def side(team, colour):
            return {"name": team, "colour": colour, "badge": dark_badge(badges.get(team, "")),
                    "face": (faces.get(team) or {}).get("photo", ""),
                    "player": (faces.get(team) or {}).get("name", "")}
        out.append({"home": side(h, ch), "away": side(a, ca), "bets": bets,
                    "when": ko.strftime("%a %H:%M") if ko else q["fix_date"].strftime("%a %-d %b"),
                    "sort": str(q.get("time_utc") or day),
                    "ours": round(q["main"]["draw"] * 100),
                    "bookies": round(market["D"] * 100) if market else None})
    return sorted(out, key=lambda m: (not m["bets"], m["sort"]))


def load_faces() -> dict:
    try:
        return json.loads(FACES.read_text())
    except (OSError, ValueError):
        return {}                               # no file: posters still show badges


CSS = """
*{box-sizing:border-box;margin:0}
.fl{font:500 16px/1.4 Inter,system-ui,sans-serif;color:#fff}
button{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer}
button:focus-visible{outline:3px solid #ffd600;outline-offset:3px}
.poster{position:relative;height:540px;overflow:hidden;border-radius:22px;background:#05070d;touch-action:pan-y}
.half{position:absolute;inset:0}
.half.h{clip-path:polygon(0 0,56.1% 0,44.1% 100%,0 100%)}
.half.a{clip-path:polygon(56% 0,100% 0,100% 100%,44% 100%)}
.wm{position:absolute;width:520px;top:10px;opacity:.16}.h .wm{left:-120px}.a .wm{right:-120px}
.poster::after{content:"";position:absolute;inset:0;background:linear-gradient(transparent 45%,#05070dee 96%);pointer-events:none}
.ply{position:absolute;bottom:0;height:440px}.ply.h{left:6%}.ply.a{right:6%}
.mid{position:absolute;z-index:2;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;pointer-events:none}
.disp,.mid,.nm,.bet,.cta,h2{font-family:"Barlow Condensed","Arial Narrow",sans-serif}
.big{font-size:190px;line-height:.86;font-weight:700;color:#ffd600;text-shadow:0 4px 26px #000a;font-variant-numeric:tabular-nums}
.q{font-size:30px;line-height:1.25;font-weight:600;text-shadow:0 2px 10px #000}
.nm{position:absolute;z-index:2;bottom:26px;font-weight:700;font-size:50px;line-height:1;text-transform:uppercase;display:flex;align-items:center;gap:16px;max-width:46%}
.nm img{width:76px;height:76px;object-fit:contain}.nm.h{left:36px}.nm.a{right:36px;flex-direction:row-reverse;text-align:right}
.nav{position:absolute;z-index:3;top:calc(50% - 28px);width:56px;height:56px;border-radius:50%;background:#05070dcc;font-size:26px;transition:transform .12s ease-out}
.nav:active{transform:scale(.92)}.nav.p{left:18px}.nav.n{right:18px}
.act{display:flex;justify-content:center;align-items:center;gap:12px 28px;padding:20px 0;flex-wrap:wrap}
.bet{font-weight:600;font-size:25px;line-height:1.25;text-align:center}.bet b{color:#ffd600;font-weight:600}
.cta{min-height:52px;padding:0 28px;border-radius:12px;background:#ffd600;color:#10121a;font-weight:600;font-size:24px;transition:transform .15s ease-out}
.cta:hover{transform:translateY(-3px)}.cta:active{transform:scale(.97)}
.minis{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;padding:6px 3px}
.mini{position:relative;display:flex;gap:6px;padding:10px 8px;border-radius:14px;border:2px solid #3a4468;transition:transform .15s ease-out;flex:none}
.mini:hover{transform:translateY(-3px)}.mini[aria-pressed=true]{border-color:#ffd600}
.mini img{width:38px;height:38px;object-fit:contain}
.tick{position:absolute;top:-9px;right:-7px;background:#ffd600;color:#10121a;border-radius:8px;padding:0 6px;font-size:13px;font-weight:600}
dialog{margin:auto;border:0;border-radius:22px;width:min(620px,94vw);padding:28px;color:#fff;background:#111830;text-align:center}
dialog::backdrop{background:#000b}h2{font-size:38px;line-height:1.1;font-weight:700}
.dots{display:grid;grid-template-columns:repeat(20,1fr);gap:6px;margin:20px 0}
.dots i{aspect-ratio:1;border-radius:50%;background:#33406b}.dots .both{background:#fff}.dots .us{background:#ffd600}.dots .them{background:none;border:2px solid #fff}
.key{font-size:20px;font-weight:600}.key em{font-style:normal;color:#ffd600}.key p{margin-top:6px}dialog .cta{margin-top:20px}
@keyframes fromL{from{transform:translateX(-100%)}}@keyframes fromR{from{transform:translateX(100%)}}
@keyframes inL{from{opacity:0;transform:translateX(-90px)}}@keyframes inR{from{opacity:0;transform:translateX(90px)}}
@keyframes up{from{opacity:0;transform:translateY(24px)}}@keyframes pop{from{opacity:0;transform:scale(.6)}60%{opacity:1;transform:scale(1.06)}}
.go .half.h{animation:fromL .4s cubic-bezier(.2,.8,.2,1) both}.go .half.a{animation:fromR .4s cubic-bezier(.2,.8,.2,1) both}
.go .ply.h{animation:inL .42s .12s cubic-bezier(.2,.8,.2,1) both}.go .ply.a{animation:inR .42s .12s cubic-bezier(.2,.8,.2,1) both}
.go .nm{animation:up .35s .2s ease-out both}.go .big{animation:pop .4s .25s ease-out both}
dialog[open]{animation:pop .26s ease-out}dialog[open] .both,dialog[open] .us,dialog[open] .them{animation:pop .25s both}
@media(max-width:700px){
.poster{height:480px}.big{font-size:104px}.q{font-size:22px}.mid{justify-content:flex-start;padding-top:18px}
.ply{height:210px;bottom:66px}.ply.h{left:-14px}.ply.a{right:-14px}.nav{top:150px;width:48px;height:48px}
.nm{font-size:25px;bottom:14px;gap:8px;max-width:48%}.nm img{width:44px;height:44px}.nm.h{left:12px}.nm.a{right:12px}
.minis{flex-wrap:nowrap;justify-content:flex-start;overflow-x:auto;padding:12px 8px}.dots{gap:4px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""

JS = r"""
const FONT = "https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&display=swap";
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const img = (u, alt, cls) => u ? `<img class="${cls || ""}" src="${esc(u)}" alt="${esc(alt)}">` : "";

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".fl");
  if (!root) return;
  const stamp = JSON.stringify(data.matches);
  if (root.dataset.stamp === stamp) return;          // same data: leave it alone
  root.dataset.stamp = stamp;
  if (!document.getElementById("fl-font")) {         // fonts register on the page only
    const l = document.createElement("link");
    l.id = "fl-font"; l.rel = "stylesheet"; l.href = FONT; document.head.append(l);
  }
  const M = data.matches, id = m => m.home.name + m.away.name;
  // Coming back to Home keeps the match you were on and skips the intro.
  const kept = M.findIndex(m => id(m) === window.__flMatch);
  let cur = Math.max(0, kept);
  const $ = q => root.querySelector(q);

  const side = (t, s) => `<div class="half ${s}" style="background:${esc(t.colour)}">${img(t.badge, "", "wm")}</div>`;
  const bets = m => m.bets.length
    ? m.bets.map(b => `${esc(b.line)} <b>${esc(b.stake)}</b> on the ${esc(b.on)} at ${esc(b.odds)}`).join("<br>")
    : "No bet on this one";

  function draw(move) {
    const m = M[cur];
    window.__flMatch = id(m);
    $(".stage").innerHTML = `<div class="poster ${move ? "go" : ""}">${side(m.home, "h")}${side(m.away, "a")}
      ${img(m.home.face, m.home.player, "ply h")}${img(m.away.face, m.away.player, "ply a")}
      <div class="mid"><div class="q">${esc(m.when)}</div><div class="big">${m.ours}</div>
      <div class="q">draws in 100 games${m.bookies === null ? "" : `<br>Bookies say ${m.bookies}`}</div></div>
      <div class="nm h">${img(m.home.badge, "")}<span>${esc(m.home.name)}</span></div>
      <div class="nm a">${img(m.away.badge, "")}<span>${esc(m.away.name)}</span></div>
      ${M.length > 1 ? `<button class="nav p" aria-label="Previous match">&#8592;</button><button class="nav n" aria-label="Next match">&#8594;</button>` : ""}</div>
      <div class="act"><span class="bet">${bets(m)}</span><button class="cta why">See why</button></div>`;
    root.querySelectorAll(".stage img").forEach(i => i.onerror = () => i.remove());
    root.querySelectorAll(".mini").forEach((b, i) => b.setAttribute("aria-pressed", i === cur));
    const b = root.querySelectorAll(".mini")[cur], strip = $(".minis");
    strip.scrollTo({ left: b.offsetLeft - strip.offsetLeft - (strip.clientWidth - b.clientWidth) / 2, behavior: move ? "smooth" : "auto" });
  }
  const step = d => { cur = (cur + d + M.length) % M.length; draw(true); };

  function why() {
    const m = M[cur], k = m.bookies, lo = k === null ? 0 : Math.min(k, m.ours), hi = Math.max(k ?? 0, m.ours);
    const kind = j => j < lo ? "both" : j < hi ? (m.ours > (k ?? 0) ? "us" : "them") : "";
    const dots = [...Array(100).keys()].map(j => `<i class="${kind(j)}" style="animation-delay:${j < lo ? j * 8 : 320 + (j - lo) * 45}ms"></i>`);
    $("dialog").innerHTML = `<h2>${esc(m.home.name)} v ${esc(m.away.name)}</h2><p>If they played 100 times</p>
      <div class="dots" aria-hidden="true">${dots.join("")}</div>
      <div class="key">${k === null ? "" : `Bookies expect ${k} draws. `}<em>We expect ${m.ours}.</em><p>${bets(m)}</p></div>
      <button class="cta back">Back</button>`;
    $("dialog").showModal();
  }

  root.innerHTML = `<div class="stage"></div><div class="minis">${M.map((m, i) =>
    `<button class="mini" data-i="${i}" aria-label="${esc(m.home.name)} v ${esc(m.away.name)}${m.bets.length ? ", bet placed" : ""}">
     ${img(m.home.badge, "")}${img(m.away.badge, "")}${m.bets.length ? '<span class="tick">BET</span>' : ""}</button>`).join("")}</div><dialog></dialog>`;
  root.onclick = e => {
    if (e.target === $("dialog")) return $("dialog").close();
    const b = e.target.closest("button");
    if (!b) return;
    if (b.matches(".nav")) step(b.matches(".n") ? 1 : -1);
    else if (b.matches(".mini")) { cur = +b.dataset.i; draw(true); }
    else if (b.matches(".why")) why();
    else if (b.matches(".back")) $("dialog").close();
  };
  let x0 = null;
  root.onpointerdown = e => { x0 = e.target.closest(".poster") && !e.target.closest("button") ? e.clientX : null; };
  root.onpointerup = e => { if (x0 !== null && Math.abs(e.clientX - x0) > 45 && M.length > 1) step(e.clientX < x0 ? 1 : -1); x0 = null; };
  root.ondragstart = e => e.preventDefault();
  draw(kept < 0);
}
"""

_poster = st.components.v2.component("fpred_floodlights", html='<div class="fl"></div>', css=CSS, js=JS)


def render(state: dict, lines: list[tuple[str, dict]], badges: dict) -> bool:
    """Draw the posters. False when there is nothing to show."""
    ms = matches(state, lines, badges, load_faces())
    if ms:
        _poster(data={"matches": ms}, key="floodlights")
    return bool(ms)
