"""Stickers: the season album for Main and Mock Two.

Every draw bet that landed this season is a sticker. The draw bets that lost are
counted plainly next to it, so the album never flatters the record. Read-only:
it draws what the portfolio dicts hold and never places, settles or saves.
"""
from __future__ import annotations

import datetime as dt

import streamlit as st

from floodlights import dark_badge, pair_colours
from tickets import gbp, short, signed


def _day(d) -> dt.date:
    return dt.date.fromisoformat(str(d)[:10])


def _when(d) -> str:
    day = _day(d)
    return day.strftime("%a ") + str(day.day) + day.strftime(" %b")


def _side(team: str, colour: str, badges: dict, faces: dict) -> dict:
    f = faces.get(team) or {}
    return {"name": team, "code": short(team), "colour": colour, "badge": dark_badge(badges.get(team, "")),
            "face": f.get("photo", ""), "player": f.get("name", "")}


def album(name: str, p: dict, other: tuple[str, dict] | None, badges: dict, faces: dict,
          scores: dict | None = None) -> dict:
    """One portfolio's album, worked out from its dict."""
    scores = scores or {}
    draws = sorted((b for b in p.get("bets", []) if b.get("market") == "D" and b.get("status") in ("won", "lost")),
                   key=lambda b: (str(b["date"])[:10], str(b.get("settled_at") or "")))
    others = {(o.get("home"), o.get("away"), str(o.get("date"))[:10])
              for o in (other[1].get("bets", []) if other else []) if o.get("market") == "D" and o.get("status") == "won"}
    stickers, months = [], []
    for b in draws:
        m = _day(b["date"]).strftime("%B %Y")
        if not months or months[-1]["name"] != m:
            months.append({"name": m, "stuck": 0, "missed": 0, "profit": 0.0, "ids": []})
        months[-1]["profit"] += b["profit"] or 0
        if b["status"] != "won":
            months[-1]["missed"] += 1
            continue
        ch, ca = pair_colours(b["home"], b["away"])
        day = str(b["date"])[:10]
        s = {"id": b["id"], "home": _side(b["home"], ch, badges, faces), "away": _side(b["away"], ca, badges, faces),
             "score": scores.get((day, b["home"], b["away"]), "X"), "when": _when(b["date"]),
             "odds": f"{b['odds']:.2f}", "stake": gbp(b["stake"]), "profit": signed(b["profit"] or 0),
             "won": round(b["profit"] or 0, 2), "ours": round(b["model_prob"] * 100), "bookies": round(100 / b["odds"]),
             "twin": other[0] if other and (b["home"], b["away"], day) in others else None}
        stickers.append(s)
        months[-1]["stuck"] += 1
        months[-1]["ids"].append(s["id"])
    for m in months:
        m["profit"] = signed(m["profit"])
    lost = sum(b["status"] == "lost" for b in draws)
    best = max(stickers, key=lambda s: s["won"])["id"] if stickers else None
    return {"name": name, "stickers": stickers, "months": list(reversed(months)), "best": best,
            "stuck": len(stickers), "missed": lost, "tried": len(draws),
            "expected": round(sum(1 / b["odds"] for b in draws)),
            "net": signed(sum(b["profit"] or 0 for b in draws))}


def view(lines: list[tuple[str, dict]], badges: dict, faces: dict, scores: dict | None = None) -> list[dict]:
    return [album(name, p, lines[1 - i] if len(lines) == 2 else None, badges, faces, scores)
            for i, (name, p) in enumerate(lines)]


CSS = """
*{box-sizing:border-box;margin:0}
.alb{border-radius:22px;overflow:hidden;background:#fff;color:#141a3a;font:500 16px/1.4 Inter,system-ui,sans-serif}
button{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer}
button:focus-visible{outline:3px solid #ffd600;outline-offset:3px}
.lil,h1,h2,.sw button,.ring,.cap b,.mon b,.big b{font-family:"Lilita One","Arial Rounded MT Bold",sans-serif;font-weight:400}
.head{background:#1626b8;color:#fff;padding:20px 26px 84px}
.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.sw{display:flex;background:#00000033;border-radius:12px;padding:4px;margin-right:auto}.sp{margin-right:auto}
.sw button{min-height:42px;padding:0 18px;border-radius:9px;border:2px solid transparent;font-size:21px}
.sw button[aria-pressed=true]{border-color:#ffd600;color:#ffd600}
.rp{min-height:42px;padding:0 14px;border-radius:10px;border:2px solid #ffffffb0;font-weight:600;font-size:16px}
h1{font-size:56px;line-height:1;margin-top:20px}
.lead{font-size:19px;margin-top:10px}.lead b{color:#ffd600;font-weight:600}
.body{padding:0 26px 34px}
.hero{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:24px;align-items:end;margin-top:-58px}
.big{display:flex;flex-direction:column;gap:8px;padding-bottom:6px}.big .k{font-weight:600;font-size:15px;letter-spacing:.06em;text-transform:uppercase}
.big b{font-size:44px;line-height:1}.big .c{font-size:16px;color:#353a5c}
.sk{display:block;width:100%;background:#fff;padding:10px;border-radius:16px;box-shadow:0 12px 26px #141a3a40;text-align:left;transition:transform .2s ease-out}
.sk:hover{transform:rotate(-2deg) translateY(-6px)}
.pic{position:relative;display:flex;height:150px;border-radius:10px;overflow:hidden}
.pic i{flex:1;position:relative;overflow:hidden;display:grid;place-items:center;padding-bottom:40px}
.pic i>img.bd{width:62%;max-width:84px;object-fit:contain}
.pic i>img.ph{position:absolute;bottom:0;left:50%;height:88%;transform:translateX(-50%)}
.ring{position:absolute;left:50%;bottom:8px;transform:translateX(-50%);background:#ffd600;color:#141a3a;border-radius:50%;width:66px;height:66px;display:grid;place-content:center;font-size:25px;line-height:1;box-shadow:0 3px 10px #0005}
.cap{display:flex;flex-direction:column;gap:2px;padding:9px 4px 2px}.cap b{font-size:19px;line-height:1.1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.cap span{font-size:14px;color:#353a5c}.cap i{font-style:normal;white-space:nowrap}
.hero .pic{height:300px}.hero .pic i{padding-bottom:0}.hero .ring{width:100px;height:100px;font-size:38px;top:16px;bottom:auto}
.hero .pic i>img.bd{position:absolute;top:14px;width:62px}.hero .cap b{font-size:26px}.hero .cap span{font-size:17px}
h2{font-size:32px;margin:40px 0 4px}
.mon{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:4px 16px;margin:28px 0 14px;padding-bottom:8px;border-bottom:3px solid #1626b8}
.mon b{font-size:24px}.mon span{font-size:16px;color:#353a5c}
.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:18px}
.none{font-size:19px;margin-top:20px}
dialog{margin:auto;border:0;border-radius:22px;width:min(560px,94vw);padding:26px;color:#141a3a;background:#fff;text-align:center}
dialog::backdrop{background:#0b0f2bcc}dialog h2{margin:0 0 4px;font-size:34px}dialog .sk{box-shadow:none;margin:14px 0;padding:0}dialog .sk:hover{transform:none}dialog .pic{height:280px}
dialog .pic i{padding-bottom:0}dialog .ring{width:96px;height:96px;font-size:36px;top:14px;bottom:auto}dialog .pic i>img.bd{position:absolute;top:12px;width:58px}
.facts{font-size:18px;line-height:1.55}.facts em{font-style:normal;color:#1626b8;font-weight:600}.fine{font-size:15px;color:#353a5c;margin-top:8px}
.cta{display:inline-flex;align-items:center;min-height:50px;margin-top:18px;padding:0 26px;border-radius:12px;background:#ffd600;color:#141a3a;font:400 22px "Lilita One",sans-serif;transition:transform .15s ease-out}
.cta:hover{transform:translateY(-3px)}.cta:active{transform:scale(.97)}
@keyframes stick{from{opacity:0;transform:translateY(-30px) rotate(9deg) scale(1.12)}}
@keyframes pop{from{opacity:0;transform:scale(.6)}}
.play .sk{animation:stick .36s cubic-bezier(.2,.9,.3,1.1) both}
.play .big{animation:pop .3s .15s ease-out both}
dialog[open]{animation:pop .24s ease-out}
@media(max-width:700px){.alb{border-radius:16px}.head{padding:16px 14px 70px}.body{padding:0 14px 28px}.sw button{padding:0 11px;font-size:19px}.rl{display:none}
 h1{font-size:40px}.hero{grid-template-columns:1fr;margin-top:-50px}.hero .pic{height:240px}.grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
 .pic{height:124px}.pic i{padding-bottom:36px}.pic i>img.bd{max-width:46px}.ring{width:50px;height:50px;font-size:20px;bottom:6px}.cap b{font-size:17px}dialog .pic{height:220px}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
"""

JS = r"""
const FONT = "https://fonts.googleapis.com/css2?family=Lilita+One&display=swap";
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const img = (u, alt, cls) => u ? `<img class="${cls}" src="${esc(u)}" alt="${esc(alt)}">` : "";

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".alb");
  if (!root) return;
  const stamp = JSON.stringify(data.lines);
  if (root.dataset.stamp === stamp) return;            // same data: leave it alone
  const first = !root.dataset.stamp;
  root.dataset.stamp = stamp;
  if (!document.getElementById("alb-font")) {
    const l = document.createElement("link");
    l.id = "alb-font"; l.rel = "stylesheet"; l.href = FONT; document.head.append(l);
  }
  const L = data.lines, ONE = L.length === 1, $ = q => root.querySelector(q);   // one line: no switch, no names
  let cur = Math.max(0, L.findIndex(x => x.name === window.__albLine));

  // faces only on the big stickers: many small photos would be slow and repetitive
  const half = (t, big) => `<i style="background:${esc(t.colour)}">${big ? img(t.face, t.player, "ph") : ""}${img(t.badge, t.name, "bd")}</i>`;
  const sticker = (s, big, i) => `<button class="sk" data-id="${esc(s.id)}" style="animation-delay:${Math.min(i || 0, 14) * 40}ms"
      aria-label="${esc(s.home.name)} ${esc(s.score)} ${esc(s.away.name)}, ${esc(s.when)}, won ${esc(s.profit)}. Open details">
      <span class="pic">${half(s.home, big)}${half(s.away, big)}<span class="ring">${esc(s.score)}</span></span>
      <span class="cap"><b>${esc(big ? s.home.name + " v " + s.away.name : s.home.code + " v " + s.away.code)}</b><span>${esc(s.when)} · <i>${esc(s.profit)}</i></span></span></button>`;

  function draw(move) {
    const A = L[cur], byId = Object.fromEntries(A.stickers.map(s => [s.id, s]));
    window.__albLine = A.name;
    let k = 0;
    const best = A.best ? byId[A.best] : null;
    root.innerHTML = `<div class="head"><div class="bar">${ONE ? "<span class=\"sp\"></span>" : `<div class="sw" role="group" aria-label="Portfolio">${L.map((x, i) =>
        `<button data-l="${i}" aria-pressed="${i === cur}">${esc(x.name)}</button>`).join("")}</div>`}
        <button class="rp" aria-label="Replay the animations">&#8635; <span class="rl">Replay</span></button></div>
        <h1>${ONE ? "My album" : esc(A.name) + "'s album"}</h1>
        <p class="lead"><b>${A.stuck}</b> draws collected this season. <b>${A.missed}</b> draw bets missed.</p></div>
      <div class="body">
      ${best ? `<div class="hero">${sticker(best, true, 0)}
        <div class="big"><span class="k">Draw bets landed</span><b>${A.stuck} of ${A.tried}</b>
          <span class="c">Our prices implied about ${A.expected}.</span>
          <span class="k" style="margin-top:12px">Net on draw bets</span><b>${esc(A.net)}</b>
          <span class="c">Every draw bet, landed or missed.</span></div></div>`
        : `<p class="none">No draws collected yet this season. ${A.missed} draw bets missed.</p>`}
      ${A.months.map(m => `<div class="mon"><b>${esc(m.name)}</b><span>${m.stuck} collected, ${m.missed} missed, ${esc(m.profit)}</span></div>
        ${m.ids.length ? `<div class="grid">${m.ids.slice().reverse().map(id => sticker(byId[id], false, k++)).join("")}</div>` : ""}`).join("")}
      </div><dialog></dialog>`;
    root.querySelectorAll("img").forEach(i => i.onerror = () => i.remove());
    if (move) play();
  }
  function play() { const b = $(".body"); b.classList.remove("play"); void b.offsetWidth; b.classList.add("play"); }

  function detail(id) {
    const s = L[cur].stickers.find(x => x.id === id);
    if (!s) return;
    $("dialog").innerHTML = `<h2>${esc(s.home.name)} ${esc(s.score)} ${esc(s.away.name)}</h2><div class="fine">${esc(s.when)}</div>
      ${sticker(s, true, 0).replace("<button", "<div").replace(/<\/button>$/, "</div>")}
      <div class="facts">Draw at ${esc(s.odds)}, ${esc(s.stake)} staked, <em>won ${esc(s.profit)}</em>.<br>
      We said ${s.ours} in 100. Our price implied ${s.bookies}.</div>
      ${s.twin ? `<p class="fine">${esc(s.twin)} collected this one too.</p>` : ""}
      <button class="cta back">Back</button>`;
    $("dialog").showModal();
  }

  root.onclick = e => {
    const d = $("dialog");
    if (e.target === d) return d.close();
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.l !== undefined) { if (+b.dataset.l !== cur) { cur = +b.dataset.l; draw(true); } }
    else if (b.matches(".rp")) play();
    else if (b.matches(".back")) d.close();
    else if (b.dataset.id && !b.closest("dialog")) detail(b.dataset.id);
  };
  draw(first);
}
"""

_album = st.components.v2.component("fpred_stickers", html='<div class="alb"></div>', css=CSS, js=JS)


def render(lines: list[tuple[str, dict]], badges: dict, faces: dict, scores: dict | None = None) -> None:
    """Draw the album. faces: floodlights.load_faces(); scores: tickets.scores_from_results(df)."""
    _album(data={"lines": view(lines, badges, faces, scores)}, key="stickers")
