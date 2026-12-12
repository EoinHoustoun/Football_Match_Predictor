"""Tickets: the bets page for Main and Mock Two.

Open bets are tickets with a tear-off stub, settled bets are stubs stamped WON or
LOST, and the season sits behind a tap. Read-only: it draws what the portfolio
dicts already hold and never places, settles or saves anything.
"""
from __future__ import annotations

import datetime as dt

import streamlit as st

SHORT = {"Arsenal": "ARS", "Aston Villa": "AVL", "Bournemouth": "BOU", "Brentford": "BRE",
         "Brighton": "BHA", "Burnley": "BUR", "Chelsea": "CHE", "Coventry": "COV",
         "Crystal Palace": "CRY", "Everton": "EVE", "Fulham": "FUL", "Hull": "HUL",
         "Ipswich": "IPS", "Leeds": "LEE", "Leicester": "LEI", "Liverpool": "LIV",
         "Man City": "MCI", "Man United": "MUN", "Newcastle": "NEW", "Nott'm Forest": "NFO",
         "Southampton": "SOU", "Sunderland": "SUN", "Tottenham": "TOT", "West Ham": "WHU",
         "Wolves": "WOL"}
MARKET = {"D": ("DRAW", "draws", "A draw"), "under25": ("UNDER 2.5", "games under 2.5 goals", "Under 2.5 goals")}
SHOWN = ("pending", "won", "lost")


def short(team: str) -> str:
    return SHORT.get(team, team[:3].upper())


def gbp(x: float, dp: int = 2) -> str:
    return f"£{x:,.{dp}f}"


def signed(x: float) -> str:
    return ("+" if x >= 0 else "-") + gbp(abs(x))


def _day(d: str) -> dt.date:
    return dt.date.fromisoformat(str(d)[:10])


def day_label(d: str, today: dt.date) -> str:
    day = _day(d)
    base = day.strftime("%a ") + str(day.day) + day.strftime(" %b")
    return {0: "Today, ", 1: "Tomorrow, "}.get((day - today).days, "") + base


def scores_from_results(df) -> dict:
    """{(iso date, home, away): "1-1"} from a football-data frame (Date, HomeTeam, AwayTeam, FTHG, FTAG)."""
    import pandas as pd
    out = {}
    if df is None or not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(df.columns):
        return out
    for d, h, a, hg, ag in df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].itertuples(index=False):
        if pd.notna(hg) and pd.notna(ag) and pd.notna(d):
            out[(pd.Timestamp(d).date().isoformat(), h, a)] = f"{int(hg)}-{int(ag)}"
    return out


def _ticket(b: dict, badges: dict, today: dt.date, twin: tuple[str, dict] | None) -> dict:
    word, noun, pays = MARKET.get(b["market"], (str(b["market"]).upper(), "wins", "A win"))
    return {"id": b["id"], "home": b["home"], "away": b["away"], "hb": badges.get(b["home"], ""),
            "ab": badges.get(b["away"], ""), "day": day_label(b["date"], today), "date": str(b["date"])[:10],
            "market": word, "noun": noun, "pays_on": pays, "odds": f"{b['odds']:.2f}",
            "stake": gbp(b["stake"]), "stake0": gbp(b["stake"], 0), "pays": gbp(b["stake"] * b["odds"]),
            "ours": round(b["model_prob"] * 100), "bookies": round(100 / b["odds"]),
            "sized": round(b["v2_size_prob"] * 100) if b.get("v2_size_prob") else None,
            "twin": {"line": twin[0], "stake": gbp(twin[1]["stake"])} if twin else None}


def _stub(b: dict, badges: dict, scores: dict) -> dict:
    word = MARKET.get(b["market"], (str(b["market"]).upper(),))[0]
    return {"home": b["home"], "away": b["away"], "hb": badges.get(b["home"], ""), "ab": badges.get(b["away"], ""),
            "codes": f"{short(b['home'])} v {short(b['away'])}", "price": f"{word} at {b['odds']:.2f}",
            "score": scores.get((str(b["date"])[:10], b["home"], b["away"]), "v"),
            "won": b["status"] == "won", "profit": signed(b["profit"] or 0)}


def line_view(name: str, p: dict, other: tuple[str, dict] | None, badges: dict,
              scores: dict | None = None, today: dt.date | None = None) -> dict:
    """Everything one portfolio's page shows, worked out from its dict."""
    today, scores = today or dt.date.today(), scores or {}
    bets = [b for b in p.get("bets", []) if b.get("status") in SHOWN]
    open_ = sorted((b for b in bets if b["status"] == "pending"), key=lambda b: (str(b["date"])[:10], -b["stake"]))
    done = sorted((b for b in bets if b["status"] != "pending"),
                  key=lambda b: (str(b["date"])[:10], str(b.get("settled_at") or "")))
    start = float(p.get("initial_bankroll", 0))
    profit = sum(b["profit"] or 0 for b in done)
    staked = sum(b["stake"] for b in done)
    at_risk = sum(b["stake"] for b in open_)
    bank = start + profit

    def twin(b):
        if not other:
            return None
        hit = next((o for o in other[1].get("bets", []) if o.get("status") == "pending" and o.get("home") == b["home"]
                    and o.get("away") == b["away"] and o.get("market") == b["market"]
                    and str(o.get("date"))[:10] == str(b["date"])[:10]), None)
        return (other[0], hit) if hit else None

    days = []
    for b in open_:
        if not days or days[-1]["date"] != str(b["date"])[:10]:
            days.append({"date": str(b["date"])[:10], "label": day_label(b["date"], today), "tickets": []})
        days[-1]["tickets"].append(_ticket(b, badges, today, twin(b)))

    last = _day(done[-1]["date"]) if done else None
    recent = [_stub(b, badges, scores) for b in reversed(done) if last and (last - _day(b["date"])).days <= 4]   # same rule as the Last Matchday page
    months: list[dict] = []
    for b in reversed(done):
        m = _day(b["date"]).strftime("%B %Y")
        if not months or months[-1]["name"] != m:
            months.append({"name": m, "bets": [], "won": 0, "profit": 0.0})
        months[-1]["bets"].append(_stub(b, badges, scores))
        months[-1]["won"] += b["status"] == "won"
        months[-1]["profit"] += b["profit"] or 0
    for m in months:
        m["profit"] = signed(m["profit"])

    pts, run = [round(start, 2)], start
    for b in done:
        run += b["profit"] or 0
        pts.append(round(run, 2))
    priced = [b for b in done if b.get("closing_odds")]
    all_draws = all(b["market"] == "D" for b in open_)
    return {
        "name": name, "count": len(open_), "noun": "draws" if all_draws else "bets", "days": days,
        "at_risk": gbp(at_risk), "at_risk0": gbp(at_risk, 0),
        "share": round(at_risk / bank * 100) if bank > 0 else 0, "ndays": len(days),
        "bank": round(bank, 2), "start": round(start, 2), "start_s": gbp(start),
        "profit": round(profit, 2), "staked0": gbp(staked, 0),
        "yield": (f"{profit / staked * 100:+.1f}%" if staked else "0.0%"),
        "won": sum(b["status"] == "won" for b in done), "settled": len(done),
        "expected": round(sum(1 / b["odds"] for b in done)),
        "recent": recent, "months": months,
        "season": {"pts": pts, "beat": sum(b["odds"] > b["closing_odds"] for b in priced), "priced": len(priced),
                   "change": signed(profit), "now0": gbp(bank, 0), "start0": gbp(start, 0)},
    }


def view(lines: list[tuple[str, dict]], badges: dict, scores: dict | None = None,
         today: dt.date | None = None) -> list[dict]:
    out = []
    for i, (name, p) in enumerate(lines):
        other = lines[1 - i] if len(lines) == 2 else None
        out.append(line_view(name, p, other, badges, scores, today))
    return out


CSS = """
*{box-sizing:border-box;margin:0}
.tkp{position:relative;overflow:hidden;border-radius:22px;padding:22px 26px 34px;font:500 16px/1.4 Inter,system-ui,sans-serif;color:#fff;
 background:repeating-linear-gradient(90deg,#044424 0 120px,#033b1f 120px 240px)}
.tkp::before{content:"";position:absolute;left:50%;top:-250px;width:640px;height:640px;margin-left:-320px;border:4px solid #ffffff40;border-radius:50%;pointer-events:none}
.tkp>*{position:relative}
button{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer}
button:focus-visible{outline:3px solid #ffd600;outline-offset:3px}
.cd,h1,h2,.day,.sw button,.st,.pt b,.more,.stub .row,.stamp,.cell .v,.mon,.duo b{font-family:"Barlow Condensed","Arial Narrow",sans-serif;font-weight:600}
.mono{font:400 14px "Space Mono",ui-monospace,monospace}
.bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.sw{display:flex;background:#00000040;border-radius:12px;padding:4px;margin-right:auto}.sp{margin-right:auto}
.sw button{min-height:42px;padding:0 18px;border-radius:9px;border:2px solid transparent;font-size:21px}
.sw button[aria-pressed=true]{border-color:#ffd600;color:#ffd600}
.rp{min-height:42px;padding:0 14px;border-radius:10px;border:2px solid #ffffffa0;font-weight:600;font-size:16px}
h1{font-size:60px;line-height:1;margin-top:22px}h2{font-size:34px;line-height:1.1;margin:46px 0 16px}
.lead{font-size:19px;margin-top:10px}.lead b{color:#ffd600;font-weight:600}
.day{font-size:24px;margin:28px 0 4px;color:#ffd600}
.tks{display:grid;grid-template-columns:repeat(3,1fr);gap:26px;margin-top:12px}
.tk{color:#16181d;text-align:center;filter:drop-shadow(0 14px 16px #0006);transition:transform .2s ease-out}
.tk:hover{transform:translateY(-8px)}.tk:nth-child(3n+1){rotate:-1.6deg}.tk:nth-child(3n){rotate:1.6deg}
.pt{display:block;background:#fffaf0;padding:18px 18px 16px;border-radius:16px 16px 0 0;
 -webkit-mask:radial-gradient(circle 13px at 0 100%,#0000 98%,#000) left/51% 100% no-repeat,radial-gradient(circle 13px at 100% 100%,#0000 98%,#000) right/51% 100% no-repeat;
 mask:radial-gradient(circle 13px at 0 100%,#0000 98%,#000) left/51% 100% no-repeat,radial-gradient(circle 13px at 100% 100%,#0000 98%,#000) right/51% 100% no-repeat}
.bdg{display:flex;justify-content:center;align-items:center;gap:18px;margin:4px 0 12px}.bdg img{width:84px;height:84px;object-fit:contain}.bdg i{font:600 22px "Barlow Condensed",sans-serif;font-style:normal;color:#353a46}
.pt b{display:block;font-size:30px;line-height:1.05}
.ch{display:inline-block;margin-top:12px;padding:4px 10px;border-radius:8px;background:#16181d;color:#fff;font-size:14px}.ch em{font-style:normal;color:#ffd600;font-weight:600}
.st{display:flex;justify-content:space-between;align-items:center;background:#ffd600;padding:15px 20px;border-top:3px dotted #16181d;border-radius:0 0 16px 16px;font-size:26px;transition:transform .28s ease-out;
 -webkit-mask:radial-gradient(circle 13px at 0 0,#0000 98%,#000) left/51% 100% no-repeat,radial-gradient(circle 13px at 100% 0,#0000 98%,#000) right/51% 100% no-repeat;
 mask:radial-gradient(circle 13px at 0 0,#0000 98%,#000) left/51% 100% no-repeat,radial-gradient(circle 13px at 100% 0,#0000 98%,#000) right/51% 100% no-repeat}
.tk:hover .st{transform:translateY(5px) rotate(1deg)}.tk.torn .st{transform:translateY(34px) rotate(6deg)}
.board{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;background:#000;border:4px solid #000;border-radius:18px;overflow:hidden;margin-top:46px}
.cell{background:#0d1430;padding:18px 20px}.cell .k{font-weight:600;font-size:15px;letter-spacing:.06em;text-transform:uppercase}
.cell .v{font-size:54px;line-height:1;color:#ffd600;margin:8px 0 6px;font-variant-numeric:tabular-nums}.cell .v.neg{color:#ff9aa8}.cell .c{font-size:15px;color:#e6e9f2}
.more{display:inline-flex;align-items:center;min-height:52px;margin-top:20px;padding:0 26px;border-radius:12px;background:#ffd600;color:#16181d;font-size:23px;transition:transform .15s ease-out}
.more:hover{transform:translateY(-3px)}.more:active{transform:scale(.97)}.more.ghost{background:none;color:#fff;border:2px solid #fff}
.stubs{display:flex;gap:18px;flex-wrap:wrap}
.stub{position:relative;background:#fffaf0;color:#16181d;border-radius:12px;padding:14px 18px 12px;min-width:200px}
.stub .row{display:flex;gap:10px;align-items:center;font-size:30px}.stub img{width:44px;height:44px;object-fit:contain}
.stub .mono{font-size:13px;color:#353a46;display:block;margin-top:4px}
.stamp{position:absolute;right:-10px;top:-16px;border:3px solid;background:#fffaf0;padding:0 9px;border-radius:6px;font-size:19px;rotate:-7deg}
.stamp.w{color:#075a2c}.stamp.l{color:#9e0e26}
.all .stub{min-width:0;padding:10px 12px 8px}.all .stub .row{font-size:22px;gap:6px}.all .stub img{width:30px;height:30px}.all .stamp{font-size:15px;top:-12px;right:-6px}
.mon{font-size:22px;margin:26px 0 14px;color:#ffd600}
.none{font-size:19px;margin-top:18px}
dialog{margin:auto;border:0;border-radius:22px;width:min(640px,94vw);padding:28px;color:#fff;background:#0d1430;text-align:center}
dialog::backdrop{background:#000b}dialog h2{margin:0 0 4px;font-size:40px}
.dots{display:grid;grid-template-columns:repeat(20,1fr);gap:6px;margin:20px 0}.dots i{aspect-ratio:1;border-radius:50%;background:#3a4677}.dots .m{background:#fff}.dots .x{background:#ffd600}
.key{font-size:19px;font-weight:500;line-height:1.5}.key em{font-style:normal;color:#ffd600;font-weight:600}
.fine{margin-top:12px;font-size:16px;color:#e6e9f2}.fine b{font-weight:600}
.chart{width:100%;height:auto;margin:16px 0 4px}.chart text{fill:#e6e9f2;font:500 14px Inter,sans-serif}
.duo{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:14px}.duo div{background:#ffffff14;border-radius:14px;padding:14px}.duo b{display:block;font-size:40px;line-height:1;color:#ffd600}
@keyframes deal{from{opacity:0;transform:translateY(120px) rotate(8deg)}}
@keyframes stampIn{from{opacity:0;transform:scale(2.1) rotate(-10deg)}}
@keyframes pop{from{opacity:0;transform:scale(.5)}}
@keyframes rise{from{opacity:0;transform:translateY(18px)}}
@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
.play .tk{animation:deal .4s cubic-bezier(.2,.9,.3,1.1) both}
.play .board{animation:rise .3s ease-out both}
.play .recent .stub{animation:rise .3s ease-out both}
.play .recent .stamp{animation:stampIn .24s ease-out both}
dialog[open]{animation:pop .24s ease-out}dialog .dots i.m,dialog .dots i.x{animation:pop .25s both}
.line{stroke-dasharray:1;animation:draw .9s ease-out both}
@media(max-width:700px){.tkp{padding:16px 14px 28px;border-radius:16px}.sw button{padding:0 11px;font-size:19px}.rl{display:none}
 h1{font-size:42px}h2{font-size:30px}.tks,.board{grid-template-columns:1fr}.tk{rotate:0deg!important}.cell .v{font-size:46px}
 .stub{min-width:0;flex:1 1 100%}.all .stub{flex:0 1 auto}.bdg img{width:70px;height:70px}.pt{padding:14px 14px 12px}.dots{gap:4px}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
"""

JS = r"""
const FONT = "https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600&family=Space+Mono&display=swap";
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const img = (u, alt, s) => u ? `<img src="${esc(u)}" alt="${esc(alt)}" width="${s}" height="${s}">` : "";
const money = x => (x < 0 ? "-" : "+") + "£" + Math.abs(x).toLocaleString("en-GB", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const gbp = x => "£" + x.toLocaleString("en-GB", {minimumFractionDigits: 2, maximumFractionDigits: 2});

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".tkp");
  if (!root) return;
  const stamp = JSON.stringify(data.lines);
  if (root.dataset.stamp === stamp) return;            // same data: leave it alone
  const first = !root.dataset.stamp;
  root.dataset.stamp = stamp;
  if (!document.getElementById("tk-font")) {
    const l = document.createElement("link");
    l.id = "tk-font"; l.rel = "stylesheet"; l.href = FONT; document.head.append(l);
  }
  const RM = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const L = data.lines, ONE = L.length === 1, $ = q => root.querySelector(q);   // one line: no switch, no names
  let cur = Math.max(0, L.findIndex(x => x.name === window.__tkLine)), showAll = false;

  const stub = (b, i, small) => `<div class="stub" style="animation-delay:${small ? 0 : 160 + i * 60}ms">
    <div class="row">${img(b.hb, b.home, small ? 30 : 44)}<span>${esc(b.score)}</span>${img(b.ab, b.away, small ? 30 : 44)}</div>
    <span class="mono">${esc(b.codes)} · ${esc(b.price)}</span>
    <span class="stamp ${b.won ? "w" : "l"}" style="animation-delay:${small ? 0 : 400 + i * 60}ms">${b.won ? "WON" : "LOST"} ${esc(b.profit)}</span></div>`;

  function draw(move) {
    const P = L[cur];
    window.__tkLine = P.name;
    let k = 0;
    const tickets = P.days.map(d => `<div class="day">${esc(d.label)}</div><div class="tks">${d.tickets.map(t =>
      `<button class="tk" data-id="${esc(t.id)}" style="animation-delay:${(k++) * 70}ms" aria-label="${esc(t.home)} v ${esc(t.away)}, ${esc(t.market.toLowerCase())} at ${esc(t.odds)}, stake ${esc(t.stake)}. Open details">
       <span class="pt"><span class="bdg">${img(t.hb, t.home, 84)}<i>v</i>${img(t.ab, t.away, 84)}</span><b>${esc(t.home)}<br>v ${esc(t.away)}</b>
       <span class="ch">We say <em>${t.ours}</em> in 100, our price implied ${t.bookies}</span></span>
       <span class="st"><span>${esc(t.market)} ${esc(t.odds)}</span><span>${esc(t.stake0)}</span></span></button>`).join("")}</div>`).join("");
    root.innerHTML = `<div class="bar">${ONE ? "<span class=\"sp\"></span>" : `<div class="sw" role="group" aria-label="Portfolio">${L.map((x, i) =>
        `<button data-l="${i}" aria-pressed="${i === cur}">${esc(x.name)}</button>`).join("")}</div>`}
      <button class="rp" aria-label="Replay the animations">&#8635; <span class="rl">Replay</span></button></div>
      <div class="body">
      <h1>${P.count} ${esc(P.noun)} to cheer for</h1>
      ${P.count ? `<p class="lead"><b>${esc(P.at_risk)}</b> on the line${ONE ? "" : " for " + esc(P.name)}, ${P.share}% of ${ONE ? "the" : "its"} bankroll, across ${P.ndays === 1 ? "one day" : P.ndays + " days"}.</p>${tickets}`
                : `<p class="none">No open bets right now. New ones appear here when the runner places them.</p>`}
      <div class="board" role="group" aria-label="${ONE ? "The" : esc(P.name)} season so far">
        <div class="cell"><div class="k">Bankroll incl. open bets</div><div class="v" data-n="${P.bank}" data-from="${P.start}">${gbp(P.bank)}</div>
          <div class="c">Started the season at ${esc(P.start_s)}. ${esc(P.at_risk0)} is out on bets now.</div></div>
        <div class="cell"><div class="k">Season profit</div><div class="v ${P.profit < 0 ? "neg" : ""}" data-n="${P.profit}" data-from="0" data-sgn>${money(P.profit)}</div>
          <div class="c">${esc(P.yield)} on ${esc(P.staked0)} staked</div></div>
        <div class="cell"><div class="k">Bets won</div><div class="v">${P.won} of ${P.settled}</div>
          <div class="c">Our prices implied about ${P.expected}</div></div></div>
      <button class="more season">See the season</button>
      ${P.recent.length ? `<h2>Latest results</h2><div class="stubs recent">${P.recent.map((b, i) => stub(b, i)).join("")}</div>
      <button class="more ghost all-t" aria-expanded="false">Show all ${P.settled} settled bets</button>
      <div class="all" hidden>${P.months.map(m => `<div class="mon">${esc(m.name)} · ${m.won} won of ${m.bets.length}, ${esc(m.profit)}</div>
        <div class="stubs">${m.bets.map(b => stub(b, 0, 1)).join("")}</div>`).join("")}</div>` : ""}
      </div><dialog></dialog>`;
    root.querySelectorAll("img").forEach(i => i.onerror = () => i.remove());
    if (move) play();
  }

  function play() {
    const b = $(".body");
    b.classList.remove("play"); void b.offsetWidth; b.classList.add("play");
    root.querySelectorAll(".cell .v[data-n]").forEach(el => {
      const to = +el.dataset.n, from = +el.dataset.from, f = "sgn" in el.dataset ? money : gbp;
      if (RM) { el.textContent = f(to); return; }
      const t0 = performance.now() + 250, dur = 400;
      const step = t => { const p = Math.min(1, Math.max(0, (t - t0) / dur)), e = 1 - Math.pow(1 - p, 3);
        el.textContent = f(from + (to - from) * e); if (p < 1) requestAnimationFrame(step); };
      requestAnimationFrame(step);
    });
  }

  function ticket(id) {
    const t = L[cur].days.flatMap(d => d.tickets).find(x => x.id === id);
    if (!t) return;
    const dots = [...Array(100).keys()].map(j => `<i class="${j < t.bookies ? "m" : j < t.ours ? "x" : ""}" style="animation-delay:${j < t.bookies ? j * 4 : 200 + (j - t.bookies) * 25}ms"></i>`);
    $("dialog").innerHTML = `<h2>${esc(t.home)} v ${esc(t.away)}</h2><div class="mono">${esc(t.day.toUpperCase())} · ${esc(t.market)} AT ${esc(t.odds)}</div>
      <p class="fine">If this match was played 100 times</p><div class="dots" aria-hidden="true">${dots.join("")}</div>
      <div class="key">Our price implied ${t.bookies} ${esc(t.noun)}. <em>We say ${t.ours}.</em></div>
      <p class="fine">That is 100 divided by the price we took, so it includes the bookies' margin.</p>
      ${t.sized === null ? "" : `<p class="fine">${esc(L[cur].name)} stakes as if it were ${t.sized}, about halfway back to the bookies, to stay careful.</p>`}
      <p class="fine"><b>${esc(t.stake)}</b> staked. ${esc(t.pays_on)} pays back <b>${esc(t.pays)}</b>.</p>
      ${t.twin ? `<p class="fine">${esc(t.twin.line)} also holds this bet, ${esc(t.twin.stake)}.</p>` : ""}
      <button class="more back">Back</button>`;
    $("dialog").showModal();
  }

  function season() {
    const P = L[cur], S = P.season, pts = S.pts, W = 600, H = 240, pad = 8;
    const lo = Math.min(...pts), hi = Math.max(...pts), n = Math.max(1, pts.length - 1);
    const x = i => pad + i * (W - 2 * pad) / n, y = v => H - pad - (v - lo) / ((hi - lo) || 1) * (H - 2 * pad);
    const path = pts.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join(" ");
    $("dialog").innerHTML = `<h2>${ONE ? "The season so far" : esc(P.name) + ": the season so far"}</h2><div class="fine">Bankroll after each of ${P.settled} settled bets</div>
      <svg class="chart" viewBox="0 0 ${W} ${H + 30}" role="img" aria-label="Bankroll from ${esc(S.start0)} to ${esc(S.now0)}">
       <line x1="${pad}" x2="${W - pad}" y1="${y(P.start)}" y2="${y(P.start)}" stroke="#e6e9f2" stroke-dasharray="5 6"/>
       <path class="line" d="${path}" pathLength="1" fill="none" stroke="#ffd600" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>
       <circle cx="${x(pts.length - 1)}" cy="${y(pts[pts.length - 1])}" r="7" fill="#ffd600"/>
       <text x="${pad}" y="${H + 24}">Start ${esc(S.start0)}</text><text x="${W - pad}" y="${H + 24}" text-anchor="end">Now ${esc(S.now0)}</text></svg>
      <div class="duo"><div><b>${esc(S.change)}</b>since the season began</div><div><b>${S.beat} of ${S.priced}</b>bets got a better price than the final one</div></div>
      <button class="more back">Back</button>`;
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
    else if (b.matches(".season")) season();
    else if (b.matches(".all-t")) { showAll = !showAll; $(".all").hidden = !showAll; b.setAttribute("aria-expanded", showAll);
      b.textContent = (showAll ? "Hide" : "Show") + ` all ${L[cur].settled} settled bets`; }
    else if (b.dataset.id) { if (RM) return ticket(b.dataset.id); b.classList.add("torn"); setTimeout(() => ticket(b.dataset.id), 220); }
  };
  if (!root.__closeBound) {                            // dialog "close" does not bubble: listen on the way down
    root.__closeBound = true;
    root.addEventListener("close", () => root.querySelectorAll(".torn").forEach(x => x.classList.remove("torn")), true);
  }
  draw(first);
}
"""

_page = st.components.v2.component("fpred_tickets", html='<div class="tkp"></div>', css=CSS, js=JS)


def render(lines: list[tuple[str, dict]], badges: dict, scores: dict | None = None) -> None:
    """Draw the Tickets page. scores: {(iso date, home, away): "1-1"}, see scores_from_results."""
    _page(data={"lines": view(lines, badges, scores)}, key="tickets")
