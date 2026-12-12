"""One big picture for the top of each page, in the Floodlights style.

Every function returns a single line of HTML built from numbers the page has
already worked out. The tables and charts stay on the page, behind a switch.
"""
from __future__ import annotations

from html import escape

from floodlights import COLOURS, DEFAULT, dark_badge, pair_colours

_GO = "cubic-bezier(.2,.8,.2,1)"

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&display=swap');
.sc, .sc * { box-sizing: border-box; }
.sc { color: #fff; margin: .4rem 0 1.4rem; }
.sc-h { font: 700 2.5rem/1.05 "Barlow Condensed","Arial Narrow",sans-serif; color: #fff; margin: 0 0 1rem; }
.sc-big { font: 700 7.5rem/.88 "Barlow Condensed","Arial Narrow",sans-serif; color: #ffd600; font-variant-numeric: tabular-nums; }
.sc-mid { font: 600 1.55rem/1.2 "Barlow Condensed","Arial Narrow",sans-serif; color: #fff; }
.sc img { object-fit: contain; }
@keyframes scUp { from { opacity: 0; transform: translateY(26px); } }
@keyframes scPop { from { opacity: 0; transform: scale(.7); } }
@keyframes scStamp { from { opacity: 0; transform: rotate(-9deg) scale(1.9); } }
@keyframes scRise { from { transform: scaleY(0); } }
/* walls of matches */
.sc-wall { display: grid; grid-template-columns: repeat(auto-fill, minmax(255px, 1fr)); gap: 18px; }
.sc-m { position: relative; height: 214px; border-radius: 18px; overflow: hidden; animation: scUp .36s GO both; }
.sc-m i { position: absolute; inset: 0; } .sc-m .l { clip-path: polygon(0 0,58.2% 0,42.2% 100%,0 100%); } .sc-m .r { clip-path: polygon(58% 0,100% 0,100% 100%,42% 100%); }
.sc-m::after { content: ""; position: absolute; inset: 0; background: linear-gradient(transparent 40%, #05070df2 88%); }
.sc-m > div { position: absolute; z-index: 1; }
.sc-m .b { top: 30px; width: 70px; height: 70px; } .sc-m .b img { width: 70px; height: 70px; }
.sc-m .b.h { left: 13px; } .sc-m .b.a { right: 13px; }
.sc-m .c { inset: 12px 0 auto; text-align: center; text-shadow: 0 2px 10px #000; pointer-events: none; }
.sc-m .c b { display: block; font: 700 3.5rem/1.05 "Barlow Condensed","Arial Narrow",sans-serif; color: #ffd600; margin-top: 14px; }
.sc-m .c.s b { color: #fff; font-size: 2.9rem; white-space: nowrap; word-spacing: -.12em; }
.sc-m .f { left: 12px; right: 12px; bottom: 10px; text-align: center; font: 600 1.15rem/1.2 "Barlow Condensed","Arial Narrow",sans-serif; }
.sc-m .f em { font-style: normal; color: #ffd600; }
.sc-st { z-index: 2; top: 10px; right: 8px; border: 3px solid; border-radius: 7px; background: #fffaf0; padding: 0 8px; font: 700 1.1rem/1.35 "Barlow Condensed","Arial Narrow",sans-serif; rotate: -7deg; animation: scStamp .26s .45s both; }
.sc-m > .sc-st { top: 104px; right: auto; left: 50%; translate: -50% 0; white-space: nowrap; }
.sc-won { color: #0a6b35; } .sc-lost { color: #b3122f; }
/* one poster */
.sc-p { position: relative; height: 430px; border-radius: 22px; overflow: hidden; }
.sc-p i { position: absolute; inset: 0; } .sc-p .l { clip-path: polygon(0 0,56.1% 0,44.1% 100%,0 100%); } .sc-p .r { clip-path: polygon(56% 0,100% 0,100% 100%,44% 100%); }
.sc-p::after { content: ""; position: absolute; inset: 0; background: linear-gradient(transparent 45%, #05070df0 96%); }
.sc-p .ply { position: absolute; bottom: 0; height: 350px; animation: scUp .4s GO both; } .sc-p .ply.h { left: 7%; } .sc-p .ply.a { right: 7%; }
.sc-p .mid { position: absolute; z-index: 1; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; text-shadow: 0 2px 12px #000; }
.sc-p .nm { position: absolute; z-index: 1; bottom: 18px; display: flex; gap: 12px; align-items: center; font: 700 2.3rem/1 "Barlow Condensed","Arial Narrow",sans-serif; text-transform: uppercase; max-width: 47%; }
.sc-p .nm img { width: 60px; height: 60px; } .sc-p .nm.h { left: 26px; } .sc-p .nm.a { right: 26px; flex-direction: row-reverse; text-align: right; }
.sc-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 12px; }
.sc-3 div { border-radius: 16px; padding: 12px; text-align: center; font: 600 1.3rem/1.15 "Barlow Condensed","Arial Narrow",sans-serif; }
.sc-3 b { display: block; font-size: 3rem; line-height: 1; font-weight: 700; }
/* podium */
.sc-pod { display: grid; grid-template-columns: repeat(3, minmax(0, 270px)); gap: 14px; justify-content: center; align-items: end; text-align: center; }
.sc-pod .stand { position: relative; } .sc-pod .face { display: block; height: 190px; margin: 0 auto; animation: scUp .4s .12s GO both; }
.sc-pod .box { border-radius: 16px 16px 0 0; padding: 14px 8px; transform-origin: bottom; animation: scRise .36s GO both; }
.sc-pod .box b { display: block; font: 700 3.3rem/1 "Barlow Condensed","Arial Narrow",sans-serif; color: #ffd600; } .sc-pod .box img { width: 48px; height: 48px; }
.sc-pod .p1 .box { height: 220px; } .sc-pod .p2 .box { height: 180px; } .sc-pod .p3 .box { height: 180px; }
/* club banner */
.sc-club { position: relative; min-height: 320px; border-radius: 22px; overflow: hidden; padding: 34px; display: flex; flex-direction: column; justify-content: flex-end; }
.sc-club .wm { position: absolute; right: 24%; top: -60px; width: 460px; opacity: .15; } .sc-club .ply { position: absolute; right: 4%; bottom: 0; height: 300px; animation: scUp .4s GO both; }
.sc-club h2, .sc-club .fm { position: relative; z-index: 1; } .sc-club h2 { font: 700 4.6rem/.95 "Barlow Condensed","Arial Narrow",sans-serif; color: #fff; text-transform: uppercase; padding: 0; margin: 0; }
.sc-fm { display: inline-grid; place-content: center; width: 40px; height: 40px; border-radius: 10px; margin: 14px 8px 0 0; font: 700 1.4rem/1 "Barlow Condensed","Arial Narrow",sans-serif; animation: scPop .25s both; }
.sc-W { background: #00e676; color: #06210f; } .sc-D { background: #ffd600; color: #1d1800; } .sc-L { background: #ffffff; color: #10121a; }
/* dots, lights, board */
.sc-band { border-radius: 22px; background: #1746c4; padding: 30px; } .sc-band.two { display: grid; grid-template-columns: 1fr 1fr; gap: 30px; align-items: center; }
.sc-dots { display: grid; grid-template-columns: repeat(20, 1fr); gap: 6px; } .sc-dots i { aspect-ratio: 1; border-radius: 50%; background: #0d2c86; }
.sc-dots .y { background: #ffd600; animation: scPop .22s both; } .sc-dots .o { background: none; border: 3px solid #fff; }
.sc-lights { display: grid; grid-template-columns: repeat(auto-fit, minmax(225px, 1fr)); gap: 16px; }
.sc-light { border-radius: 18px; padding: 20px; animation: scUp .36s GO both; } .sc-light b { display: block; font: 700 2.3rem/1 "Barlow Condensed","Arial Narrow",sans-serif; margin: 2px 0 8px; }
.sc-light.go { background: #0b6b3a; } .sc-light.hold { background: #ffd600; color: #1d1800; } .sc-light.stop { background: #b3122f; } .sc-light p { margin: 0; font-size: 1rem; color: inherit; line-height: 1.35; }
.sc-board { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); background: #0d1436; border-radius: 20px; padding: 6px; margin-top: 1rem; }
.sc-board > div { padding: 18px 22px; } .sc-board b { display: block; font: 700 3.1rem/1.05 "Barlow Condensed","Arial Narrow",sans-serif; color: #ffd600; font-variant-numeric: tabular-nums; } .sc-board span { font-size: 1rem; color: #fff; }
@media (max-width: 700px) {
  .sc-h { font-size: 2rem; } .sc-wall { grid-template-columns: 1fr; } .sc-p { height: 380px; } .sc-p .ply { height: 190px; bottom: 50px; } .sc-p .ply.h { left: -8px; } .sc-p .ply.a { right: -8px; }
  .sc-p .mid { justify-content: flex-start; padding-top: 16px; } .sc-big { font-size: 5rem; } .sc-mid { font-size: 1.25rem; } .sc-p .nm { font-size: 1.4rem; bottom: 10px; } .sc-p .nm img { width: 38px; height: 38px; } .sc-p .nm.h { left: 10px; } .sc-p .nm.a { right: 10px; }
  .sc-pod { gap: 6px; } .sc-pod .face { height: 112px; } .sc-pod .box b { font-size: 2.2rem; } .sc-pod .sc-mid { font-size: 1.05rem; }
  .sc-club { padding: 18px; min-height: 0; padding-top: 236px; } .sc-club::before { content: ""; position: absolute; inset: 120px 0 0; background: linear-gradient(transparent, #05070dcc 45%); z-index: 1; } .sc-club h2 { font-size: 3rem; } .sc-club .ply { height: 250px; top: 8px; bottom: auto; right: calc(50% - 125px); } .sc-band { padding: 20px; } .sc-band.two { grid-template-columns: 1fr; } .sc-dots { gap: 4px; }
  .sc-3 b { font-size: 2.2rem; } .sc-3 div { font-size: 1.05rem; padding: 10px 4px; } .sc-board { grid-template-columns: 1fr; } .sc-board > div { padding: 12px 18px; }
}
@media (prefers-reduced-motion: reduce) { .sc, .sc * { animation: none !important; } }
</style>""".replace("GO", _GO)


def _img(url: str, cls: str = "", alt: str = "") -> str:
    return f'<img class="{cls}" src="{escape(url)}" alt="{escape(alt)}">' if url else ""


def _badge(team: str, badges: dict, cls: str = "") -> str:
    return _img(dark_badge(badges.get(team, "")), cls)


def _face(team: str, faces: dict, cls: str) -> str:
    f = faces.get(team) or {}
    return _img(f.get("photo", ""), cls, f.get("name", ""))


def _wrap(body: str, title: str = "") -> str:
    head = f'<div class="sc-h">{escape(title)}</div>' if title else ""
    return f'<div class="sc">{head}{body}</div>'


def _halves(h: str, a: str) -> str:
    ch, ca = pair_colours(h, a)
    return f'<i class="l" style="background:{ch}"></i><i class="r" style="background:{ca}"></i>'


def _names(h: str, a: str) -> str:
    return f'{escape(h)} v {escape(a)}'


def match_wall(matches: list[dict], badges: dict, title: str) -> str:
    """Upcoming matches: our draws in 100 against the bookies'."""
    cards = []
    for i, m in enumerate(matches):
        h, a = m["home"]["name"], m["away"]["name"]
        book = "" if m["bookies"] is None else f'Bookies say {m["bookies"]}'
        bets = " and ".join(f'{escape(b["line"])} {escape(b["stake"])}' for b in m["bets"])
        cards.append(
            f'<div class="sc-m" style="animation-delay:{min(i, 8) * 35}ms">{_halves(h, a)}'
            f'<div class="b h">{_badge(h, badges)}</div><div class="b a">{_badge(a, badges)}</div>'
            f'<div class="c">{escape(m["when"])}<b>{m["ours"]}</b></div>'
            f'<div class="f">{_names(h, a)}<br>{book}{"<br><em>" + bets + "</em>" if bets else ""}</div></div>')
    return _wrap(f'<div class="sc-wall">{"".join(cards)}</div>', title)


def result_wall(records: list[dict], bets: list[dict], badges: dict, title: str) -> str:
    """Finished matches. A stamp only where we had money on it."""
    cards = []
    for i, r in enumerate(records):
        h, a = r["home"], r["away"]
        mine = [b for b in bets if (b["home"], b["away"], str(b["date"])[:10]) == (h, a, r["date"])]
        stamp, pl = "", sum(float(b.get("profit") or 0) for b in mine)
        if mine:
            cls, word = ("sc-won", "WON") if pl > 0 else ("sc-lost", "LOST")
            stamp = f'<div class="sc-st {cls}">{word} £{abs(pl):,.0f}</div>'
        cards.append(
            f'<div class="sc-m" style="animation-delay:{min(i, 8) * 35}ms">{_halves(h, a)}'
            f'<div class="b h">{_badge(h, badges)}</div><div class="b a">{_badge(a, badges)}</div>'
            f'<div class="c s"><b>{r["hg"]} - {r["ag"]}</b></div>{stamp}'
            f'<div class="f">{_names(h, a)}</div></div>')
    return _wrap(f'<div class="sc-wall">{"".join(cards)}</div>', title)


def poster(h: str, a: str, p: dict, badges: dict, faces: dict) -> str:
    """One match with all three chances, as counts that add to 100."""
    ch, ca = pair_colours(h, a)
    home, away = round(p["home_win"] * 100), round(p["away_win"] * 100)
    draw = 100 - home - away
    return _wrap(
        f'<div class="sc-p">{_halves(h, a)}{_face(h, faces, "ply h")}{_face(a, faces, "ply a")}'
        f'<div class="mid"><div class="sc-big">{draw}</div><div class="sc-mid">draws in 100 games</div></div>'
        f'<div class="nm h">{_badge(h, badges)}<span>{escape(h)}</span></div>'
        f'<div class="nm a">{_badge(a, badges)}<span>{escape(a)}</span></div></div>'
        f'<div class="sc-3"><div style="background:{ch}"><b>{home}</b>{escape(h)} wins</div>'
        f'<div style="background:#ffd600;color:#1d1800"><b>{draw}</b>Draws</div>'
        f'<div style="background:{ca}"><b>{away}</b>{escape(a)} wins</div></div>')


def podium(top: list[tuple[str, str, str]], badges: dict, faces: dict, title: str) -> str:
    """Three clubs, first in the middle: (club, big text, small text), best first."""
    out = []
    for place in (2, 1, 3):
        if len(top) < place:
            continue
        team, big, small = top[place - 1]
        out.append(f'<div class="stand p{place}">{_face(team, faces, "face")}'
                   f'<div class="box" style="background:{COLOURS.get(team, DEFAULT)[0]}">{_badge(team, badges)}'
                   f'<b>{escape(big)}</b><div class="sc-mid">{escape(team)}</div><div>{escape(small)}</div></div></div>')
    return _wrap(f'<div class="sc-pod">{"".join(out)}</div>', title)


def club(team: str, line: str, form: list[str], badges: dict, faces: dict) -> str:
    chips = "".join(f'<span class="sc-fm sc-{r}" style="animation-delay:{150 + i * 50}ms">{r}</span>'
                    for i, r in enumerate(form) if r in ("W", "D", "L"))
    return _wrap(f'<div class="sc-club" style="background:{COLOURS.get(team, DEFAULT)[0]}">'
                 f'{_badge(team, badges, "wm")}{_face(team, faces, "ply")}<h2>{escape(team)}</h2>'
                 f'<div class="fm"><div class="sc-mid">{escape(line)}</div>{chips}</div></div>')


def honesty(said: float, happened: float, n: int) -> str:
    """Where the model is keen enough on the draw to bet, how many were draws?"""
    s, r = round(said * 100), round(happened * 100)
    dots = "".join(f'<i class="{"y" if j < r else "o" if j < s else ""}" style="animation-delay:{j * 8}ms"></i>'
                   for j in range(100))
    verdict = ("Too keen on the draw" if s - r >= 3 else "Too shy of the draw" if r - s >= 3 else "About right")
    return _wrap(f'<div class="sc-band two"><div><div class="sc-h">{verdict}</div>'
                 f'<div class="sc-mid">When a draw looked likely enough to bet, we said {s} in 100.</div>'
                 f'<div class="sc-big" style="margin:.8rem 0 .4rem">{r}</div>'
                 f'<div class="sc-mid">really happened, over {n:,} past matches</div></div>'
                 f'<div class="sc-dots" role="img" aria-label="{r} draws in 100, against {s} predicted">{dots}</div></div>')


def lights(items: list[tuple[str, str, str, str]], title: str) -> str:
    """Status lights: (go / hold / stop, name, state word, one line)."""
    return _wrap('<div class="sc-lights">' + "".join(
        f'<div class="sc-light {tone}" style="animation-delay:{i * 50}ms">{escape(name)}<b>{escape(word)}</b>'
        f'<p>{escape(text)}</p></div>' for i, (tone, name, word, text) in enumerate(items)) + '</div>', title)


def board(items: list[tuple[str, str, str]]) -> str:
    """Scoreboard: (label, big figure, one line)."""
    return _wrap('<div class="sc-board">' + "".join(
        f'<div><span>{escape(a)}</span><b>{escape(b)}</b><span>{escape(c)}</span></div>'
        for a, b, c in items) + '</div>')


TOP_JS = """
export default function ({ data, parentElement }) {
  // A page opens at its top, not wherever the last one was scrolled to.
  if (window.__fpView === data.view) return;
  window.__fpView = data.view;
  const main = document.querySelector('[data-testid="stMain"]');
  if (main) requestAnimationFrame(() => main.scrollTo(0, 0));
}
"""
