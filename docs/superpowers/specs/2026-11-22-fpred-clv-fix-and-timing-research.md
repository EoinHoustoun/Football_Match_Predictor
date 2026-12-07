# F_PRED: closing-line fix, under 2.5 review, and timing and lineup research

**Date:** 2026-11-22
**Status:** Draft, awaiting owner decisions (see the last section)
**Recommended filing location:** `docs/superpowers/specs/2026-11-22-fpred-clv-fix-and-timing-research.md`
in the F_PRED repo (same folder and naming as the two 2026-08-09 specs).
**Findings behind it:** `clv_and_inputs_review_2026-11-22.md`
(recommended location `data/diagnostics/`).

This is a plan. No code, settings, portfolio files, bets or launch agents were
touched in writing it.

## Goal

1. Make the CLV number honest: measure every bet against a real closing price
   and say which one.
2. Decide, with evidence, whether the under 2.5 line deserves tightening in
   Mock Two.
3. Find out whether betting later, or knowing the lineup, could add anything
   at all, before building either.

## House rules this plan works inside

- The live model is not tinkered with. Nothing here changes a model, a gate or
  a stake on Main.
- Any behaviour change goes to Mock Two first.
- Tightening may ship after validation. Loosening needs the owner's sign-off.
- Every change needs walk-forward out-of-sample evidence.
- No free cancelling of bets. Nothing here cancels, voids or re-prices a bet.
- Portfolio files are backed up before anything writes to them.
- The machine has 8 GB. One research process at a time, `nice -n 10`, and not
  while `research_walk_forward.py build` or `research_multi_league_draw.py`
  is running.

## Order and phases

| phase | item | changes behaviour? | effort | depends on |
|---|---|---|---|---|
| 1 | (a) CLV measurement fix | no, display and stored diagnostics only | 1 to 1.5 days | decisions 1 to 4 |
| 1 | (e) weekly archiving | no | 2 to 3 hours | decision 8 |
| 2 | (b) under 2.5 review | no, analysis only | half a day | (a) loader change |
| 2 | (c) drift and timing test | no, research script | 1 day | (a) loader change, current builds finished |
| 3 | (d) lineup ceiling test | no, research script | 1.5 to 2 days | (c) result, decision 7 |
| 4 | Mock Two trials, if any bar is met | yes, Mock Two only | per trial | decisions 5 and 6 |

(e) sits in phase 1 because every week not archived is lost for good and it
costs almost nothing. Item letters follow the brief; the table is the running
order.

---

## (a) CLV measurement fix

### Goal

Every stored and displayed CLV is measured against a real closing price, the
source is recorded per bet, and old numbers that were measured against early
prices carry a correction note.

### What is wrong (Verified, see findings 1.1 to 1.4)

- `PSD`, `P<2.5`, `AvgD`, `Avg<2.5`, `B365D`, `B365<2.5` are Friday or Tuesday
  prices. Only `BFECD` in the current fallback list is a close.
- Under 2.5 has no closing column in the list at all.

### Design

1. **Load the closing columns** in `data.py` (the `keep` list near line 535):
   `PSCH PSCD PSCA`, `PC>2.5 PC<2.5`, `AvgCH AvgCD AvgCA`,
   `AvgC>2.5 AvgC<2.5`, `BFEC>2.5 BFEC<2.5`. Keep everything already loaded;
   the pre-closing columns are still needed for (c).
2. **New fallback order** in `_CLOSING_ODDS_COLUMNS`
   (`portfolio.py:1969`), closing prices only:

   | market | 1st | 2nd | 3rd |
   |---|---|---|---|
   | H | `PSCH` | `BFECH` | `AvgCH` |
   | D | `PSCD` | `BFECD` | `AvgCD` |
   | A | `PSCA` | `BFECA` | `AvgCA` |
   | over 2.5 | `PC>2.5` | `BFEC>2.5` | `AvgC>2.5` |
   | under 2.5 | `PC<2.5` | `BFEC<2.5` | `AvgC<2.5` |

   No early price is ever used as a close. If none of the three exists the bet
   stays untagged, which is honest. (Decision 2: whether `B365C*` is allowed
   as a fourth step. Recommendation: no.)
3. **Record the source per bet.** `extract_closing_odds` returns the price and
   the column it came from; `backfill_clv_for_settled_bets` writes
   `clv_source` (`pinnacle_close`, `betfair_close`, `avg_close`) beside
   `closing_odds` and `clv`. This is a new field on the bet, which the
   portfolio rule does not currently list as an allowed mutation (decision 1).
4. **Report by source.** `clv_summary` and `clv_rolling` gain a per-source
   and per-market breakdown. The headline stays one number, with the mix
   shown under it ("36 bets: 36 Betfair close").
5. **Commission caveat.** Wherever a number rests wholly or partly on the
   Betfair close, show one line: "Betfair Exchange prices are before
   commission and ran about 3% above Pinnacle's close in 2025-26, so this is
   a strict yardstick." Use the existing shared renderer, do not fork per
   line.
6. **Fix the wrong labels**: comments at `portfolio.py:821-826` and `1962-1968`,
   the `CLAUDE.md` Observability paragraph and file map line, and the
   `ODDS_SOURCES` descriptions ("kickoff" becomes "pre-closing, Friday or
   Tuesday afternoon").

### Recompute stored CLV

`backfill_clv_for_settled_bets` skips bets that already carry `clv` and
`closing_odds`, so a recompute has to be a deliberate one-off, as on 22 Sep
(`*.preClvRecompute.json`).

1. Stop nothing. Pick a quiet hour between runner ticks; the runner takes
   `data/autobet.lock`, the recompute should take the same lock.
2. Back up both files first:
   `data/portfolio.backup.<ts>.preClvCloseFix.json` and
   `data/portfolio_two.backup.<ts>.preClvCloseFix.json`. Report both names.
3. One-off script (suggested `scripts/recompute_clv_close.py`, with a
   `--dry-run` default that prints the before and after table and writes
   nothing).
4. For each settled single bet: keep the old values as `clv_prev` and
   `closing_odds_prev` (decision 1), then write the new `closing_odds`, `clv`,
   `clv_source`.
5. Verify: diff against the backup shows changes only in those five fields.
   Stakes, odds, status, profit and bankroll identical. Bet count identical.
6. Expected result, from the findings (means): Main 2026-27 draws stay +4.5%,
   under 2.5 moves from +6.2% to -4.2%; Mock Two draws stay +3.5%, under 2.5
   moves from +6.9% to -4.2%. If the dry run does not reproduce these, stop.

The 2025-26 season is archived in `data/seasons/2025-26/` (decision 3). Its
bets would mostly move to Pinnacle close or Betfair close: 18 of 28 Main draws
and 6 of 12 Mock Two draws matched a Betfair close in the findings; the rest
need `PSCD` or `AvgCD`.

### Tests to add (`tests/test_research_track.py` unless noted)

1. Fallback order per market: Pinnacle close wins when present; Betfair close
   when Pinnacle is absent; average close when both are absent.
2. An early price is never returned: a row with only `PSD`, `AvgD`, `B365D`
   filled returns `None`. Same for `P<2.5`, `Avg<2.5`.
3. Under 2.5 picks `BFEC<2.5` on a 2026-27 shaped row (no Pinnacle columns).
4. The source label matches the column used.
5. `load_data` keeps every closing column listed above when the file has
   them, and does not fail on a file without Pinnacle columns.
6. Backfill writes `clv_source`, and still does not touch stake, odds, status
   or profit (extend `test_backfill_clv_does_not_mutate_stake_or_status`).
7. Recompute script: dry run writes nothing; real run preserves `clv_prev`;
   running it twice gives the same file.
8. `clv_summary` per-source counts add up to `n`.
9. Update the two existing tests that assert the old order
   (`test_extract_closing_odds_prefers_pinnacle`,
   `test_extract_closing_odds_falls_back_when_pinnacle_missing`) and the
   manifest test in `tests/test_season_archive.py` if the manifest gains a
   source field.
10. A static test that `_CLOSING_ODDS_COLUMNS` contains only names with a "C"
    close marker, so the error cannot come back quietly.

### Files touched

`data.py`, `portfolio.py`, `app.py` (display text only), `season_archive.py`
(manifest fields), `scripts/run_auto_bet.py` (`clv_snapshot` gains the
source mix), one new script, tests, `CLAUDE.md`, `README.md`,
`scripts/README.md`. The private explainer module reads `closing_odds` and
`clv` directly; it needs the caveat line but stays git-excluded.

### Everywhere a CLV number is shown or was written down

Found by search today. The first step of the work is a full caller trace to
confirm this list is complete and that nothing gates on CLV (search found no
gate).

**Live in the app (recompute fixes the number; wording needs editing):**

| where | what |
|---|---|
| `app.py:6480` `_clv_section` (both lines) | headline CLV, verdict bands, "CLV vs Pinnacle close" comment, empty-state text, per-bet "Close" column near `6801` |
| `app.py:5143` `_render_clv_trend` | last 5, 10, 20 medians, sparkline, ok/watch/drift banner |
| `app.py:6709`, `6735-6745` | CLV guide expander: says closing prices are Pinnacle or Betfair |
| `app.py:7038-7039`, `8256-8257` | Main versus Mock Two comparison strip |
| `app.py:9834-9835`, `10208-10209`, `10447` | home and control-room summaries |
| `app.py:4778-4804` | Last Matchday per-gameweek CLV |
| `app.py:5580-5727` | Team dossier median CLV |
| `app.py:6265` | risk and edge strip |
| `app.py:10321-10367` | activity feed `clv_snapshot` events |
| `app.py:9680-9741` `_render_backtest_clv_trend` | backtest "CLV", caption says "Pinnacle closing odds" |
| `app.py:3310`, `3335`, `3707-3730`, `model_check.py` | "Pinnacle close" labels on `PSD`-based tables: confirm the column, then relabel or switch to `PSCD` |
| `app.py:10531`, `11405` | footer "Betfair Exchange close": add "before commission" |
| private explainer module, lines near 519 to 552 | expected wins at the close, median CLV, share positive |

**Written records that need a dated correction note, not a rewrite:**

| file | what it says | note needed |
|---|---|---|
| `data/diagnostics/gw5_review_2026-09-22.md` section 4 and fix 3 | Main median 7.8% to 3.9%, Mock Two 7.7% to 3.95%, "last season vs Pinnacle" | draws only were corrected; under 2.5 still used the early average; last season was against the early average, not Pinnacle |
| `data/diagnostics/validate_2026_27_findings.md` section 4 | median CLV +2.85% to +3.05% across variants | measured against Pinnacle's early price where present: a same-time price gap, not CLV |
| `README.md` lines 33, 55, 69 | +2.68% median CLV, 77.7% beat the close, CLV decides graduation | same caveat; re-run or mark unverified |
| `CLAUDE.md` | "CLV vs Pinnacle close", WF CLV +2.30% vs +0.26%, F_PS_Max figures, 22 Sep note 3, 17 Oct "median CLV +4%" | correct the description; mark the backtest figures unverified |
| `docs/superpowers/specs/2026-08-09-fpred-2026-27-season-relaunch-design.md` | 2025-26 median CLV -0.83% and +1.72%; +2.68% claim | add a pointer to this spec |
| `SEASON_2025_26_WRAPUP.md` (untracked) | check for CLV figures | same |
| `data/seasons/2025-26/manifest.json` | `median_clv` -0.0083 and 0.0172 | decision 3 |
| `data/activity.log` | historic `clv_snapshot` lines | leave; add one `info` line on the day of the fix |
| `data/diagnostics/*.json` from validation scripts | per-variant CLV fields | leave; covered by the notes above |

### Test and pass bar

- All existing tests pass plus the ten above.
- Dry run reproduces the findings table.
- Diff against backups shows only the five CLV fields changed.
- Runner tick after the change places and settles as before (read the next
  `run_completed` line; do not trigger a run by hand).

### Effort

1 to 1.5 days including the correction notes.

### Risk

- Writing to live portfolio files. Mitigated by lock, backups, dry run, diff.
- Imported modules reach the running app only after a restart, which is the
  owner's call.
- The headline CLV will fall for under 2.5 and the drift banner may flip to
  "watch" or "drift". That is the number being right, not a new problem.
- Mixed yardsticks inside one season (Pinnacle for some 2025-26 bets, Betfair
  for others). Mitigated by the per-source breakdown.

### Drop it if

Do not drop it. The only reason to pause is if the caller trace finds a
placer or gate that reads CLV: then the fix would change behaviour and needs
its own validation first.

---

## (b) What the corrected numbers mean for under 2.5

### Goal

State plainly what is known, and define the evidence that would justify
tightening under 2.5 in Mock Two.

### What the numbers say

Verified (means, settled bets, 2026-27):

| line | bets | vs early average (old) | vs Betfair close | vs average close |
|---|---|---|---|---|
| Main | 10 | +6.2% | -4.2% | +2.5% |
| Mock Two | 4 | +6.9% | -4.2% | +1.4% |

Judgment:

- The old +6% was never a closing-line number and should be forgotten.
- The true figure sits between about -4% (strictest yardstick, before
  commission) and about +2% (softest). Against a Pinnacle-equivalent close it
  is near -1%, using last season's 3.5% Betfair premium.
- Ten bets cannot separate -1% from zero. Typical early-to-close movement on
  under 2.5 is about 3.5%, so the standard error on a ten-bet mean is roughly
  1.5 points. Mock Two's four bets are mostly the same matches and add little.
- So: there is no evidence that under 2.5 beats the close, and no evidence
  that it loses to it. For draws there is some evidence of beating it.
  Under 2.5 is the weaker line on the only forward-looking measure available.
- The under 2.5 gate (`min_prob 0.50`, `min_ev 0.05`) is far looser than the
  draw gate (0.30, 0.40), and it was chosen when CLV was being misread.
- None of this justifies touching Main today.

### Evidence that would justify tightening in Mock Two

All of the following, on 2023-24 to 2025-26, walk-forward, honest calibration:

1. Model versus market on under 2.5 at the close: the model's under 2.5
   probability adds nothing to `PC<2.5` (coefficient on logit(model) not
   distinguishable from zero in a fit of outcome on logit(market) and
   logit(model)), or
2. Under 2.5 bets selected by the live gate, priced at the early price, have a
   mean CLV against `PC<2.5` whose bootstrap 95% interval is below zero, with
   the same sign in each season, and
3. A tighter variant (candidates: `min_ev` 0.05 to 0.10 or 0.15; or under 2.5
   off in Mock Two) improves worst-season result and does not rely on one
   season, with its neighbours pointing the same way (the raw-floor test of
   22 Sep is the template).

`research_walk_forward.py run` already has an under 2.5 section (model versus
market log loss with a bootstrap interval). Read that output first; it may
answer point 1 without new code. Check which price it used (`P<2.5` is early).

Live evidence that would add weight: the corrected under 2.5 CLV still
negative against both Betfair close and average close at 30 settled bets.

### Files touched

None in the live path. One analysis section added to an existing research
script or a small new `scripts/research_under25_close.py`; output to
`data/diagnostics/under25_close_<ts>.json` and a short findings note.

### Data

`data/20*.csv` with the new closing columns, `data/diagnostics/wf_layers.pkl`
for model probabilities.

### Effort

Half a day once (a)'s loader change and the current walk-forward build are
done.

### Risk

Over-reading 10 bets in either direction. Pinnacle totals coverage may be
thin (only 210 of 380 matches in 2025-26; earlier seasons to be counted).

### Drop it if

Points 1 and 2 both come back clean (the model adds information at the close
and selected-bet CLV is not negative). Then leave under 2.5 alone and re-read
at 30 live bets.

---

## (c) Drift and timing test

### Goal

Find out whether prices move predictably between the early collection and the
close in the matches the model bets, and so whether placing bets later would
get a better or worse price.

### Design

- Target: `logit(PSCD) - logit(PSD)` on margin-free probabilities, and the
  same for under 2.5 with `PC<2.5` and `P<2.5`.
- Features: model-minus-market gap (logit scale), bet-zone flag (raw draw
  probability at least 0.30), rest difference.
- Seasons: 2023-24, 2024-25, 2025-26, each scored out of sample.
- Reuse, do not rebuild: model probabilities from
  `data/diagnostics/wf_layers.pkl`; rest difference from
  `data/research/schedule_features.csv`.
- New script `scripts/research_line_drift.py`, read-only on everything live,
  output `data/diagnostics/line_drift_<ts>.json`.

### Pass bar

Bootstrap 95% interval on the bet-zone drift excludes zero, with the same sign
in all three seasons. Anything less is "no predictable drift".

### What each result means (Judgment)

- Draw price lengthens toward the close in the bet zone (probability falls):
  waiting gets a better price. Trial "bet no earlier than Friday" in Mock Two.
- Draw price shortens (probability rises): betting early is right. Change
  nothing and record that the current timing is supported.
- No drift: timing is neutral on price; the only case for waiting would be
  information, which is test (d).

### Caveats to carry into the write-up

- The file measures Friday or Tuesday afternoon to the close. Live bets go on
  a median of 4.2 to 4.5 days out, which is earlier than the first reading.
  The test says nothing about the Monday-to-Friday leg.
- The earlier leg can be read only from our own data: taken odds on the 107
  live bets against the Friday price, and `data/odds_snapshots/` (95 files
  since July). Small, one season, descriptive only.
- This season's draws show positive CLV against the close on every yardstick,
  which already hints that early prices have been the better ones for draws.
  The Mock Two timing trial is therefore not a foregone conclusion and should
  not be started on a hunch.
- Pinnacle columns are missing for 170 matches in 2025-26. Count coverage for
  all three seasons first. Fallback pair: `AvgCD` against `AvgD`, reported
  separately, never pooled with Pinnacle.
- Three features, two markets: six tests. Use the same Benjamini-Hochberg
  step as `research_schedule_features.py`.

### If the bar is met: the Mock Two trial

- Change: a placement window in `auto_place_value_bets_v2` only, "no bet more
  than N days before kickoff". Same gates, same sizing. It can only remove or
  delay bets, so it is treated as tightening (decision 5).
- Existing pending bets are untouched. No cancelling.
- Backups `*.preMockTwoBetWindow.json`, a `settings_changed` log line, tests
  for the window.
- Judged on Mock Two CLV against Main's on the same fixtures over at least
  30 settled bets, then reviewed.

### Files touched

Research phase: one new script. Trial phase: `portfolio.py` (v2 placer only),
`matchday.py` (`explain_block` must name the new gate, pinned by
`tests/test_matchday.py`), settings panel, tests.

### Effort

1 day for the research. Half a day for the trial if it is earned.

### Risk

- Multiple testing and a small bet zone (176 matches at raw at least 0.30
  over three seasons in the October work).
- A later window means fewer books still offering the best price and less
  time for the hourly runner to catch a quote.
- The wf layers file is being rebuilt today; do not read a half-written file.

### Drop it if

The interval includes zero or the sign flips in any season. Record the null
and do not revisit until there is a full season of our own odds snapshots.

---

## (d) Lineup ceiling test

### Goal

Before building any lineup or injury feature, find out whether perfect
knowledge of the starting XI would beat the closing price at all.

### Design

- Feature, deliberately an oracle: strength of the XI that actually started,
  minus that club's norm over its previous 10 matches, home minus away and
  also summed (for totals). Strength from player price and recent minutes
  share; xG and xGC based variants from 2022-23 where the archive has them.
- Fit `outcome ~ logit(market) + logit(model) + feature` for draw and
  under 2.5.
- Burn-in 2022-23. Test 2023-24 to 2025-26, walk-forward by season.
- Market term must be the real close (`PSCD`, `PC<2.5`), which needs (a)'s
  loader change. Model term from `wf_layers.pkl`.
- New script `scripts/research_lineup_ceiling.py`, output
  `data/diagnostics/lineup_ceiling_<ts>.json`.

### Data

`../FF/data/cache/archive/gw_archive.parquet`: 10 seasons of per-player
minutes and price; starts, xG and xGC from 2022-23. Read-only, from the
sibling FF repo (decision 7). Needs a team-name map from FPL to
football-data names and a fixture join; double gameweeks need care.

### Pass bar

Out-of-sample log-loss gain over market plus model with a bootstrap 95%
interval excluding zero, same sign in all three seasons, and still there
against the close, not only against the early price.

### What each result means

- Oracle fails: stop for good. If the realised XI cannot beat the close, no
  forecast of the XI can. Close the lineup question in `CLAUDE.md`.
- Oracle passes against the early price only: the information is real but
  priced by kickoff. It is only reachable by betting after team news, about
  an hour before kickoff, which the hourly runner cannot do reliably.
- Oracle passes against the close: worth a second, honest test with
  information available at bet time, which is what the archive in (e) is for.

### Files touched

One new research script. Nothing live.

### Effort

1.5 to 2 days, most of it the join and the strength definition.

### Risk

- The oracle uses information from after the bet. It is a ceiling, and must
  be labelled that way everywhere so it is never mistaken for a backtest.
- Player price is a slow proxy for quality. A null could be the proxy's
  fault; run the xG-based variant before calling it.
- Several feature variants: fix them before looking, and correct for the
  number tried.
- Memory: read only the needed columns and seasons from the parquet.

### Drop it if

(c) shows no case for betting later and the owner has no appetite for
near-kickoff betting (decision 6). Then even a passing oracle has no route to
a bet, and the test becomes curiosity only.

---

## (e) Weekly archiving

### Goal

Start building the only dataset that could ever support an honest,
bet-time lineup or availability feature. History cannot be rebuilt later.

### Design

- Once a week, before the FPL deadline, save: the two third-party projection
  exports, the FF engine's own projections, and the FPL bootstrap injury and
  availability flags (public API), each stamped with the capture time.
- Keep them where they already live: `../FF/data/cache/snapshots/2026-27/`,
  following the existing names (`engine_gw11_2026-11-20.csv` and so on). Two
  gameweeks exist today (10 and 11).
- Add the FPL flags file to the same routine (suggested
  `fpl_flags_gw<NN>_<date>.json`).
- F_PRED reads them from the sibling folder if it ever needs them. Nothing is
  copied into the F_PRED repo.

### Privacy (hard rule)

- The projection files are subscription data. They are never committed, to
  either repo, and never quoted in a tracked file.
- Before the first archive run, confirm the snapshots folder is ignored in
  the FF repo (`git check-ignore`), and add it to `.git/info/exclude` there
  if it is not.
- If a copy is ever wanted inside F_PRED, the folder must be added to
  F_PRED's `.git/info/exclude` first. `data/research/` is not ignored today.

### Files touched

None in F_PRED. In FF: the existing snapshot routine or the weekly gameweek
planning checklist, plus one small fetch for the flags.

### Test and pass bar

A file per source per gameweek, capture time before the deadline, row counts
in a sane range. Review after 10 gameweeks: is the archive complete enough to
use?

### Effort

2 to 3 hours to set up; about 5 minutes a week, since the projection exports
need a logged-in session.

### Risk

Missed weeks (manual step). Terms of use of the subscription sources: private
personal archive only.

### Drop it if

(d) fails outright. Then keep only the free FPL flags, which cost nothing,
and stop archiving the projections for F_PRED's sake (FF may still want them).

---

## Not in this plan (Judgment, from the findings)

Third-party projections as features now; FF engine team goals (circular);
rebuilding historic injury flags; referee, weather and manager-change
features; more gate tuning; reworking the draw specialist. Schedule and rest
features are already covered by `scripts/research_schedule_features.py`, and
weekly-refit scoring by `scripts/research_walk_forward.py`.

## Decisions needed from the owner

1. **New bet fields.** May the recompute add `clv_source`, `clv_prev` and
   `closing_odds_prev` to settled bets? The portfolio rule currently allows
   only `closing_odds` and `clv`.
2. **Fallback floor.** Stop at average close and leave a bet untagged if
   nothing closer exists (recommended), or allow Bet365 close as a fourth
   step?
3. **Archived 2025-26 season.** Recompute its CLV inside
   `data/seasons/2025-26/` and update the manifest, or leave the archive
   frozen and add a correction note beside it (recommended)?
4. **Public record.** OK to add dated correction notes to the tracked files
   listed in (a), including the README's +2.68% and 77.7% claims, which are
   on the public repo and may be read by employers?
5. **Timing change classification.** Is "no bet earlier than Friday" in Mock
   Two accepted as tightening (it only removes or delays bets), so it may run
   after the drift test passes, or does it need separate sign-off?
6. **Appetite for late betting.** Would near-kickoff betting ever be
   acceptable (it needs the Mac awake and a runner faster than hourly)? If
   not, (d) is of limited use.
7. **Cross-repo read.** OK for an F_PRED research script to read
   `../FF/data/cache/archive/gw_archive.parquet`?
8. **Weekly archive.** OK to add the five-minute weekly capture to the FPL
   gameweek routine, kept in FF and never committed?
9. **Headline statistic.** Keep the median as the CLV headline, or show mean
   and median side by side (recommended, since the two differ on small
   samples)?
10. **App restart.** The CLV fix reaches the running app only after a restart
    of the launch agent. When?
11. **Graduation rule.** The README says the end-of-season CLV difference
    decides what graduates from Mock Two. Should that rule be restated to use
    the corrected, per-source CLV, and draws and under 2.5 separately?
