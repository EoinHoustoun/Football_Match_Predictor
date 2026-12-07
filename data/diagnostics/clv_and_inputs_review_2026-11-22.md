# Closing-line and model-input review, 22 Nov 2026

**Recommended filing location:** `data/diagnostics/clv_and_inputs_review_2026-11-22.md`
in the F_PRED repo (same folder and naming as `gw5_review_2026-09-22.md`,
which is tracked and public). This copy was written outside the repo because
another session had model builds running there. Nothing in it is private:
no stakes, no bankroll, no API keys, and the private explainer module is
referred to but not quoted.

Findings log only. Nothing was changed: no code, no settings, no portfolio
files, no bets. The plan for acting on this is the companion file
`2026-11-22-fpred-clv-fix-and-timing-research.md` (recommended location
`docs/superpowers/specs/`).

Each item is marked **Verified** (checked against the file or the code today),
**Likely** (follows from a verified fact but the specific number or caller was
not re-run) or **Judgment** (an opinion about what is worth doing).

## Summary

1. The app has been reading football-data's early prices as if they were
   closing prices. The plain columns (`PSD`, `AvgD`, `P<2.5`, `Avg<2.5`) are
   collected on Friday afternoon for weekend games and Tuesday afternoon for
   midweek games. The real closing columns carry a "C" and most of them are
   never loaded.
2. Draw CLV this season was measured correctly (Betfair Exchange close).
   Under 2.5 CLV this season was not: it was measured against the early panel
   average and read +6.2% where the Betfair close says -4.2%.
3. Last season's draw CLV was also measured against an early price.
4. The model uses no lineup, injury or absence information, and bets a median
   of about 4.2 to 4.5 days before kickoff.
5. Three pieces of research are worth doing, in a fixed order, and a longer
   list is not.

## 1. Closing-odds columns

### 1.1 What the source says (Verified)

football-data.co.uk `notes.txt`: the plain odds columns are pre-closing
prices, collected Friday afternoon for weekend games and Tuesday afternoon
for midweek games. Closing odds add a "C" to the column name:

| market | pre-closing | closing |
|---|---|---|
| Pinnacle 1X2 | `PSH` `PSD` `PSA` | `PSCH` `PSCD` `PSCA` |
| Pinnacle totals | `P>2.5` `P<2.5` | `PC>2.5` `PC<2.5` |
| panel average 1X2 | `AvgH` `AvgD` `AvgA` | `AvgCH` `AvgCD` `AvgCA` |
| panel average totals | `Avg>2.5` `Avg<2.5` | `AvgC>2.5` `AvgC<2.5` |
| Betfair Exchange 1X2 | `BFEH` `BFED` `BFEA` | `BFECH` `BFECD` `BFECA` |
| Betfair Exchange totals | `BFE>2.5` `BFE<2.5` | `BFEC>2.5` `BFEC<2.5` |

The repo's own `data/202526.csv` and `data/202627.csv` headers carry all of
the closing columns above (checked today), except that the 2026-27 file has no
Pinnacle columns of either kind.

### 1.2 What F_PRED loads and uses (Verified)

- `data.py:535-546` keeps `PSH/PSD/PSA`, `P>2.5`, `P<2.5`, `Avg*`, and
  `BFECH/BFECD/BFECA`. It does not keep `PSC*`, `PC>2.5`, `PC<2.5`, `AvgC*`
  or `BFEC>2.5` / `BFEC<2.5`.
- `portfolio.py:1969-1975`, `_CLOSING_ODDS_COLUMNS`:
  - draw: `PSD`, `BFECD`, `AvgD`, `B365D`
  - under 2.5: `P<2.5`, `Avg<2.5`, `B365<2.5`
- Of those seven columns only `BFECD` is a closing price.
- Two comments are wrong: `portfolio.py:826` ("Pinnacle kickoff") and
  `portfolio.py:1963` ("Pinnacle close"). The `ODDS_SOURCES` comment block at
  `portfolio.py:821-826` calls B365, Max and Avg "kickoff" prices as well;
  they are the same Friday or Tuesday collection (Likely, same notes file).
- `CLAUDE.md` repeats the error in two places: "CLV vs Pinnacle close" reading
  `PSH/PSD/PSA`, and the file map line saying `data.py` keeps `PSC*`.

### 1.3 Pinnacle coverage (Verified)

- 2025-26 E0 file: Pinnacle columns filled for 210 of 380 matches.
- 2026-27 E0 file: no Pinnacle columns.
- No real bet ever matched a Pinnacle price, so every stored CLV came through
  a fallback. `AvgD` and `Avg<2.5` are early panel averages. `BFEC<2.5`,
  `AvgCD` and `AvgC<2.5` exist in the files and are unused.

### 1.4 CLV recomputed on stored settled bets (Verified)

CLV = taken odds / close - 1, mean across bets. "Stored" is the number the app
shows today.

| line, season, market | bets | stored | stored yardstick | Betfair close | average close |
|---|---|---|---|---|---|
| Main 2026-27 draws | 36 | +4.5% | Betfair close (correct) | +4.5% | +10.5% |
| Mock Two 2026-27 draws | 50 | +3.5% | Betfair close (correct) | +3.5% | +9.0% |
| Main 2026-27 under 2.5 | 10 | +6.2% | early average (wrong) | -4.2% | +2.5% |
| Mock Two 2026-27 under 2.5 | 4 | +6.9% | early average (wrong) | -4.2% | +1.4% |
| Main 2025-26 draws | 28 | +0.2% | early average (wrong) | -3.9% (18 matched) | +1.4% |
| Mock Two 2025-26 draws | 12 | 0.0% | early average (wrong) | -4.2% (6 matched) | +1.9% |

Notes:

- The app's headline is a median; the table is means. Both should be shown
  after the fix.
- Mock Two's bets overlap heavily with Main's, so the two under 2.5 rows are
  not independent evidence (Likely, not counted today).

### 1.5 How the yardsticks compare (Verified, 2025-26 file)

- Betfair close ran +2.8% above Pinnacle close on draws (n=210) and +3.5%
  above on under 2.5. Betfair prices are before commission, so the Betfair
  close is the harshest of the three yardsticks and flatters nobody.
- Early-to-close movement at Pinnacle: draws mean -1.5%, median absolute
  3.2%; under 2.5 mean 0.0%, median absolute 3.5%.

Reading across (Judgment): against a Pinnacle-equivalent close, this season's
draws sit somewhere near +7% and under 2.5 near -1%. That conversion uses last
season's Betfair-to-Pinnacle gap and is a rough guide, not a measurement.

### 1.6 Where CLV is used

- Verified by search today: `clv` is read by `clv_summary`, `clv_rolling`,
  `season_archive.py`, the private explainer module, the app's display code
  and the runner's `clv_snapshot` log line. No bet placer or gate in
  `portfolio.py` reads it.
- Not done: a full trace of every caller. The plan includes it.
- One human decision does lean on it: the README says the end-of-season CLV
  difference decides what graduates from Mock Two to Main.

### 1.7 Not re-examined

- Backtests that use the "PS" odds source as the bet price or as the detect
  price. They priced at Friday or Tuesday Pinnacle, not at the close.
- Backtest "CLV" figures (Likely wrong in meaning): `_render_backtest_clv_trend`
  (`app.py:9680`) and `scripts/validate_2026_27.py:122` both call
  `extract_closing_odds`, so for seasons with Pinnacle columns they compared
  a bet price against Pinnacle's early price. That measures the gap between
  books at one moment, not closing-line value. This probably applies to the
  README's "+2.68% median CLV, 77.7% beat the closing line" and the
  "+2.85% to +3.05%" in `validate_2026_27_findings.md`. Not re-run today.
- Model Check and the Backtesting diagnostics label `PSD` as the "Pinnacle
  close" (`app.py:3310`, `3335`, `3707-3730`, `model_check.py:44`). Which
  column the pack actually holds was not checked.

### 1.8 Working files

- Durable copies: `data/202526.csv`, `data/202627.csv` in this repo (same
  source, re-downloaded by `load_data`), and
  `https://www.football-data.co.uk/notes.txt`.
- Session copies (temporary, cleared on reboot):
  `/private/tmp/claude-501/-Users-eoinhoustoun/3efb74eb-fd58-404b-8762-c9b7f966310b/scratchpad/fd/`
  holding `notes.txt`, `E0_2526.csv`, `E0_2627.csv`.

## 2. Input audit (Verified)

| part | what it uses | where |
|---|---|---|
| Dixon-Coles, 85% of the blend | xG, 14-week decay | `models.py:136-160`, `449-505` |
| XGBoost, 15%, and the draw specialist | rolling team features | `data.py:657-770`, `models.py:696-750`, `940-995`, `1083` |
| market odds | EV gates, promoted-side priors, Mock Two shrunk sizing | `matchday.py:38-79` |

- Market odds are not a model feature.
- There is no lineup, injury or absence information anywhere.
- Bets are draws and under 2.5 only.
- The hourly runner placed 107 bets a median of about 4.2 to 4.5 days before
  kickoff (range 0.9 to 19 days).

## 3. What the research says (Judgment)

- Injuries known four days out are already in sharp prices.
- Late team news arrives after the bet is placed. A lineup feature can only
  help if the bet is placed later.

### Worth doing, in this order

1. **Early-to-close line drift in the bet zone.** Target
   `logit(PSCD) - logit(PSD)` and the under 2.5 equivalent. Features: the
   model-minus-market gap, a bet-zone flag (raw draw probability at least
   0.30), rest difference. Score on 2023-24 to 2025-26. Bar: bootstrap 95%
   interval excludes zero with the same sign in all three seasons. Only then
   trial "bet no earlier than Friday" in Mock Two, as a tightening change.
2. **Lineup ceiling test.** Use the realised starting XI's strength minus the
   club's 10-match norm, as a deliberate oracle. Fit
   `outcome ~ logit(market) + logit(model) + feature`, burn in on 2022-23,
   test on 2023-24 to 2025-26. If the oracle cannot beat the close, stop for
   good. Data: `../FF/data/cache/archive/gw_archive.parquet` (10 seasons of
   per-player minutes and price; starts, xG and xGC from 2022-23).
3. **Start a weekly archive** of third-party FPL projections and FPL injury
   flags. Only two snapshots exist today, in
   `../FF/data/cache/snapshots/2026-27/`. The projections are subscription
   data and must never be committed.

### Not worth doing

- Third-party projection numbers as features now (two snapshots is no history).
- The FF engine's team goals (circular: FF already blends F_PRED team rates).
- Rebuilding historic injury flags.
- Referee, weather, manager-change features.
- More gate tuning.
- Reworking the draw specialist (tested and rejected 17 Oct).

### Work already in hand, do not duplicate (Verified)

- `scripts/research_walk_forward.py` (a `build` was running today): weekly
  refit walk-forward, every layer per match saved to
  `data/diagnostics/wf_layers.pkl`, scored on log loss, Brier and RPS against
  the market.
- `scripts/research_schedule_features.py`: rest days and rest difference,
  European midweek flags, congestion, motivation states, each tested as
  `outcome ~ logit(market) + logit(model) + feature` with a walk-forward from
  2023-24. Output `data/research/schedule_features.csv` existed today.
- `scripts/research_multi_league_draw.py walk` was also running.
- The drift test should take rest difference from `schedule_features.csv` and
  model probabilities from `wf_layers.pkl`, not rebuild either.
- Verified: `research_walk_forward.py::market_probs` (line 134) takes the
  market from `PSH/PSD/PSA` first, then `BFECH/BFECD/BFECA`, then `Avg*`. So
  its "market" is Pinnacle's Friday or Tuesday price where Pinnacle exists,
  the Betfair close where it does not, and the early average last: a mix of
  early and closing prices, labelled by `mk_src`. Results from it should be
  read per source. Whether `research_schedule_features.py` inherits the same
  mix was not checked.
