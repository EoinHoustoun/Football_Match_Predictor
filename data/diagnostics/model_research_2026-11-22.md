# Model research round, 22 Nov 2026

Findings log. Research only: no change to `models.py`, the portfolios or any
setting. Every number is out of sample (models refitted strictly before the
matches they price), test seasons 2023-24 to 2026-27 (1,240 matches; 2026-27 is
100), scored against the true CLOSING market unless it says early.

## Method change that matters most

Past validations trained once per season and priced the whole season from
frozen ratings, then judged ideas on about 62 bets of profit. Live refits
hourly. `scripts/research_walk_forward.py` refits before every gameweek and
scores every match on log loss against the market. Weekly refit beats frozen on
draw log loss (-0.0098, interval -0.0188 to -0.0014) and only 23% of the
bet-zone matches are the same between the two, so earlier gate tests were run
on mostly different bets from the ones live would place.

Benchmark fix: the plain football-data odds columns (PSH, AvgH, P>2.5) are
early prices (Friday or Tuesday). Closing prices carry a C (PSCH, BFECH, AvgCH,
PC>2.5) and `data.load_data` does not keep them. `research_walk_forward.py::
market_probs(kind="close" | "early")` reads the raw CSVs. See
`clv_and_inputs_review_2026-11-22.md` for the effect on the app's CLV figures.

## Where the model stands

| | Three-way log loss | Draw log loss | Mean draw | Mean under 2.5 |
|---|---|---|---|---|
| Closing market | 0.9644 | 0.5511 | 23.6% | 42.8% |
| Live ensemble | 0.9831 | 0.5549 | 26.0% | 38.8% |
| Plain Dixon-Coles | 0.9866 | 0.5581 | 22.2% | 38.8% |
| Actual | | | 24.7% | 42.2% |

- Three-way, the model is behind the market (+0.019, interval +0.005 to +0.032).
- Draws: live adds some information to the price, not conclusively
  (coefficient 0.35, p 0.11 vs close; 0.41, p 0.06 vs early). Plain
  Dixon-Coles adds none; the signal is in the draw specialist.
- Bet zone (model 30% or more, n 350): model 34.2%, market 25.6%, actual 26.9%.
  The earlier 29.5% came from 176 matches with frozen ratings.
- Under 2.5: the model over-expects goals and adds nothing to the price
  (coefficient 0.03, SE 0.17).

## Studies and verdicts

| # | Study | Script | Verdict |
|---|---|---|---|
| 2 | FotMob vs Understat xG, two full seasons | `research_xg_source.py` | Mapping holds (level +0.8% and -1.7%, r 0.94 to 0.95). But model xG runs 9 to 17% above real goals since 2024-25. |
| 5 | Rest, Europe, congestion, motivation (42 features) | `research_schedule_features.py` | Noise. 6 of 114 tests under p 0.05 vs 5.7 by chance; none survive correction. Dropped. |
| 3 | Early market price as a model input (stacks) | `research_market_stack.py` | No stack beats the early price. Dropped. |
| 6 | Ensemble weights and calibration (15 candidates) | `research_ensemble_weights.py` | Live recipe within noise of the best. Do not raise the specialist weight above 0.35 (0.45+ loses every season). Live draw probabilities are over-spread by about 40%; Mock Two's market-shrunk sizing already corrects for that. |
| 4 | Multi-league draw classifier (62,374 matches, 15 divisions) | `research_multi_league_draw.py` | Better stand-alone draw model than PL-only in every season, but 0.82 correlated with the market and adds nothing to it. Swapped into the ensemble it removes the edge over the market (0.35 to 0.12). Rejected. |
| 7 | Dixon-Coles target and memory | `research_dc_variants.py`, `research_dc_confirm.py` | Real improvement to the core model, see below. |

Flat-stake replay of the live rules at early best prices (study 3): draws
+22% on 222 bets (interval -3% to +47%), positive in all four seasons, edge
sits in the EV gate not the probability floor; every draw at best price
returned +4.5% in this period; price shopping is worth 2 to 3 points. Unders
+9% on 98 bets, lost two of four seasons, indistinguishable from luck.

## Study 7: the one positive result

Dixon-Coles is fitted on xG with a 14-week decay. Rescaling xG so that
decay-weighted xG equals goals in the training data, and lengthening the
decay, weekly refit:

| Core model | DC three-way | Ensemble three-way | Ensemble vs live (95%) | Worst season | Mean under 2.5 | Under log loss |
|---|---|---|---|---|---|---|
| Live: xG, 14 weeks | 0.9866 | 0.9831 | baseline | baseline | 38.8% | 0.6862 |
| Scaled, 20 weeks | 0.9809 | 0.9808 | -0.0023 (-0.0050, +0.0004) | +0.0016 | 43.4% | 0.6798 |
| Scaled, 26 weeks | 0.9790 | 0.9793 | -0.0038 (-0.0080, +0.0003) | +0.0006 | 43.3% | 0.6775 |
| Scaled, 32 weeks | 0.9782 | 0.9786 | -0.0045 (-0.0098, +0.0007) | +0.0015 | 43.2% | 0.6762 |
| Scaled, 40 weeks | 0.9780 | 0.9782 | -0.0049 (-0.0111, +0.0014) | +0.0035 | 43.2% | 0.6753 |

- The gain is consistent across the whole 20 to 40 week region (a region, not
  a spike) and the goals bias is fixed (under 2.5 mean 43% vs actual 42.2%).
  Screening on a wider grid: 52 and 80 weeks score the same pooled but lose
  2024-25 clearly; fitting on real goals is much worse.
- It does NOT change draw betting. Ensemble draw log loss is flat (0.5549 to
  0.5548); the draw information coefficient moves from 0.35 to about 0.38 to
  0.43 (p 0.11 to about 0.07 to 0.09), inside the noise; the flat-stake draw
  rule returns the same (+13.7% live, +10.9% to +15.3% candidates, same
  replay).
- It makes the under 2.5 rule bet twice as often for no return: 114 bets at
  +6.8% become 224 bets at +0.9%, because an unbiased model clears the 50%
  floor more often. So this change must not ship with under 2.5 betting on.

## What this means

1. The core model can be made a better predictor (scaled xG, 26 to 32 weeks).
   That helps home, away and totals probabilities, which the strategy does not
   bet.
2. The draw edge is small, real-looking but unproven, and comes from the draw
   classifier's disagreement with the market plus the EV gate. Nothing tested
   here strengthens it, and several "better" models weaken it by agreeing with
   the market.
3. Under 2.5 has no measured edge on any test: information, line movement,
   closing-line value, or flat returns.
4. Getting a stronger draw edge needs information the market does not already
   have at bet time (line-ups, injuries, timing), not more arrangement of the
   current inputs. The timing and line-up tests are specified in
   `docs/superpowers/specs/2026-11-22-fpred-clv-fix-and-timing-research.md`.

## Not covered

Kelly sizing, the isotonic calibrator, the Monday ban and exposure caps were
not replayed (flat stakes, raw probabilities). Early prices are a proxy for the
real bet time (median four days out). Four test seasons, one of 100 matches.
Many candidates were tried with no multiple-testing correction, so the study 7
gain should be re-scored at the end of 2026-27 before it is treated as settled.
