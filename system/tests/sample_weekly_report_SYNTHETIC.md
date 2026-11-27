# Weekly management report - week ending 2026-11-29T00:00:00Z

Period: 2026-11-22T00:00:00Z -> 2026-11-29T00:00:00Z (UTC). Generated 2026-11-27T18:30:46Z. **Paper trading only - no real money.**
Sample rule: n<30 = very small (no conclusions); n<100 = small (indicative only). Model changes require out-of-sample evidence with n>=min_n fixtures and a 95% CI excluding zero.

## Activity this week
| item | count |
|---|---|
| fixtures kicked off | 10 |
| predictions recorded | 90 |
| odds snapshots | 405 |
| research reports | 10 |
| recommendations proposed | 9 |
|   approved | 9 |
|   rejected | 0 |
| audit events (all time) | 23724 |

## Headline numbers
| segment | n | acc | brier | logloss | mkt brier | skill vs mkt | flag |
|---|---|---|---|---|---|---|---|
| this week | 144 | 54.7% | 0.2256 | 0.6441 | 0.2220 | -1.6% |  |
| all time | 3510 | 60.4% | 0.2083 | 0.6002 | 0.2014 | -3.4% |  |

| segment | n | staked | P&L | yield | yield 95% CI | ROI | CLV | beat close | flag |
|---|---|---|---|---|---|---|---|---|---|
| this week | 8 | 8.0 | +0.25 | +3.1% | [-199.0%, +205.2%] | +0.2% | +15.7% | 87.5% | VERY SMALL SAMPLE (n<30) - no conclusions |
| all time | 194 | 194.0 | +44.48 | +22.9% | [-12.7%, +58.6%] | +44.5% | +14.0% | 87.1% |  |

## What is working (cumulative)
- Nothing has yet demonstrated a statistically reliable edge (yield/CLV CI > 0, or Brier reliably better than the closing market).

_Promising but small samples (positive yield and CLV, not yet reliable):_
- **competition=Champions League**: n=51, yield +1.9% (95% CI -47.3% to +51.2%), CLV +14.5%, P&L +0.98u - SMALL SAMPLE (n<100) - indicative only
- **competition=FA Cup**: n=46, yield +4.7% (95% CI -43.9% to +53.3%), CLV +12.9%, P&L +2.17u - SMALL SAMPLE (n<100) - indicative only
- **competition=Premier League**: n=44, yield +96.4% (95% CI -29.0% to +221.7%), CLV +14.3%, P&L +42.40u - SMALL SAMPLE (n<100) - indicative only
- **market=1X2**: n=81, yield +3.8% (95% CI -34.1% to +41.6%), CLV +13.2%, P&L +3.06u - SMALL SAMPLE (n<100) - indicative only
- **market=AH**: n=52, yield +64.7% (95% CI -49.1% to +178.6%), CLV +18.1%, P&L +33.66u - SMALL SAMPLE (n<100) - indicative only
- **market=BTTS**: n=32, yield +2.0% (95% CI -37.0% to +41.0%), CLV +12.8%, P&L +0.64u - SMALL SAMPLE (n<100) - indicative only
- **market=OU**: n=29, yield +24.6% (95% CI -23.2% to +72.3%), CLV +10.1%, P&L +7.12u - VERY SMALL SAMPLE (n<30) - no conclusions
- **bookmaker=SYN-BookA**: n=86, yield +2.4% (95% CI -28.9% to +33.6%), CLV +11.7%, P&L +2.04u - SMALL SAMPLE (n<100) - indicative only
- **bookmaker=SYN-BookC**: n=41, yield +111.7% (95% CI -23.5% to +246.9%), CLV +17.4%, P&L +45.79u - SMALL SAMPLE (n<100) - indicative only

## What is not working (cumulative)
- **market=1X2**: n=1170 selections / 219 fixtures, Brier 0.1786 vs no-vig closing market 0.1714 (skill -4.2%; paired diff 95% CI 0.0014 to 0.0124) 
- **market=OU**: n=780 selections / 219 fixtures, Brier 0.2573 vs no-vig closing market 0.2434 (skill -5.7%; paired diff 95% CI 0.0038 to 0.0303) 
- **model=SYN-poisson:1.0**: n=1971 selections / 219 fixtures, Brier 0.2116 vs no-vig closing market 0.2002 (skill -5.7%; paired diff 95% CI 0.0040 to 0.0189) 

_Inconclusive (CI spans zero or sample too small): competition=Champions League, competition=Europa League, competition=FA Cup, competition=Premier League, market=AH, market=BTTS, model=SYN-poisson:1.1, competition=Europa League, bookmaker=SYN-BookB_

## Biggest weaknesses
- Largest loss: **bookmaker=SYN-BookB**: n=67, yield -5.0% (95% CI -49.8% to +39.8%), CLV +14.9%, P&L -3.35u - SMALL SAMPLE (n<100) - indicative only
- Largest loss: **competition=Europa League**: n=53, yield -2.0% (95% CI -47.0% to +42.9%), CLV +14.3%, P&L -1.07u - SMALL SAMPLE (n<100) - indicative only
- Weakest probability model segment: **model=SYN-poisson:1.0**: n=1971 selections / 219 fixtures, Brier 0.2116 vs no-vig closing market 0.2002 (skill -5.7%; paired diff 95% CI 0.0040 to 0.0189) 
- Calibration gap: bin 0.7-0.8 predicted 0.748, observed 0.658 (n=190, gap -0.090)
- Calibration gap: bin 0.3-0.4 predicted 0.350, observed 0.386 (n=435, gap +0.037)
- Worst CLV bookmaker: bookmaker=SYN-BookA CLV +11.7% (n=86)

## Investigations in progress
- **#1 SYN: lower-noise Poisson v1.1** [investigating] (agent: statistician) - SYNTHETIC: v1.1 improves Brier out-of-sample
  - OOS from 2026-09-15T00:00:00Z: 156 fixtures / 1404 selections; Brier diff (cand-base) -0.0074 (95% CI -0.0163 to 0.0016); log-loss diff -0.0160
  - Verdict: **No measurable difference (95% CI includes 0)**
- **#2 SYN: home-advantage tweak** [investigating] (agent: statistician) - SYNTHETIC: no model attached yet

## Model changes - measurable out-of-sample improvement?
- No model changes decided yet.

## Data integrity checks
- Fixtures past kickoff+3h without result (not cancelled/postponed): 4
- Open paper trades: 3
- Recommendations awaiting decision: 0
- Predictions made after kickoff (excluded from metrics): 0
- Settled trades without closing odds (no CLV): 0 of 194
