<div align="center">

# DEPRN - Deposit Runoff & Non-Maturity Deposit Behavioural Modelling
### Hiking-Cycle Deposit Betas, Out-of-Time Runoff Early Warning Across the 2023 Bank Runs & Basel IRRBB NMD / EVE Treatment

<br/>

![Data](https://img.shields.io/badge/Data-FDIC%20Call%20Reports%20%2B%20FRED-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Beta](https://img.shields.io/badge/Industry%20Deposit%20Beta-0.44-0F766E?style=flat-square)
![Runoff](https://img.shields.io/badge/Runoff%20EWS%20OOT%20AUC-0.661-B45309?style=flat-square)
![EVE](https://img.shields.io/badge/NMD%20EVE%20Gain%20%2B200bps-%24591B-0F766E?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

**An ALM study of the deposit side of the US banking system: how much of the 2022–2024 rate hikes banks passed to depositors, which banks lost deposits when Silicon Valley Bank failed, and how non-maturity deposits should be modelled for Basel interest-rate-risk purposes, on the Call Reports of every FDIC-insured institution.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>109,127</h2><sub>bank-quarters (4,912 banks, 2019Q4–2025Q4)</sub></td>
<td align="center"><h2>0.44</h2><sub>industry deposit beta (+525 bps cycle)</sub></td>
<td align="center"><h2>0.07</h2><sub>posted national savings-rate beta</sub></td>
<td align="center"><h2>×3.1</h2><sub>2023Q1 runoff, top vs bottom uninsured quintile</sub></td>
<td align="center"><h2>0.661</h2><sub>OOT next-quarter runoff AUC</sub></td>
<td align="center"><h2>$591B</h2><sub>NMD EVE gain at +200 bps</sub></td>
</tr>
</table>

---

## Table of Contents

1. [ALM Problem & Protocol](#alm-problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Variable Dictionary & Hyperparameters](#variable-dictionary--hyperparameters)
6. [Mathematical Formulation](#mathematical-formulation)
7. [Deposit Betas of the 2022–2024 Cycle](#deposit-betas-of-the-20222024-cycle)
8. [Runoff Early Warning Across the 2023 Bank Runs](#runoff-early-warning-across-the-2023-bank-runs)
9. [Basel IRRBB Non-Maturity Deposit Treatment](#basel-irrbb-non-maturity-deposit-treatment)
10. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
11. [Quickstart & Reproduction](#quickstart--reproduction)
12. [Project Structure](#project-structure)
13. [Scientific Conclusion](#scientific-conclusion)
14. [Roadmap](#roadmap)
15. [FAQ](#faq)
16. [Author](#author)

---

## ALM Problem & Protocol

Non-maturity deposits (checking, savings, money-market accounts) are contractually repayable overnight but behave like long, cheap funding. Two behavioural parameters decide their value and risk: the **deposit beta** (how much of a policy-rate move is passed to depositors) and the **runoff** (how much leaves under stress). Both were tested at full scale in 2022–2023: a 525 bps tightening followed by the March 2023 runs.

1. **Real regulatory data**: all FDIC-insured institutions' Call Reports via the public BankFind API (deposits, uninsured deposits, YTD deposit interest expense, deposit mix, securities, equity), plus FRED Fed funds, H.8 weekly deposits of large vs small banks, and FDIC national posted rates.
2. **Correct accounting**: Call Report interest expense is year-to-date; it is de-cumulated within each year and a missing quarter yields `NaN` instead of a silently inflated cost. Banks below $50M of deposits are excluded.
3. **Out-of-time early warning**: the runoff classifier is trained on quarters starting 2022Q1–Q3 and tested on 2022Q4–2023Q2 starts, so it never sees the SVB quarter. Transitions with |growth| > 50% (mergers, charter changes) are discarded.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **FDIC + FRED Deposit Loader** | BankFind `financials` API for every insured bank over 25 quarters; FRED `FEDFUNDS`, H.8 large / small bank deposits (`DPSLCBW027SBOG`, `DPSSCBW027SBOG`), FDIC national savings (`SNDR`) and 12-month CD (`NDR12MCD`) rates | Full US banking system, public data |
| **YTD De-Cumulation** | Quarterly interest expense recovered from year-to-date Call Report figures, `NaN` when a quarter is missing | No silently doubled deposit costs |
| **Bank Cycle Betas** | Change in deposit cost / change in Fed funds from 2021Q4 to 2024Q2, clipped to [-0.25, 1.50], drivers measured at cycle start | 4,149 bank betas with pre-determined drivers |
| **Beta Drivers + Distributed Lags** | WLS weighted by $\sqrt{\text{deposits}}$ with HC1 errors; industry OLS of $\Delta$cost on current and lagged $\Delta$Fed funds | Funding mix explains 41% of beta dispersion |
| **Runoff Early Warning** | Naive uninsured-share score, logistic and LightGBM on funding mix, trained before SVB | OOT AUC 0.66 across the 2023 runs |
| **Basel NMD Engine** | Segments by uninsured share, p99 stressed 4-quarter runoff, core share with BCBS 368 caps, behavioural maturity, EVE under +200 bps | Value of the deposit franchise as a rate hedge |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `urllib` (FDIC BankFind API, FRED CSV), `pandas`, `numpy` |
| **Econometrics** | `statsmodels` (WLS with HC1, OLS distributed lags) |
| **Models** | `scikit-learn` (`LogisticRegression`), `lightgbm` |
| **Visualization** | `matplotlib` (300 DPI PNG), `plotly` (HTML dashboard) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (11 tests: YTD de-cumulation, betas, runoff labels, NMD caps, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["FDIC BankFind API (25 quarters) + FRED CSVs"] --> B["YTD de-cumulation, cost of deposits, growth & funding mix"]
    B --> C["Bank cycle betas 2021Q4 to 2024Q2 + WLS drivers"]
    B --> D["Industry distributed-lag pass-through"]
    B --> E["OOT runoff EWS (naive, logistic, LightGBM)"]
    C --> F["Basel NMD segments: stressed runoff, core share, EVE"]
    E --> F
    F --> G["300 DPI PNGs & Plotly dashboard"]
    D --> G

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style C fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style E fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style F fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
```

### Out-of-Time Runoff Sequence

```mermaid
sequenceDiagram
    autonumber
    participant F as FDIC Call Reports (25 quarters)
    participant P as Panel Builder
    participant T as Train: starts 2022Q1-Q3
    participant M as Logistic / LightGBM EWS
    participant O as Test: starts 2022Q4-2023Q2
    F->>P: De-cumulate YTD interest expense, deposit mix, growth
    P->>P: Drop banks < $50M and |growth| > 50% transitions
    P->>T: Features at quarter t, label = deposits fall > 5% at t+1
    T->>M: Fit on pre-SVB transitions only
    P->>O: Same features, quarters around March 2023
    M-->>O: ROC-AUC, PR-AUC, top-decile capture
```

---

## Variable Dictionary & Hyperparameters

| Feature | Definition (Call Report fields) |
|---|---|
| `deposit_cost_pct` | 4 × quarterly deposit interest expense (`EDEP`, de-cumulated) / average deposits |
| `deposit_growth_pct` | Quarter-on-quarter change of total deposits (`DEP`) |
| `uninsured_share` | Estimated uninsured deposits / deposits (`DEPUNINS / DEP`) |
| `demand_share`, `mmda_share`, `savings_share`, `time_share` | Demand (`DDT`), money-market (`NTRSMMDA`), other savings (`NTRSOTH`), time (`NTRTIME`) deposits / deposits |
| `securities_to_assets`, `equity_to_assets`, `log_assets` | Balance-sheet structure (`SC`, `EQ`, `ASSET`) |
| `rate_gap_pct` | Fed funds minus own deposit cost: the yield depositors forgo by staying |

| Hyperparameter | Value | Purpose |
|---|---|---|
| `cycle_start_quarter` / `cycle_peak_quarter` | `2021Q4` / `2024Q2` | Fed funds `0.08% → 5.33%` |
| `runoff_threshold_pct` | `5%` | Next-quarter deposit decline defining a runoff event |
| `runoff_train_quarters` / `runoff_test_quarters` | `2022Q1–Q3` / `2022Q4–2023Q2` | Out-of-time split around the March 2023 runs |
| `runoff_stress_percentile` | `99` | Percentile of worst 4-quarter outflow used as stressed runoff |
| `eve_shock_bps` | `200` | Parallel IRRBB shock |

---

## Mathematical Formulation

### 1. Quarterly Deposit Cost

$$\text{IE}_{q} = \text{EDEP}^{\text{YTD}}_{q} - \text{EDEP}^{\text{YTD}}_{q-1} \ (\text{same year}), \qquad \text{cost}_{q} = 4 \cdot \frac{\text{IE}_{q}}{\overline{\text{DEP}}_{q}}$$

### 2. Cycle Deposit Beta

$$\beta_i = \frac{\text{cost}_{i,\,2024Q2} - \text{cost}_{i,\,2021Q4}}{\text{FF}_{2024Q2} - \text{FF}_{2021Q4}}$$

Drivers: $\beta_i = \gamma_0 + \gamma^\top x_{i,\,2021Q4} + \varepsilon_i$, estimated by WLS with weights $\sqrt{\text{DEP}_i}$ and HC1 standard errors.

### 3. Industry Distributed-Lag Pass-Through

$$\Delta \text{cost}_t = \alpha + \sum_{k=0}^{4} \delta_k\, \Delta \text{FF}_{t-k} + u_t, \qquad \text{cumulative beta after } K \text{ quarters} = \sum_{k=0}^{K} \delta_k$$

### 4. Runoff Label

$$y_{i,t} = \mathbb{1}\left[\frac{\text{DEP}_{i,t+1} - \text{DEP}_{i,t}}{\text{DEP}_{i,t}} < -5\%\right]$$

### 5. NMD Economic Value under +200 bps

For a segment with deposits $D$, core share $c$ (capped by BCBS 368), beta $\beta$ and behavioural maturity $M$:

$$\Delta \text{EVE} \approx D \cdot c \cdot (1 - \beta) \cdot M \cdot 0.02$$

where $c = \min(1 - \text{stressed runoff}_{p99},\ \text{Basel cap})$.

---

## Deposit Betas of the 2022–2024 Cycle

| Measure | Beta |
|---|---:|
| **Industry cost of deposits (deposit-weighted)** | **0.441** |
| Median bank (4,149 banks) | 0.325 |
| FDIC national 12-month CD rate | 0.330 |
| FDIC national savings rate | 0.074 |
| Industry distributed lag, cumulative after 0 / 1 / 2 / 3 / 4 quarters | 0.17 / 0.35 / 0.33 / 0.38 / 0.45 |

| Pre-cycle driver (WLS, HC1, R² = 0.41) | Coefficient | p-value |
|---|---:|---:|
| `time_share` | +0.477 | < 1e-36 |
| `securities_to_assets` | −0.315 | < 1e-36 |
| `uninsured_share` | +0.189 | 2e-07 |
| `mmda_share` | +0.084 | 0.010 |
| `log_assets` | +0.024 | 2e-10 |
| `demand_share` | −0.012 | 0.745 |

---

## Runoff Early Warning Across the 2023 Bank Runs

| Model (test: 12,858 bank-quarters, 9.33% runoff rate) | OOT ROC-AUC | OOT PR-AUC | Top-Decile Capture |
|---|---:|---:|---:|
| Uninsured share only (naive) | 0.6072 | 0.1494 | 19.67% |
| **Logistic funding-mix EWS** | **0.6609** | 0.1860 | 23.25% |
| LightGBM funding-mix EWS | 0.6582 | **0.1882** | **24.08%** |

| 2023Q1 (SVB quarter), uninsured-share quintile | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---:|---:|---:|---:|---:|
| Median uninsured share | 12% | 20% | 26% | 33% | 46% |
| Banks losing > 5% of deposits | 5.9% | 7.0% | 10.3% | 12.5% | **18.3%** |

The strongest standardized logistic coefficients are `uninsured_share` (+0.38), `log_assets` (−0.30) and `rate_gap_pct` (+0.26).

---

## Basel IRRBB Non-Maturity Deposit Treatment

| Segment (uninsured share at 2021Q4) | Basel category | Banks | Deposits 2025Q4 | Median β | Stressed 4Q runoff (p99) | Core share | Behavioural maturity | EVE gain +200 bps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Retail-heavy (< 20%) | retail transactional | 1,261 | $1,449B | 0.28 | 25.4% | 74.6% | 5.0y | $77.6B |
| Mixed (20–40%) | retail non-transactional | 2,040 | $3,701B | 0.33 | 22.6% | 70.0% (cap) | 4.5y | $157.0B |
| Wholesale-heavy (> 40%) | wholesale | 664 | $14,905B | 0.40 | 37.4% | 50.0% (cap) | 4.0y | $356.7B |

EVE gain = deposits × core share × (1 − β) × behavioural maturity × 200 bps: the fall in the economic value of the deposit liability that a contractual overnight treatment (duration 0) ignores. Maturities are set at the BCBS 368 caps, so the figures are an upper bound of the deposit-franchise hedge.

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard**: [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/deprn_deposit_beta_runoff_study.ipynb`](notebooks/deprn_deposit_beta_runoff_study.ipynb)

<div align="center">
  <img src="images/deprn_deposit_beta_cycle.png" alt="Deposit beta cycle" width="95%"/>
  <br/>
  <sub>Figure 1: Fed funds vs deposit rates, distribution of 4,149 bank cycle betas, and pre-cycle drivers of the beta.</sub>
</div>
<br/>
<div align="center">
  <img src="images/deprn_runoff_2023.png" alt="2023 runoff" width="95%"/>
  <br/>
  <sub>Figure 2: H.8 weekly deposits around the SVB failure, 2023Q1 runoff incidence by uninsured-share quintile, and out-of-time early-warning skill.</sub>
</div>
<br/>
<div align="center">
  <img src="images/deprn_nmd_core_eve.png" alt="NMD core share and EVE" width="95%"/>
  <br/>
  <sub>Figure 3: Behavioural NMD parameters and +200 bps EVE gain per funding segment.</sub>
</div>

---

## Quickstart & Reproduction

```powershell
# Install dependencies
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pip install -r requirements.txt

# Full pipeline, then the test suite
.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

The first run downloads 25 quarters from the FDIC API (about 2–3 minutes) and the FRED series into `data/raw/` (git-ignored).

---

## Project Structure

```text
DEPRN/
├── artifacts/
│   ├── dashboard.html                     # Plotly HTML dashboard
│   └── results.json                       # Full metrics export
├── data/
│   └── raw/                               # Cached FDIC / FRED downloads (git-ignored)
├── images/
│   ├── deprn_deposit_beta_cycle.png
│   ├── deprn_nmd_core_eve.png
│   └── deprn_runoff_2023.png
├── notebooks/
│   └── deprn_deposit_beta_runoff_study.ipynb
├── src/
│   ├── core/
│   │   ├── deprn_config.py                # API URLs, FRED series, cycle dates, Basel caps
│   │   └── deprn_contracts.py             # Typed domain contracts
│   ├── ingestion/
│   │   └── fdic_fred_deposit_loader.py    # 25-quarter FDIC panel + FRED series
│   ├── features/
│   │   └── deposit_panel_features.py      # YTD de-cumulation, deposit cost, mix
│   ├── modeling/
│   │   ├── deposit_beta_models.py         # Cycle betas, WLS drivers, distributed lags
│   │   └── deposit_runoff_models.py       # OOT runoff early warning
│   ├── evaluation/
│   │   └── nmd_irrbb_evaluation.py        # Basel NMD segments, core share, EVE
│   └── visualization/
│       ├── deprn_plotly_dashboard.py
│       └── deprn_static_figures.py
├── tests/
│   ├── test_deprn_betas_runoff_nmd.py
│   └── test_elmas_compliance.py
├── ELMAS.md                               # ElmasCore development charter
├── main.py                                # Orchestrator
├── pytest.ini
├── requirements.txt
└── run.ps1                                # One-click runner
```

---

## Scientific Conclusion

1. **Depositors received less than half of the hikes.** Over a 525 bps cycle the industry cost of deposits rose by 0.44 × the Fed funds move, the median bank by 0.33 ×, and the posted national savings rate by only 0.07 ×. Pass-through builds over about four quarters.
2. **Funding mix explains 41% of the cross-section of betas.** Banks funded with time deposits and uninsured balances had to pay up; banks heavy in securities paid less, which is consistent with low-beta franchises being the ones that loaded on duration.
3. **Uninsured deposits were the run channel.** In the SVB quarter, 18.3% of banks in the top uninsured quintile lost more than 5% of their deposits, against 5.9% in the bottom quintile. A funding-mix model trained only on 2022 data ranks next-quarter runoff out-of-time with AUC 0.66, above the uninsured share alone (0.61); the signal is real but modest, as runs are partly driven by news no balance sheet shows.
4. **Behavioural modelling changes the IRRBB picture.** Treating the low-beta core of deposits as long funding adds up to **$591B of economic value under +200 bps**, a hedge that an overnight contractual view ignores; it is smallest where uninsured balances dominate, since their stressed runoff is highest and Basel caps their core at 50%.

Limitations: betas use total deposit cost (interest-bearing and non-interest-bearing together), the EVE figure uses Basel maturity caps rather than estimated decay curves, and runoff labels cannot separate depositor flight from deliberate balance-sheet shrinkage.

---

## Roadmap

- [x] Full FDIC panel with YTD de-cumulation and FRED rates
- [x] Bank cycle betas, WLS drivers and distributed-lag pass-through
- [x] Out-of-time runoff early warning across the 2023 runs
- [x] Basel NMD segmentation and EVE impact
- [ ] Separate interest-bearing and non-interest-bearing deposit betas
- [ ] Estimated deposit decay curves instead of Basel maturity caps
- [ ] Asymmetric betas for the 2024-2025 cutting cycle
- [ ] Link runoff stress to the BSSTE duration shock for a joint IRRBB + liquidity view

---

## FAQ

**What is a deposit beta?**  
The share of a policy-rate change that a bank passes to its depositors. A beta of 0.44 means that when the Fed raised rates by 525 bps, the average cost of deposits rose by about 230 bps.

**Why do low-beta deposits matter for interest-rate risk?**  
If deposits reprice slowly, they behave like long fixed-rate funding. When rates rise, the bank pays less than market rates on them, which offsets losses on its long assets. Treating them as overnight money ignores that hedge.

**Why is the runoff model only modestly accurate?**  
Balance sheets explain who is vulnerable, not who will be hit. The March 2023 runs were triggered by news, social media and contagion, none of which appears in a Call Report.

---

## Author

<div align="center">

**ElmasCore** &bull; *From Data to Systems*

[![GitHub](https://img.shields.io/badge/GitHub-elm--as-181717?style=for-the-badge&logo=github)](https://github.com/elm-as)

</div>
