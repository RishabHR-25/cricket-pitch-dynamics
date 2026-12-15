# Predicting Cricket Pitch Conditions Using Machine Learning for Data-Driven Match Strategy

**Experiential Learning (EL) — Phase-I Report**

**Theme:** Computation, Analysis & Modelling · **Group:** 31

**Team:** Aravind R (1RV25ET007) · Rishab H R (1RV25EC154) · Ujwal S Nair (1RV25EC229)

**Date:** 15 December 2026

## 1. Introduction

### 1.1 Context

Cricket's surface shapes everything that happens on it: how the ball bounces, seams, turns or comes onto the bat, and with that the scoring, the wickets and the call at the toss. Two grounds can host the same teams on the same day and produce completely different matches, yet public ball-by-ball archives tell us only what happened on a pitch, not what the pitch was actually like. Our project asks whether that missing picture can be inferred from free public data — ball-by-ball records, bowling styles and daily weather — before and during a match. We produce a three-class reading of the surface (batting-friendly, pace-friendly or spin-friendly), explain what drives it, and turn it into a practical bat-first or field-first toss brief.

### 1.2 Why the problem matters

1. **The toss matters.** Sood and Willis (2016) analysed more than 41,000 matches and estimated that winning the toss raises the chance of winning by about 2.8% overall, with a larger effect in one-day cricket.
2. **Visual inspection has limits.** Adams et al. (2005) compared umpires' ratings with high-speed video on 92 County Championship pitches. Umpires judged bounce reliably but struggled with pace, which had to be modelled from bounce and surface friction. Expert inspection is valuable, but it is not a measurement.
3. **Venues really do differ.** Among the 13 men's T20I venues in our sample with at least 25 matches and 60% role coverage, average scoring ranges from 7.1 to 9.0 runs per over. That is a wide enough spread to affect selection and the toss.

The people who benefit are teams playing at unfamiliar venues, where local knowledge is thinnest, and analysts who want a method they can check and reproduce. Because we use only free and open data, the approach is also within reach of associate and domestic teams that cannot buy commercial scouting services.

## 2. Problem Definition

### 2.1 Problem statement

There is still no open, repeatable way to measure how a cricket pitch behaves before or during a match. Toss decisions and the pace-spin balance of a side rest on visual inspection, commentary and ground experience — judgements that are difficult to check and unavailable to teams without a long history at the venue. No public dataset links physical pitch measurements to match identifiers, and weather interacts with the surface, so any useful method has to combine match records with ambient conditions. The central difficulty is **weak supervision**: both the match-level target and the within-match wear signal are built from observed play, and neither is a physical measurement.

### 2.2 Background and literature review

Work on cricket analytics falls into three broad streams: measuring pitches physically, predicting match outcomes, and predicting scores or chases. Direct-measurement studies show that surface properties are real and measurable, but only with instruments or controlled deliveries. Adams et al. (2005) measured bounce, hardness and friction on 92 County Championship pitches; James et al. (2004, 2005) characterised playing performance and predicted pace from friction, hardness and restitution at eleven grounds; Crowther et al. (2020) used a spin-bowling machine on two contrasting soils. None of these approaches scales to a public ball-by-ball archive.

The other two streams either use the pitch as an input or ignore it. Morley and Thomas (2005) found that team quality and match importance dominated the toss in English one-day cricket; Chakraborty et al. (2024) compared classifiers for T20 winners; Shah et al. (2025) predicted chases from venue, toss, pitch and rankings; Bhatnagar and Bhatnagar (2025) combined weather with language-model readings of subjective pitch reports to predict IPL scores; and Connor et al. (2019) compared first- and second-innings batting without observing the surface. Across this literature the pitch is either measured on site or treated as an input; it is rarely the object being estimated from open data.

### 2.3 Research gap and contribution

We treat pitch behaviour as the **target** at two time scales. At match level, we build a documented proxy label from ball-by-ball evidence, train leakage-safe multiclass classifiers on earlier matches, and explain their predictions. At **ball-by-ball level**, we ask how spin's effectiveness changes relative to pace as the ball ages, and whether that change can reasonably be attributed to the surface.

The contribution is fourfold. First, we provide a **reproducible proxy-label benchmark** with explicit threshold-sensitivity analysis. Second, we document an **audited role-curation protocol** that adds 527 reviewed overrides covering 9,768 wickets without guessing, raising T20 label coverage by 33.5%. Third, we carry out an **identification audit** of the standard within-match wear estimator on 5.12 million deliveries, using a corrected null, phase decomposition, persistence tests, ball-renewal experiments and exact composition decomposition. Fourth, we deliver an **honest software prototype** whose dashboard reports proxy agreement and uncertainty rather than claiming a physical pitch reading.

## 3. Objectives

### 3.1 Primary objective

Estimate how a cricket pitch changes during a match from open ball-by-ball data, and classify pitch behaviour before a match in a way that can be converted into an interpretable toss brief.

### 3.2 Specific objectives and success measures

| # | Objective | Measure of success | Status at Phase-I |
| --- | --- | --- | --- |
| 1 | Complete the data | Weather audit passes at 98% coverage; bowling styles known for ≥70% of T20I wickets | Partial: weather 100% coverage with prior windows; 3,005 players have a known style; T20 label coverage 21.8% (ODI 53.4%, Test 71.3%) |
| 2 | Build pitch features | PBP and PWI computed for every venue using past matches only | Partial: PBP built for 13 men's T20I venues; PWI defined as the innings-level age x spin coefficient and estimated where cells allow |
| 3 | Estimate within-match wear | Pre-specified age x spin coefficient stable across specifications and significant under a valid null | Partly met: precise and stable, and significant under a null-imposed wild cluster bootstrap, but the identification tests reject a wear interpretation |
| 4 | Validate the inferred state | Cross-innings persistence, venue spin-friendliness gradient, moisture gradient and out-of-sample gain | Partly met: two gradients detected; per-match slope does not persist; predictive gain negligible; across-innings Test contrast not significant |
| 5 | Train and validate classifiers | Random forest and gradient boosting beat baselines; macro-F1 ≥ 0.50 in time-aware validation | Partial: rolling-origin macro-F1 0.453 T20, 0.422 ODI, 0.568 Test; all beat majority baselines; Test clears 0.50 |
| 6 | Explain and handle new grounds | SHAP drivers per prediction; cold-start method tested on held-out venues | Partial: gain importance and earlier SHAP analysis implemented; cold-start matching still planned |
| 7 | Disseminate | IEEE-format conference paper and dashboard prototype | Met: conference paper written and dashboard prototype delivered; full identification analysis in this report |

### 3.3 Secondary objectives

- Extend the pipeline to ODIs and Test matches with format-specific label thresholds.
- Curate the highest-impact missing bowler styles so that more matches become trainable.
- Quantify whether daily weather adds out-of-time predictive value.
- Test whether the inferred wear state links to pre-match moisture and venue spin-friendliness.
- Package the pipeline so that a teammate can reproduce every table and figure from the repository.

## 4. Methodology

### 4.1 Approach and theoretical framework

We adopt a **quantitative, observational** design with supervised multiclass learning under **weak supervision**. Since no ground-truth pitch class exists, the label comes from an explicit rule that we froze before evaluation, documented in code and stress-tested by changing its thresholds. The idea behind the rule is that pitch behaviour leaves a statistical signature in early-innings scoring and in the type of bowler taking wickets: a gripping surface tends to produce spin-bowled dismissals, a hard, fast surface pace-bowled dismissals, and a flat surface high scoring with few early dot balls. The result is a behavioural proxy, not a physical measurement.

We use tree ensembles because the features are tabular, mixed and interaction-heavy. Random forest (Breiman, 2001) averages decorrelated trees, XGBoost (Chen and Guestrin, 2016) fits trees sequentially to residual error, and logistic regression gives a linear benchmark. SHAP (Lundberg and Lee, 2017) attributes each feature's contribution to an individual prediction. Figure 1 summarises the end-to-end flow: from ingestion and enrichment through labelling, leakage-safe features, chronological training, evaluation and explanation to the toss brief and the separate ball-by-ball dynamics layer.

### 4.2 Proxy label definition

We compute the label from the **first innings only**, because a pre-match decision needs the pitch as it affects the side batting first. For T20, the early window is the six-over powerplay. A **dot ball** is a legal delivery from which no run is scored, and run rate is runs per over. Only **bowler-credited** dismissals count (bowled, caught, caught and bowled, leg before wicket, stumped, hit wicket), so run-outs do not distort the spin/pace comparison. Wides and no-balls are excluded from legal-ball denominators. Tests have no powerplay, so the first ten overs serve as an explicit opening-ten-over proxy.

| Format | Label = Batting if | Otherwise Label = Spin if | Otherwise |
| --- | --- | --- | --- |
| T20 | First-innings run rate ≥ 8.5 and powerplay dot-ball % ≤ 35% | At least 2 bowler-credited spin wickets and spin-to-pace wicket ratio ≥ 1.25 (or no pace wickets) | Pace |
| ODI | First-innings run rate ≥ 5.5 and first-ten-over dot-ball % ≤ 60% | Same spin rule | Pace |
| Test | First-innings run rate ≥ 3.8 and first-ten-over dot-ball % ≤ 75% | Same spin rule | Pace |

This rule is an operational assumption rather than a law of the game; Section 7.6 shows how far labels move when the cut-offs change.

### 4.3 Data sources

| Source | Content | Licence and role |
| --- | --- | --- |
| Cricsheet | Ball-by-ball JSON for all formats; venue, city, toss, teams and officials | Open Data Commons Attribution (ODC-By); primary match data |
| Kaggle international player statistics | Bowling style and ESPNcricinfo player identifiers | CC0; primary style source, joined on identifier |
| Kaggle worldwide player profiles | Broader player-style coverage | CC0; fallback join on exact normalised name |
| Open-Meteo historical weather API | Daily ERA5 reanalysis at the match city | Free, non-commercial; temperature, precipitation, wind and humidity |

ERA5 is ECMWF's fifth-generation atmospheric reanalysis (Hersbach et al., 2020). We use daily aggregates at the match **city** rather than the stadium, and on the match **date** rather than the start time, because Cricsheet generally does not publish start times. These features describe ambient conditions, not the pitch.

### 4.4 Feature engineering and leakage control

Our features fall into four groups: **match context** (format, gender, team type, venue, city, year, cyclical month and day-of-year); **toss** (decision and whether the winner batted first); **prior venue history** (rolling means over strictly earlier matches for first-innings run rate, early dot-ball percentage and spin wicket share, with the window tuned per format); and **weather** (match-day temperature, precipitation, wind and humidity plus prior 7/14/28-day moisture descriptors).

Leakage is controlled at three points. Same-match statistics that define the label are never used as features; rolling venue features use strictly earlier dates; and the train/test split is chronological by unique date, with imputers and encoders fitted inside each training fold.

### 4.5 Training and evaluation protocol

The most recent 20% of unique match dates form the held-out test period. Class weights compensate for imbalance, and we compare against always-majority and venue-prior baselines. We report accuracy, balanced accuracy, macro-F1, weighted F1, multiclass log loss, Brier score, confusion matrix, per-class scores, bootstrap intervals and calibration error. Four-fold expanding-window cross-validation repeats the comparison across earlier periods; intervals combine fold spread with a 1,000-resample percentile bootstrap over matches. Training is single-threaded with a fixed seed so every number can be reproduced.

### 4.6 Ball-by-ball dynamics estimator

The match-level model answers "what kind of pitch was this?". The dynamics analysis asks a different question: "how did the surface change while the match was played?". With no physical pitch data in the open archive, the estimand is **relative**. As the ball ages, does spin become more effective than pace once match, phase and match state are held constant?

We aggregate deliveries into an **over x bowling-style cell** — the legal balls bowled by spin and by pace in the same over of the same innings — and examine four outcomes: runs per ball, dot-ball share, wicket rate and boundary share. If wear is real, spin's relative performance should improve with ball age on all four: fewer runs and boundaries, more dots and wickets. We estimate a weighted linear probability model with absorbed fixed effects:

> outcome = alpha(match) + beta1 * age + beta2 * spin + beta3 * (age x spin) + controls + error

The coefficient of interest is **beta3**, spin's additional change per over relative to pace. Match fixed effects hold venue, date, format, climate, team strength and pitch identity constant, so beta3 is identified from within-match variation alone. Controls are phase, wickets lost, scoring rate before the over, balls faced by the striker and gender, and standard errors are clustered by match. We report three specifications: **match fixed effects** (the headline), **match x innings** (stricter) and **match-use** (total legal balls in the match, which is the physically correct wear clock for Test cricket because later innings inherit the surface used earlier).

The identifying assumption is straightforward but too strong on its own: within a phase and conditional on match state, a change in the relative effectiveness of spin and pace with ball age is taken as evidence of surface change. The ball also changes as it ages, so the pooled coefficient mixes **ball condition** with **pitch condition**. Tactics, batter risk and bowler selection are further alternatives. Sections 7.8–7.10 therefore examine the null, phase pattern, cross-innings persistence, out-of-sample prediction, ball renewal, bowler fixed effects and the across-innings contrast. Our inference follows design-based practice: randomisation is judged against an explicit null (Fisher, 1935; Rosenbaum, 2002); two-way fixed-effects coefficients are weighted averages of unit-specific effects rather than one structural parameter (de Chaisemartin and D'Haultfœuille, 2020); and standard errors are clustered by match with multiway checks (Cameron et al., 2011).

## 5. Project Execution

### 5.1 Planning and design

The team started with a simple question: which decision would a pitch model actually change? The answer was the toss and the balance of the attack, so the target became a surface class rather than a score. Because no open pitch measurements exist, we adopted the proxy-label design and divided the work between data engineering, modelling and domain interpretation. Several choices were fixed before implementation: use only free and open data; freeze the label rule before looking at any model scores; test only on later matches; keep every derived table and cache in the repository; and treat the label as a proxy in every table, figure and sentence.

### 5.2 Implementation

**Data ingestion.** The Cricsheet archive contains 18,585 T20, ODI and Test matches after date and format checks. Of these, 14,109 T20, 3,113 ODI and 921 Test matches pass the early-window completeness check, and 3,082, 1,661 and 657 can be labelled.

**Player styles.** Cricsheet records the bowler's name but not the bowling style. We join styles from two Kaggle registers, first on the ESPNcricinfo identifier and then on a conservative exact normalised name, and add a reviewed step that resolves 527 players only when the Cricsheet team matches the profile country and every candidate profile agrees on style class. If a credited wicket-taker still cannot be classified, the match is excluded rather than guessed.

**Geocoding and weather.** All 413 location strings have coordinates, with 94 unresolved venues reviewed by hand. All 111 year/coordinate batches are cached, giving **18,585 match rows with no missing weather values and no failed geocodes**; prior moisture windows reuse the same cache.

**Modelling.** The labelling pipeline and training script independently reproduced the same label on all 5,400 labelled matches. Separate XGBoost models use a chronological 80/20 split, and four expanding-window folds compare variants. Across iterations we added role curation, calibration, bootstrap intervals, match-day weather, prior-window moisture features and rolling-origin selection.

## 6. Tools and Techniques Used

### 6.1 Tools

| Tool | Purpose |
| --- | --- |
| Python 3.13, pandas and NumPy | Ingestion, labelling, tabular processing and reproducers |
| scikit-learn | Pipelines, imputation, encoding, logistic regression, random forest, metrics and cross-validation |
| XGBoost | Gradient-boosted decision trees |
| SHAP and Matplotlib | Model explanation and report figures |
| Git and Git LFS | Version control and storage of the 142 MB archive |
| Cricsheet, Kaggle and Open-Meteo | Match data, bowling-style labels and ERA5 weather |
| Streamlit, Word and PowerPoint | Dashboard prototype, report and presentation |

No paid software or paid data was used.

### 6.2 Techniques

- **Weak supervision.** The target is a deterministic rule-derived label treated as noisy, with threshold sensitivity analysis.
- **Chronological validation.** Training on past matches and testing on future ones prevents venue information leaking into features.
- **Class weighting and calibration.** Minority classes receive higher weight; predicted probabilities are binned against observed frequencies and summarised by Expected Calibration Error (ECE).
- **Bootstrap intervals and SHAP.** Matches are resampled for uncertainty, and Shapley values decompose predictions into additive feature contributions.
- **Identification checks.** A six-part audit — null, phase, innings boundary, composition, persistence and prediction — tests whether an inferred pitch feature behaves like a surface measurement. Cold-start matching remains planned.

## 7. Partial Results

### 7.1 Data audit

**Table 7.1: Match and label coverage by format**

| Quantity | T20 | ODI | Test |
| --- | --- | --- | --- |
| Matches with a complete early window | 14,109 | 3,113 | 921 |
| Labelled matches (all wicket-taker styles known) | 3,082 (21.8%) | 1,661 (53.4%) | 657 (71.3%) |
| Pace / Spin / Batting labels | 2,219 / 623 / 240 | 1,129 / 268 / 264 | 428 / 162 / 67 |
| Hold-out test matches | 576 | 327 | 128 |

The role table covers **3,005 players**: 1,899 from the worldwide profile name match, 579 from an exact Cricinfo identifier and 527 from a reviewed override. Overrides require an exact name match, team-country agreement and unanimous style evidence; they add 9,768 credited wickets and are recorded row by row in `data/interim/bowler_role_overrides.csv`. Another 139 players with conflicting evidence and 346 who appear only for domestic sides remain in the review queue rather than being guessed. T20 is still the hardest format to label: only about one match in five has every wicket-taker's style known, compared with half of ODIs and most Tests.

### 7.2 Venue behaviour profiles

The first Pitch Behaviour Profile covers the 13 men's T20I venues with at least 25 matches and at least 60% role coverage. Higher-scoring venues tend to have a **lower** share of spin wickets (Pearson r = −0.64): Eden Park averages 9.0 runs per over with 25% spin wickets, while Mirpur averages 7.1 with 42%. That fits the intuition that flat, high-scoring surfaces offer less turn. An earlier descriptive PWI compared second-innings with first-innings run rate; we keep it only as motivation because it does not remove chasing tactics, target pressure or team strength. The PWI used from Section 7.8 onwards is the within-match age x spin coefficient, which absorbs those confounders.

### 7.3 Model comparison

On the chronological hold-out, macro-F1 is 0.443 for T20, 0.414 for ODI and 0.561 for Test, against majority baselines of 0.269, 0.248 and 0.225; accuracy is 0.559, 0.474 and 0.742. All three models beat the majority baseline on macro-F1 by a wide margin, and Test also beats it on accuracy. T20 and ODI show the accuracy paradox: the majority Pace class is right more often, yet the model is far better on minority classes, which is what macro-F1 rewards. Per-class F1 is 0.17 / 0.69 / 0.47 for T20, 0.22 / 0.58 / 0.44 for ODI and 0.11 / 0.82 / 0.76 for Test (Batting / Pace / Spin). Batting remains the persistent failure: it is only 4–16% of labels, and the Test hold-out has just 17 examples. Most remaining error is Pace-versus-Spin confusion, which is expected when the label depends on **who** took wickets rather than on a physical measurement.

### 7.4 Rolling-origin cross-validation and calibration

A single hold-out has an interval roughly ±0.04–0.05 wide, so we select models with four expanding-window folds: the first 50% of dates train the first model, and each subsequent quarter is predicted in turn. Every labelled match is tested exactly once using earlier matches only, and the venue-history window was tuned per format on the same folds (five prior matches for T20 and ODI, ten for Test). Table 7.2 reports pooled out-of-fold macro-F1 with a 1,000-resample bootstrap interval and ECE.

**Table 7.2: Rolling-origin performance and calibration by variant**

| Variant | T20 | ODI | Test | ECE (T20 / ODI / Test) |
| --- | --- | --- | --- | --- |
| XGBoost, match-day weather only | 0.424 (0.399–0.449) | 0.424 (0.390–0.457) | 0.531 (0.491–0.576) | 0.069 / 0.130 / 0.081 |
| **XGBoost, moisture context (shipped)** | **0.453 (0.429–0.480)** | **0.422 (0.386–0.456)** | **0.568 (0.516–0.625)** | **0.053 / 0.110 / 0.090** |
| Random forest, moisture context | 0.447 (0.422–0.473) | 0.419 (0.384–0.454) | 0.554 (0.508–0.610) | 0.129 / 0.080 / 0.148 |

The prior-window moisture features add **+0.029 macro-F1 in T20 and +0.037 in Test**, with overlapping intervals but a consistent direction across the two feature sets. In ODI they are indistinguishable from match-day weather (−0.002), so we claim no weather gain there. Test improves from 0.544 at a five-match window to 0.568 at ten (+0.024), while T20 and ODI were best or tied at five. Random forest is close on T20 but loses on Test and is far less calibrated (ECE 0.129 versus 0.053 in T20), which is why XGBoost is shipped. The single hold-out is noisier and disagrees on ODI, so cross-validation is reported alongside it. Zero-history strata contain only 17–22 matches, so a cold-start claim is **not** supported yet.

### 7.5 Explainability

Gain importance shows match context dominating weather: `gender` contributes 9.4% in T20 and 13.0% in ODI, venue identity is the next largest block, and prior five-match spin-wicket share is the most useful continuous venue feature. Weather accounts for 8.9% in T20, 17.7% in ODI and 22.5% in Test, with 7- and 14-day mean temperature leading in Test. The earlier T20I SHAP analysis reached the same conclusion about gender.

That finding is uncomfortable. Gender is not a pitch property; it stands in for different distributions of matches, venues and player pools. The label rule also behaves differently by category — women's matches are 1.8% Batting, 50.7% Pace and 47.4% Spin, while men's are 10.6%, 75.3% and 14.1% — so one set of thresholds is not transferable without review. Until this is resolved, the model should be read as a **descriptive** tool and, if used at all, reported with gender-stratified results.

### 7.6 Role coverage and label sensitivity

The first review pass is complete. A conservative rule — exact name match, Cricsheet team equal to profile country, and agreement on style class — resolved **527 players covering 9,768 credited wickets** without a single guess. That raised labelled matches from 2,308 to 3,082 in T20 (+33.5%), 1,199 to 1,661 in ODI (+38.5%) and 576 to 657 in Test (+14.1%). Curating the top 400 missing bowlers would nearly double the usable T20I sample; every added label carries its join method in `player_role_join_audit.csv`.

To test label stability, we recomputed every label with each cut-off scaled by ±5% and ±10% (`src/label_sensitivity.py`). At ±5%, the worst single cut-off changes 2.7% of T20 labels (κ = 0.94), 6.2% of ODI labels (κ = 0.87) and 4.7% of Test labels (κ = 0.90); moving all cut-offs by ±10% changes 7.7% (κ = 0.82), 13.0% (κ = 0.72) and 10.7% (κ = 0.78). The spin rule is the most stable component (at most 3.2% change at ±10%) and the early dot-ball limit the least stable. Labels are robust to plausible small moves but not to simultaneous large ones.

### 7.7 Weather features

Weather collection is **complete**: 413 locations are resolved, all 111 year/coordinate batches are cached, and `match_weather.csv` holds 18,585 rows with 0 missing temperatures and 0 failed geocodes. The readiness audit passes at 100% coverage. Strictly prior windows add 7-, 14- and 28-day precipitation, 7- and 14-day mean temperature, 7-day humidity and wind, and consecutive dry days. An extended 19-descriptor set gave no overall gain and slightly hurt ODI, so the eight core descriptors are shipped. Caching by ERA5 grid coordinate also recovered seven orphaned 2026 batches without new API calls.

### 7.8 Within-match pitch dynamics

The archive holds 23,241 scorecards; restricting to T20, ODI and Test leaves **6,776,668 deliveries from 18,585 matches**. After keeping legal deliveries with a known bowling style, **5,116,165 deliveries** remain and aggregate to **855,659 over x style cells**. In all, 22.6% of deliveries have an unknown bowler style and are excluded; that is the price of the conservative role protocol, and we report it rather than hide it.

Table 7.3 gives the age x spin coefficient under the three fixed-effect specifications. For runs per ball, a negative coefficient means spin's scoring advantage grows as the ball ages, which is what wear predicts.

**Table 7.3: Age x spin coefficient by outcome and specification**

| Format | Outcome | Venue FE | Match FE | Match x innings FE |
| --- | --- | --- | --- | --- |
| T20 | Runs per ball | −0.00214 (p<0.001) | −0.00198 (p<0.001) | −0.00182 (p<0.001) |
| T20 | Dot-ball share | +0.00176 (p<0.001) | +0.00151 (p<0.001) | +0.00138 (p<0.001) |
| T20 | Wicket rate | +0.00010 (p=0.110) | +0.00009 (p=0.187) | +0.00001 (p=0.870) |
| T20 | Boundary share | −0.00010 (p=0.349) | −0.00012 (p=0.285) | −0.00011 (p=0.332) |
| ODI | Runs per ball | −0.00160 (p<0.001) | −0.00131 (p<0.001) | −0.00108 (p<0.001) |
| ODI | Dot-ball share | +0.00157 (p<0.001) | +0.00146 (p<0.001) | +0.00140 (p<0.001) |
| ODI | Wicket rate | −0.00020 (p<0.001) | −0.00018 (p<0.001) | −0.00019 (p<0.001) |
| ODI | Boundary share | −0.00002 (p=0.666) | +0.00003 (p=0.511) | +0.00008 (p=0.107) |
| Test | Runs per ball | −0.00010 (p=0.110) | −0.00012 (p=0.051) | −0.00009 (p=0.163) |
| Test | Dot-ball share | +0.00012 (p<0.001) | +0.00013 (p<0.001) | +0.00012 (p<0.001) |
| Test | Wicket rate | −0.00000 (p=0.709) | −0.00000 (p=0.421) | −0.00001 (p=0.049) |
| Test | Boundary share | −0.00002 (p=0.112) | −0.00003 (p=0.035) | −0.00002 (p=0.135) |

Read as a set, the table is more specific than "spin improves with age". **Dot-ball share** is positive in every format under every specification and is the only channel that never changes sign. **Runs per ball** is negative and significant in T20 and ODI but only marginal in Test; **wicket rate** is null in T20 and Test and *negative* in ODI, the wrong sign for wear; **boundary share** is null except for a weak negative in Test. Dropping the first and last over of every innings leaves dot-ball intact, but the T20 runs coefficient collapses to −0.0001 (p=0.87) and turns positive in the middle overs (+0.0041, p=0.002): the pooled T20 runs result is carried by the innings boundary, where pace bowls and spin rarely does.

Table 7.4 re-estimates the coefficient inside each phase and separates three regimes.

**Table 7.4: Age x spin coefficient inside each phase**

| Format | Phase | Dot-ball share | Runs per ball |
| --- | --- | --- | --- |
| T20 | Powerplay | +0.00752 (p<0.001) | −0.02589 (p<0.001) |
| T20 | Middle | +0.00114 (p=0.010) | +0.00408 (p=0.002) |
| T20 | Death | −0.00623 (p<0.001) | +0.01396 (p=0.010) |
| ODI | Powerplay | +0.00240 (p=0.024) | −0.01144 (p<0.001) |
| ODI | Middle | +0.00109 (p<0.001) | +0.00064 (p=0.056) |
| ODI | Death | +0.00112 (p=0.294) | −0.00410 (p=0.195) |
| Test | New ball | −0.00101 (p<0.001) | +0.00112 (p=0.011) |
| Test | Middle | +0.00027 (p=0.004) | −0.00028 (p=0.173) |
| Test | Old ball | −0.00003 (p=0.761) | +0.00041 (p=0.085) |

The powerplay carries the largest wear-consistent effects, but a six- or ten-over window is too short for the pitch to change that much and a wear process cannot reverse sign within it. The likely explanation is **ball condition, not pitch condition**: the new ball swings and seams, that advantage decays, and spin gains relative to pace. In the middle overs spin's dot share rises relative to pace in all formats, but its boundary share also rises in T20 and ODI and its wicket rate does not — equally consistent with more turn and bounce or a field-setting change. At the T20 death the sign reverses, though the cell has only 115,922 spin balls against 313,905 pace balls. Test differs again: no powerplay, a 30-over new-ball phase, and a pooled dot coefficient mixing a positive middle-overs effect with a negative new-ball phase.

**Placebo and null repair.** Reallocating spin and pace labels randomly within each innings and refitting the match x innings specification does **not** produce a zero-centred null. For dot-ball share the null mean is +0.00027 in T20 and +0.00030 in ODI, about a fifth of the observed +0.00138 and +0.00140, and +0.00009 in Test, three quarters of +0.00012; for other outcomes it can equal or invert the observed coefficient. Permutation p-values are therefore reported but not used. The repair imposes the null: dropping the interaction, fitting the restricted model and resampling its residuals with a Rademacher weight drawn once per match centres the null at zero by construction. Its standard deviation reproduces the match-clustered standard error (0.00015 against 0.00016 in T20, 0.00009 against 0.00009 in ODI, 0.00003 against 0.00003 in Test), and the dot-ball gradient lies 9.3, 15.5 and 3.9 bootstrap standard deviations from zero. The Test permutation p = 0.06 is thus an artefact of the mis-centred null. The gradient is precise and real; attribution fails in Sections 7.9–7.10.

### 7.9 Validation of the wear signal

The tests below ask whether the inferred state behaves like a property of the pitch rather than an artefact of the estimation sample.

**Cross-innings persistence.** If the coefficient measures a surface, both innings of a match should give similar values. Estimating it separately per innings and correlating across matches gives near-zero correlations: T20 runs r = −0.003 (p = 0.805, 7,801 matches) and wickets r = +0.002 (p = 0.882); ODI runs r = −0.047 (p = 0.014) and wickets r = +0.026 (p = 0.173); Test runs r = +0.030 (p = 0.402) and wickets r = 0.000 (p = 0.994). **The per-match coefficient does not persist.** Classical measurement error is the likely reason: one innings gives 20–50 overs, often with few spin overs at the death, so the slope is imprecise and attenuation drives correlation to zero. The PWI is a league and venue statistic, not a measurement of an individual pitch.

**Out-of-sample predictive gain.** A ridge model of over-level outcomes with and without the age x spin term, using four expanding-window folds, gives relative MSE gains from +0.002% (T20 runs) to +0.153% (ODI dot share); the ODI gains are the only ones distinguishable from zero, and all are economically negligible. The coefficient is a structural estimate, not a predictive feature to ship in the match model.

**Convergent validity.** The coefficient is somewhat larger at spin-friendly venues in T20 and ODI and slightly larger after longer dry spells, but Test shows no clear venue gradient (Figure 5). These are observational splits, so they offer supporting context rather than identification.

**Rolling coefficient stability.** Refitting on four expanding windows, the dot-ball coefficient has the same sign in 4/4 held-out windows in all three formats, and runs per ball in T20 and ODI 4/4; magnitude is stable, for example T20 dot share +0.00150 to +0.00155 in training and +0.00134 to +0.00167 held out. Sign is not stable for wicket rate or boundary share. A coefficient this stable measures something real about how the game is played; whether that something is the pitch is the question.

**Cross-innings level contrast.** Comparing later innings with the first innings of the same match at the level of the spin-pace gap, T20 spin's relative wicket rate is higher in later innings (+0.00194, p = 0.002); in Test the contrast is positive for dot share (+0.01073, p < 0.001) and wicket rate (+0.00113, p = 0.007). In ODI the sign reverses for runs (+0.02664) and boundaries (+0.00550), a dew and chasing confound. The Test contrast is the one candidate that looks like a surface effect, so Section 7.10 subjects it to a restriction ladder.

### 7.10 Is the gradient ball condition or surface change?

**The second new ball is a selection trap.** From over 80 the fielding side may take a new ball, resetting the ball while the surface continues to age smoothly — apparently a clean natural experiment. Table 7.5 reports an event study relative to overs 78–79, in two-over bins, on 162,467 Test deliveries in overs 72–87; the middle rows add one restriction at a time because the within-bowler specification changes both the fixed effect and the sample.

**Table 7.5: The second-new-ball jump is a change of personnel (dot-ball share, overs 80–81 relative to 78–79)**

| Comparison | Matches (pace / spin) | Pace | Spin |
| --- | --- | --- | --- |
| Match fixed effects, all deliveries | 877 / 860 | +0.0148 (p=0.031) | −0.0100 (p=0.129) |
| Match fixed effects, matches with no continuing bowler | 472 / 347 | +0.0487 (p<0.001) | +0.0251 (p=0.522) |
| Match fixed effects, matches with a continuing bowler | 405 / 513 | −0.0005 (p=0.952) | −0.0125 (p=0.069) |
| Match fixed effects, continuing bowlers only | 405 / 513 | −0.0204 (p=0.051) | −0.0306 (p<0.001) |
| Bowler x innings fixed effects, continuing bowlers | 405 / 513 | −0.0210 (p=0.044) | −0.0344 (p<0.001) |

Across all deliveries pace's dot-ball share rises by 1.5 points with the new ball, but not in the average match: in the 405 matches with a pace bowler on both sides of over 80 the naive estimate is already zero, and continuing-bowler matches give −0.0204. The aggregate is carried by the 472 matches where the attack turns over completely (+0.0487). Within continuing matches, adding bowler-innings fixed effects moves the estimate by only 0.0006, about 3% of the gap; composition is the sample, not a correction. Pace's share of deliveries rises from 38% to 74% across the boundary, so the naive comparison attributes to the ball what belongs to the attack.

**The two-new-ball rule in ODIs.** From 1 October 2011 each ODI innings uses two new balls, one from each end, in alternate overs (ICC, 2011); each ball is in play for at most about 25 overs instead of 50, so it ages at half the rate per over while the pitch wears at the same rate. If the smooth age x spin gradient were driven by ball ageing it should roughly halve; T20, with no mid-innings change, is the control. Instead the ODI dot-share gradient was +0.00129 (SE 0.00020) before October 2011 and +0.00138 (SE 0.00010) after, against a predicted −0.00064, while T20 moved from +0.00205 to +0.00146. The difference-in-differences is +0.00069 (SE 0.00089, p = 0.44), interval [−0.0011, +0.0024] — evidence against ball ageing rather than a rejection of it.

**Does the smooth gradient survive bowler fixed effects?** A delivery-level model with match x innings x bowler fixed effects removes the between-bowler mix. On 1,983,526 T20, 1,461,903 ODI and 1,670,736 Test deliveries it gives +0.00196 (SE 0.00019), +0.00223 (SE 0.00011) and +0.00027 (SE 0.00004), all p < 0.001, against +0.00198, +0.00176 and +0.00014 pooled on the same deliveries. An exact decomposition writes the pooled coefficient as a variance-weighted average of within- and between-bowler slopes; the composition term is +0.00002 in T20, −0.00047 in ODI and −0.00012 in Test — about 1% in T20 and negative elsewhere, so where composition matters it makes the gradient look smaller. Bowler selection does **not generate** the pooled estimate. Two caveats: the comparison selects bowlers who bowl on both sides of an age contrast, and bowler fixed effects remove between-bowler mix but not spell stage, field changes or batter adaptation.

**Does the across-innings contrast survive?** Pooled, the Test dot-ball contrast is +0.01073. It is 4.3 times larger in the 94 follow-on matches, and adding follow-on and declaration interactions, each interacted with spin, cuts it by 44% to +0.0068. The strictest design compares each side's second innings with its own first in Tests without a follow-on, with match x team fixed effects absorbing the batting side: +0.0035 (SE 0.0024, p = 0.14), about a third of the headline, interval [−0.001, +0.008]. That design is not an experiment — a third innings is often a declaration setup and a fourth is a chase — so +0.0035 is not read as the surface effect. The pooled +0.0107 is mostly composition and selection; the strict design cannot distinguish its estimate from zero and its interval excludes the pooled magnitude. There is no confirmed surface-scale signal.

Taken together, the tests separate the alternatives. The ball is neither the source of the aggregate jump at renewal nor a supported explanation for the smooth gradient. The bowler explains the jump but not the trend. The within-innings coefficient is therefore neither a uniform wear rate nor a ball-age rate nor a bowler-composition artefact.

## 8. Results and Discussion

### 8.1 Phase-I results

The Phase-I pipeline now works end to end: it turns the raw Cricsheet archive into a documented proxy label, a clean feature table, three chronological model comparisons and a separate ball-by-ball dynamics layer, and each output can be rebuilt from the repository. Rolling-origin macro-F1 reaches 0.453 in T20, 0.422 in ODI and 0.568 in Test, against majority baselines of 0.269, 0.248 and 0.225. The models learn something beyond "Pace is most common", but Batting remains difficult to predict, gender carries confounding signal and T20 role coverage limits how far the benchmark can be pushed.

The dynamics result is more interesting than it first looks. Across 5.1 million legal deliveries, spin's relative effectiveness changes with ball age precisely and stably: its dot-ball share rises against pace in T20 and ODI by about 0.0015 per over. Yet the pattern does not behave like a reliable measure of surface wear. It changes sign across phases, the runs channel is carried by the innings boundary, the permutation null is mis-centred, per-match slopes do not persist and predictive gain is negligible. The second-new-ball jump is bowler selection, holding the bowler fixed leaves the smooth gradient intact, composition is about 1% or less, and halving ODI ball ageing changes nothing. Even the across-innings Test contrast loses two thirds under a within-side design. The boundary and the trend are therefore separate results: one reflects selection, the other a relative style effect that cannot yet be attributed to the pitch.

### 8.2 Were the objectives met?

| Objective | Verdict |
| --- | --- |
| Complete the data | **Largely met.** Geocoding and weather are complete and audited; 3,005 players have a known style after 527 audited overrides. T20 label coverage is still 21.8% because every wicket-taker must be known. |
| Build pitch features | **Partly met.** PBP exists for 13 men's venues; the PWI is defined and estimated where cells allow, but is not normalised for team strength or bowler quality. |
| Estimate within-match wear | **Partly met.** The coefficient is precise and stable across specifications, outcomes and rolling windows, but is not identified as wear: the new-ball jump is selection, an exact decomposition finds negligible composition, and the across-innings Test contrast does not survive a within-side design. |
| Validate the inferred state | **Partly met.** The venue and dryness splits point in the expected direction in T20 and ODI, and the population-level Test contrast is detected; however, the per-match slope does not persist across innings and out-of-sample gain is negligible. |
| Train and validate classifiers | **Partly met.** All three formats beat majority baselines on macro-F1; the 0.50 target is met by Test (0.568), while T20 and ODI reach 0.453 and 0.422. |
| Explain and handle new grounds | **Partly met.** Gain importance and earlier SHAP analysis are interpreted; cold-start matching is designed but not validated. |
| Disseminate | **Met.** IEEE-format conference paper written and dashboard prototype delivered. |

### 8.3 Unexpected findings

Several results changed how we read the evidence. Gender emerged as the strongest predictor in the match model, which is a warning about the label and data mix rather than a pitch insight. Accuracy and macro-F1 told opposite stories, because the majority baseline wins on accuracy while missing the minority classes that macro-F1 rewards. Role coverage, not weather, proved the real bottleneck: T20 coverage is 21.8% against 53.4% in ODI and 71.3% in Test. The pooled dynamics coefficient also behaved as a mixture — the second-new-ball event study shows the jump at over 80 is the return of frontline seamers and is absent where a seamer continues, while the smooth trend is a different object with composition about 1% or less. The per-match PWI inherited this problem: population slopes are precise, but the same slope inside one innings does not predict the other, as measurement-error attenuation would suggest. For now the PWI is a league and venue measure, not a pitch measurement.

### 8.4 Limitations and threats to validity

- **Proxy labels.** The target is a behavioural rule, not a measurement. A match labelled Spin may be a pace-friendly pitch on which spinners happened to take wickets.
- **The dynamics estimand is relative.** It identifies how spin's effectiveness changes relative to pace, not the pitch, ball or bowler skill; "wear" is shorthand for that relative change.
- **Style coverage.** 22.6% of deliveries have an unknown bowler style and are excluded; a part-time spinner classified as pace would attenuate the contrast.
- **Selection and wicket rate.** Captains choose when to bowl spin in response to match state, controls and the within-bowler specification address this only partly, and a credited wicket mixes pitch behaviour with execution or a fielding error.
- **Test cricket has no clean wear clock.** Innings age, ball condition, follow-ons and declarations move together, and innings order is not random.
- **Sample and imbalance.** The 5,400 labelled matches include only 571 Batting examples (67 in Test), and complete role data favour recent men's internationals and documented players.
- **Weather and geography.** ERA5 is ambient and city-level rather than stadium- or start-time aligned; 94 ambiguous locations were reviewed by hand, and single-split rankings disagree with cross-validation.

## 9. Prototype (Software)

### 9.1 Prototype architecture

The prototype has two layers. The first is a reproducible command-line pipeline turning the raw archive into labels, features, models and validation artifacts, covering weather and moisture context, leakage-safe models, audited bowler overrides, rolling-origin evaluation and the dynamics audit. Outputs are plain CSV and JSON; the weather cache is content-addressed so restarts are exact.

The second is an interactive Streamlit dashboard, **Pitch Brief** (`dashboard/app.py`), with five tabs. It reads only committed CSVs and joblib models, so a reviewer can inspect results without rerunning the pipeline. The sidebar selects format, venue, fixture date and toss decision, and every feature is cut off at that date so a brief cannot leak later results.

| Tab | What it shows |
| --- | --- |
| Match brief | Expected proxy class with class probabilities, local driver contributions, venue snapshot and recent matches |
| Toss and line-ups | Venue and format prior on batting or fielding first, posterior intervals, a backtested verdict and editable line-ups |
| Pitch dynamics | The age x spin coefficient, its phase decomposition, descriptive ball-age curves and venue-tercile estimates |
| Model card | Rolling-origin macro-F1, per-class report, confusion matrix, reliability by predicted class and calibration curve |
| Method and caveats | Proxy label rule, estimation unit, the six identification checks and the commands that reproduce every artifact |

Figures 2 and 3 in Section 11 are screenshots of the running prototype, captured at 1600 px wide from committed artifacts for a men's T20 international brief at Kingsmead, Durban, dated 11 December 2026. Every tab repeats that the model predicts agreement with a rule-derived label and does not measure the pitch.

### 9.2 Development process

The system was built in vertical slices: one archive to labels and features; the second format and weather collector; then model comparison and explanation. Each slice ended with a reproducibility check comparing row counts and label agreement. The 142 MB archive moved to Git LFS, ambiguous venues received a reviewed override table, missing start times were handled with daily city weather, and API rate limits with response caching and fail-fast errors.

### 9.3 Testing and validation

- **Label agreement and audit:** the two pipelines reproduced the same label on all 5,400 labelled matches (100%); the readiness audit checks one row per match, unique identifiers, archive coverage, value ranges and unresolved locations, exiting non-zero on failure.
- **Out-of-time testing and robustness:** every model is evaluated on later matches only, rolling features use earlier dates only, and results are checked by four-fold expanding-window cross-validation, bootstrap intervals, threshold sensitivity and calibration.
- **Reproducibility:** every response is cached, every override documented, and the repository records the exact commands.

## 10. Conclusion

### 10.1 Summary

The project set out to make pitch behaviour measurable with open data, and Phase I has built the infrastructure to attempt it: a complete match inventory, a documented proxy label, reviewed geocoding, leakage-safe features, a complete weather table with prior moisture, a three-format model comparison with explanation and calibration, and a ball-by-ball dynamics estimator with the tests needed to interpret it. At match level, rolling-origin macro-F1 reaches 0.453 (T20), 0.422 (ODI) and 0.568 (Test), and venue profiles show a plausible scoring-spin relationship (r = −0.64).

The answer on wear is deliberately cautious. The ball-by-ball estimate is precise and stable — spin's dot-ball share rises relative to pace with ball age in T20 and ODI by about 0.0015 per over — but it is not identified as surface wear. The effect reverses sign by phase, the per-match slope does not persist, the new-ball jump is selection, holding the bowler fixed does not shrink the smooth gradient, and halving ODI ball ageing leaves it unchanged. The across-innings Test contrast loses two thirds under a within-side design. The coefficient describes relative style effectiveness, not the surface, and the models are not ready to advise a captain. The next steps are to extend role review, design an innings-scale instrument that separates attack composition from surface change, resolve the gender confounder, validate cold-start behaviour and align the prototype's claims with its evidence.

### 10.2 Personal reflections

**Aravind R.** I began assuming more data automatically means better answers; I finished understanding that the hard part is defining the target honestly. Defending every label threshold, caching weather responses and versioning archives felt tedious, but reproducibility is what let the team stop and resume without losing work. The biggest lesson was to report uncertainty — intervals and calibration error — rather than one flattering number.

**Rishab H R.** I worked mainly on data engineering and the weather pipeline. Geocoding to the wrong country, guessing a bowler's style or letting a future match leak into a rolling average would each invalidate the results; reviewing 94 ambiguous locations taught me that automation needs a human checkpoint. When the API quota ran out mid-run, the cache meant no work was lost. I learned to design for failure and to judge when a result is trustworthy.

**Ujwal S Nair.** I focused on modelling and interpretation. Seeing XGBoost beat logistic regression on macro-F1 but lose on accuracy taught me to choose metrics that match the decision. The most surprising SHAP result was that gender was the strongest feature — not a pitch property at all — which taught me to interrogate explanations rather than treat them as confirmation. A rolling venue average is only meaningful if it respects match order.

## 11. Visuals

The figures below summarise the method, the running prototype and the key results. They are reproduced from the committed presentation, dashboard and analysis artifacts.

![Project flowchart](presentation_images/flowchart.png)

**Figure 1 — Project flowchart.** End-to-end flow from raw data to the toss brief and dynamics layer.

![Dashboard dynamics and caveats](reports/figures/dashboard_panel_dynamics.png)

**Figure 2 — Pitch Brief dashboard: dynamics and caveats.** (a) Pitch dynamics: pooled age x spin coefficient, phase decomposition, descriptive ball-age curves and venue-tercile estimates. (b) Method and caveats: proxy label rule, estimation unit, identification checks and reproduction commands.

![Dashboard overview screens](reports/figures/dashboard_panel_overview.png)

**Figure 3 — Pitch Brief dashboard: overview screens.** Panels (c) match brief, (d) toss and line-ups, and (e) model card show the expected proxy class and drivers, toss lean with editable line-ups, performance, confusion matrix and calibration.

![Specification forest](reports/figures/fig2_specification_forest.png)

**Figure 4 — Specification forest.** Age x spin coefficient under each fixed-effect specification, with 95% confidence intervals. The agreement across specifications, not any single estimate, is the point.

![Convergent validity](reports/figures/fig3_convergent_validity.png)

**Figure 5 — Convergent validity.** Age x spin estimate by venue tercile and pre-match dry days.

![Venue profiles](presentation_images/venues.png)

**Figure 6 — Venue profiles.** First-innings run rate against spin wicket share for the 13 men's T20I venues with at least 25 matches and 60% role coverage; bubble area is matches played and labels mark the extremes (r = -0.64).

![Two-new-ball rule](reports/figures/fig6_two_new_ball_rule.png)

**Figure 7 — Two-new-ball rule.** Age x spin coefficient for dot-ball share in ODI and the T20 control before and after October 2011. The ODI gradient does not fall when each ball is in play for half as many overs, as ball ageing requires.

![Wear curves](reports/figures/fig1_wear_curves.png)

**Figure 8 — Wear curves.** Scoring rate and dot-ball share by ball age for spin and pace in each format. The curves are descriptive and do not adjust for phase composition; adjusted estimates are in Table 7.3.

![Per-phase estimates](reports/figures/fig4_phase_estimates.png)

**Figure 9 — Per-phase estimates.** The same coefficient estimated inside each phase. The pooled effect is not uniform across phases, so the phase decomposition is a diagnostic rather than a footnote.

![Second-new-ball event study](reports/figures/fig5_new_ball_discontinuity.png)

**Figure 10 — Second-new-ball event study.** Dot-ball share in two-over bins relative to overs 78-79. Grey: all deliveries, match fixed effects. Blue: continuing bowlers, same bowler and innings. The naive jump at the boundary is the return of frontline seamers, not the new ball.

## 12. Outcome of the Work

**Primary target: conference publication.** The conference draft (`reports/PAPER_DRAFT.md`) rests on identification rather than a positive predictive claim. The within-innings wear proxy is precise and stable but not identified as surface change: the second-new-ball jump is a selection trap, the smooth gradient survives bowler fixed effects and is not composition either, and the phase, persistence, prediction and rule tests fail. The report therefore keeps boundary and trend as separate results.

**Stretch target: journal publication.** A longer paper can be built around the identification audit itself: the boundary ladder, exact decomposition and the stress test that removes two thirds of the across-innings contrast. A confirmatory study at innings scale would still need a design separating surface change from attack composition.

**Software and data.** The repository is a reusable open-data pipeline with documented schemas, cached weather, a readiness audit, an identification module and the Pitch Brief dashboard. No patent or commercial product is claimed; the toss layer is a descriptive applied output, not a validated product.

## References

[1] W. A. Adams, S. W. Baker, D. M. James, and R. J. Young, "Measuring and modelling the bounce and pace of County Championship cricket pitches," *International Turfgrass Society Research Journal*, vol. 10, pp. 1021–1026, 2005.

[2] M. Bhatnagar and M. Bhatnagar, "Analyzing key factors influencing IPL cricket scores using explainability and multimodal data," *Journal of Quantitative Analysis in Sports*, vol. 21, no. 3, pp. 253–267, 2025, doi: 10.1515/jqas-2025-0006.

[3] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.

[4] S. Chakraborty et al., "Cricket data analytics: Forecasting T20 match winners through machine learning," *International Journal of Knowledge-Based and Intelligent Engineering Systems*, vol. 28, no. 1, pp. 73–92, 2024, doi: 10.3233/KES-230060.

[5] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[6] Cricsheet, "Downloads." [Online]. Available: https://cricsheet.org/downloads/

[7] H. Hersbach et al., "The ERA5 global reanalysis," *Quarterly Journal of the Royal Meteorological Society*, vol. 146, no. 730, pp. 1999–2049, 2020, doi: 10.1002/qj.3803.

[8] D. M. James, M. J. Carré, and S. J. Haake, "The playing performance of county cricket pitches," *Sports Engineering*, vol. 7, no. 1, pp. 1–14, 2004.

[9] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems*, vol. 30, 2017, pp. 4765–4774.

[10] Open-Meteo, "Historical weather API." [Online]. Available: https://open-meteo.com/en/docs/historical-weather-api

[11] B. Morley and D. Thomas, "An investigation of home advantage and other factors affecting outcomes in English one-day cricket matches," *Journal of Sports Sciences*, vol. 23, no. 3, pp. 261–268, 2005.

[12] S. A. A. Shah, Q. Zaman, D. Wasim, J. Allohibi, A. A. Alharbi, and M. Shabbir, "Optimal model for predicting highest runs chase outcomes in T-20 international cricket using modern classification algorithms," *Alexandria Engineering Journal*, vol. 114, pp. 588–598, 2025.

[13] M. J. Sood and D. Willis, "Fairly random: The impact of winning the toss on the probability of winning," arXiv:1605.08753, 2016.

[14] International Cricket Council, "David Richardson answers your questions," 4 October 2011. [Online]. Available: https://www.icc-cricket.com/news/david-richardson-answers-your-questions

[15] D. M. James, M. J. Carré, and S. J. Haake, "Predicting the playing character of cricket pitches," *Sports Engineering*, vol. 8, no. 4, pp. 193–207, 2005, doi: 10.1007/BF02844162.

[16] R. H. Crowther, A. D. Gorman, W. A. Spratford, M. G. Sayers, and A. Kountouris, "Examining environmental constraints in sport: Spin characteristics of two cricket pitches with contrasting soil properties," *European Journal of Sport Science*, vol. 20, no. 8, pp. 1005–1012, 2020, doi: 10.1080/17461391.2019.1691269.

[17] J. D. Connor, W. H. Sinclair, A. S. Leicht, and K. Doma, "Analysis of cricket ball type and innings on state level cricket batter's performance," *Frontiers in Psychology*, vol. 10, art. 2347, 2019, doi: 10.3389/fpsyg.2019.02347.

[18] C. de Chaisemartin and X. D'Haultfœuille, "Two-way fixed effects estimators with heterogeneous treatment effects," *American Economic Review*, vol. 110, no. 9, pp. 2964–2996, 2020.

[19] R. A. Fisher, *The Design of Experiments*. Edinburgh, U.K.: Oliver & Boyd, 1935.

[20] P. R. Rosenbaum, *Observational Studies*, 2nd ed. New York, NY, USA: Springer, 2002.

[21] A. C. Cameron, J. B. Gelbach, and D. L. Miller, "Robust inference with multiway clustering," *Journal of Business & Economic Statistics*, vol. 29, no. 2, pp. 238–249, 2011.

## Appendix A — Glossary of Abbreviations

| Abbreviation | Full form | Meaning in this report |
| --- | --- | --- |
| API | Application Programming Interface | Programmatic interface used to query Open-Meteo |
| AutoML | Automated Machine Learning | Automatic model selection and tuning (reviewed literature) |
| CI | Confidence Interval | Range that likely contains the true metric |
| CPU | Central Processing Unit | Standard processor used for training when no GPU is available |
| CSV | Comma-Separated Values | Plain-text tabular file format |
| CV | Cross-Validation | Repeated train/test splits for robust evaluation |
| ECE | Expected Calibration Error | Average gap between predicted confidence and observed accuracy |
| EL | Experiential Learning | The course under which this project is undertaken |
| FE | Fixed Effects | Match or innings indicators absorbed in the dynamics regression |
| ERA5 | ECMWF Reanalysis version 5 | Global historical weather reconstruction |
| ECMWF | European Centre for Medium-Range Weather Forecasts | Producer of ERA5 |
| F1 | F1-score | Harmonic mean of precision and recall |
| GPU | Graphics Processing Unit | Accelerator for model training |
| IPL | Indian Premier League | Domestic T20 league reviewed in the literature |
| JSON | JavaScript Object Notation | Structured text format used by Cricsheet |
| LFS | Large File Storage | Git extension for large binary files |
| LLM | Large Language Model | Text model used in one reviewed study |
| LR | Logistic Regression | Linear classification baseline |
| ML | Machine Learning | Learning patterns from data |
| ODI | One Day International | 50-over international format |
| ODC-By | Open Data Commons Attribution License | Licence of the Cricsheet data |
| PBP | Pitch Behaviour Profile | Venue-level summary of scoring and wicket style |
| PWI | Pitch Wear Index | Innings-level age x spin coefficient estimated per match |
| RF | Random Forest | Ensemble of decision trees |
| SE | Standard Error | Precision of an estimated coefficient |
| SHAP | SHapley Additive exPlanations | Game-theoretic feature-attribution method |
| SVM | Support Vector Machine | Margin-based classifier (reviewed literature) |
| T20 | Twenty20 | 20-over format |
| T20I | Twenty20 International | 20-over international match |
