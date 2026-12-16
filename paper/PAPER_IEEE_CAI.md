# A Precise Model Is Not a Measurement: Auditing Ball-by-Ball Inference of Cricket Pitch Wear

## Abstract

Every cricket team reads the pitch before play, yet no public archive records how it changes. Analysts fall back on ball-by-ball data: they measure how much better spin fares relative to pace as a match unfolds and treat that number as wear. We test the inference on 6.78 million deliveries from 18,585 matches. The estimate is precise and stable, but it behaves nothing like a measurement of the surface. The usual permutation test is mis-centred: in T20 its null mean equals the observed runs coefficient, and for wickets it is twenty-one times larger, so the test can bury a real gradient or invent one. A wild cluster bootstrap that imposes the null finds a dot-ball gradient in all three formats, which rules out power as the explanation and leaves attribution. The gradient changes sign between phases at a fixed ball age, the runs effect disappears when innings boundaries are trimmed, and the dot-ball effect does not repeat across innings. An exact decomposition puts about 1% of the T20 coefficient on bowler composition. A second new ball lifts the pace dot rate by 1.5 points overall and by 4.9 points where the attack turns over, but not where a seamer continues. The one across-innings contrast that survives loses roughly 70% of its size against each side's own first innings. Six checks close the paper: a learned pitch feature should pass all of them before it is called a surface measurement.

## Index Terms

pitch wear, model validity, fixed effects, permutation inference, wild cluster bootstrap, selection, sports analytics.

## I. Introduction

Before naming a side, a captain walks the pitch. A surface that begins damp and quick may be slow and low by the third afternoon; a dry one can turn from the first hour. Bowler selection, the par score and the value of winning the toss all hinge on conditions that no public data set records. Television crews take soil moisture, hardness and grass-cover readings, but those numbers stay private. Anyone wanting to say something quantitative about pitch behaviour has to work backwards from the play.

Modern pipelines do exactly that. A typical specification regresses an outcome on ball age, an indicator for spin and their interaction, adds fixed effects, and reads the interaction as a physical property of the surface. No instruments and no labels are needed, which is what makes the design so attractive. Accuracy, stability and significance, however, do not guarantee that the fitted quantity is the one named in the paper.

Our contribution is an audit of that design. Statistical power is not the problem: with 6.78 million deliveries the coefficient is pinned down to two significant figures, and rolling windows barely move it. The problem is that the coefficient mixes the surface with the ball, the stage of the innings and the men bowling. Taking the bowler out does not shrink it, because the other confounds stay in. The one boundary that looks like a natural experiment, the second new ball, turns out to select on the attack. Composition explains the jump at that boundary; it cannot explain the smooth trend.

The paper proceeds in four steps. First we audit the standard estimator on 5.12 million deliveries grouped into 855,659 over-by-style cells. The estimate replicates and holds over time, so sampling error is not what limits it. Next we examine randomisation inference. Permuting style within an innings gives a null whose mean is about a fifth of the observed dot gradient in T20 and ODI, and as much as twenty-one times the observed wicket coefficient, which leaves the permutation p-values hard to interpret. A wild cluster bootstrap that imposes the null repairs the test, and under it the dot gradient is significant in every format. A phase-by-phase decomposition then shows why the pooled number misleads: positive effects in the powerplay and negative ones in the T20 death overs cancel, and wear cannot change sign at a fixed ball age. Finally, two composition exercises disagree. Within-bowler and between-bowler slopes combine, exactly and by variance weight, into the pooled coefficient. Composition is at most 1% of the smooth gradient, yet it accounts for the whole second-new-ball jump: the aggregate pace dot rate rises 1.5 points at over 80, 4.9 points when the attack turns over, and essentially nothing when a seamer carries on.

## II. Related Work

Direct evidence on pitch behaviour comes from instrumented studies. Adams et al. [1] measured bounce, hardness and friction on 92 County Championship pitches and set those readings against umpires' ratings. James et al. [2], [3] profiled county surfaces and predicted pace from friction, hardness and restitution measured at 11 grounds. Crowther et al. [4] bowled a spin machine at two soils and observed slower reflection and greater deviation on the sandier pitch. Spin behaviour is therefore a property of the surface and can be measured directly, but only with controlled deliveries or ground equipment. No public archive offers either, so what can be inferred without instruments remains an open question.

Work on the second innings asks a different question: how does it differ from the first? Connor et al. [5] compare the two innings in the Sheffield Shield and find first-innings batting superiority, though they never measure the surface, so deterioration remains an inference. Pandey [6] is the closest methodological relative. Using Hawk-Eye tracking, a nested location-context-full-model ladder and match-grouped cross-validation, that study finds a spatial wicket hotspot to be largely a proxy for context, with average precision 0.081 for the full model and 0.076 for context alone. Our question is temporal rather than spatial, and our archive has no tracking data, but the logic runs parallel: a descriptive pattern gets divided into context and the quantity of interest, and we add the identification audit that a predictive ladder cannot provide.

Predicting match results, rather than surfaces, is a much bigger enterprise. Home advantage is modelled by Morley and Thomas [7], the toss by Sood and Willis [8]; T20 classifiers are compared by Chakraborty et al. [9] and Shah et al. [10], and Bhatnagar and Bhatnagar [11] pair automated machine learning with pitch reports. Many papers rank venues by average score, wicket rate or spin share. Such profiles describe; they are not tested against alternatives.

Three methodological results frame the argument. Fixed effects strip out differences in level but not in composition, and with heterogeneous units a within-group coefficient averages unit-specific effects [12]. Randomisation inference needs exchangeability within the randomisation unit [13]–[15]; when that unit is an innings and the outcome depends on over number, the null does not sit at zero. A boundary design, likewise, identifies a discontinuity in treatment rather than the component responsible for it [16], so a jump at the new ball speaks to the ball, the attack and the field at once. We also rely on cluster-robust inference [17] and take the difference-in-differences caveat of [18] seriously.

## III. Data and Estimator

Our source is the Cricsheet archive [19]: 23,241 scorecards from international and major domestic competitions. Once the sample is limited to T20, ODI and Test cricket, **18,585 matches and 6,776,668 deliveries** remain, spanning December 2001 to November 2026 and both men's and women's games.

Cricsheet names the bowler but does not record bowling style. We accept a player profile only if the name match is unambiguous, the national team matches the Cricsheet team, and the career record agrees on style. That protocol resolves 77.4% of deliveries; the other **22.6% are dropped**, a share reported in every table.

Legal deliveries with a known style number **5,116,165** and collapse into **855,659 over-by-style cells**. A cell is a match, innings, over and style with at least three legal balls, weighted by its ball count.

We track four outcomes, none of which measures the pitch on its own: runs per ball, wicket rate, dot-ball share and boundary share. If the surface wears, spin's relative performance should improve on all four.

The specification for cell $c$ of match $m$, innings $i$, over $t$ and style $s$ is

$$y_{c} = α_{m} + β a_{c} + γ s_{c} + δ (a_{c} × s_{c}) + x_{c}′θ + ε_{c},$$

Here $a_{c}=t+0.5$ is ball age in overs and $s_{c}=1$ marks spin; $α_{m}$ is a match effect (or match-by-innings, or match-by-innings-by-bowler), and $x_{c}$ collects wickets lost, the run rate before the over and the average balls faced by the batter. Cells are weighted by legal balls and standard errors are clustered at match level [17]. The coefficient we care about is the age-by-spin interaction $δ$. A negative $δ$ on runs per ball means spin concedes relatively fewer runs as the ball ages. Wear would produce that pattern, but so would a change in when spinners bowl, a softer ball, a field change or batters adjusting.

Test sides have had a second new ball available after 80 overs for the whole sample. In ODIs a mandatory change at the 35th over applied until 1 October 2011 [21], when two new balls per innings, one from each end, took over [20]. The pace share of deliveries jumps from 38% to 74% at over 80 in Tests, and an ODI ball used after 2011 stays in play for at most about 25 overs.

## IV. Precision Without Identification

Match fixed effects give dot-ball coefficients of +0.00151, +0.00146 and +0.00013 per over for T20, ODI and Test, all at $p<0.001$. The number barely moves across four expanding windows: training coefficients stay within +0.00150 to +0.00155 in T20 and +0.00144 to +0.00154 in ODI. For runs per ball the coefficients are −0.00198 (T20) and −0.00131 (ODI), both at $p<0.001$, and −0.00012 in Test ($p=0.051$). Wicket rate is null in T20 and Test and has the wrong sign in ODI. Boundaries are null apart from a weak negative in Test.

### A. The Permutation Null Is Mis-Centred

The standard placebo relabels deliveries as spin or pace at random within an innings and refits the same model [13], [14]. If style were doing the work, the observed coefficient would fall in the tail of the relabelled distribution. Here it does not, because the permutation never samples from the null: the regressor is reallocated, so its joint distribution with over number and the controls changes. Table I reports the match-by-innings estimates that the placebo refits. They differ slightly from the match fixed-effects values above because the innings effect absorbs within-match shifts in ball age.

TABLE I
*The permutation null is mis-centred, and a null-imposed bootstrap repairs it*
| Quantity | Obs. | Null mean | Ratio | Perm. p | Boot. p |
| T20 dot | +0.00138 | +0.00027 | 0.20 | <0.01 | <0.002 |
| T20 runs | −0.00182 | −0.00182 | 1.00 | 0.52 | <0.002 |
| T20 wkt | +0.00001 | +0.00023 | 21.0 | 1.00 | 0.85 |
| ODI dot | +0.00140 | +0.00030 | 0.21 | <0.01 | <0.002 |
| ODI runs | −0.00108 | −0.00050 | 0.46 | <0.01 | <0.002 |
| Test dot | +0.00012 | +0.00009 | 0.75 | 0.06 | <0.002 |

In Table I, dot is dot-ball share, runs is runs per ball and wkt is wicket rate. The ratio divides the null mean by the observed coefficient and runs from 0.20 to 21.0, which is more than a mild bias. For dot-ball share the null sits toward the estimate, making the test conservative; the Test $p=0.06$ therefore understates the evidence. For T20 runs the null mean equals the observed value, so the test cannot see the effect at all, and for T20 wickets it is twenty-one times larger, so the test reports an effect that is not there. A test that can both hide a real effect and manufacture a spurious one is not testing zero.

The remedy is to impose the null rather than shuffle the regressor. Fit the model without the interaction, then resample its residuals with a Rademacher weight drawn once per match; this keeps the clustering that the standard errors assume. The bootstrap takes 600 draws. Its null is centred on zero by construction, and its spread tracks the match-clustered standard error closely: 0.00015 against 0.00016 in T20, 0.00009 against 0.00009 in ODI and 0.00003 against 0.00003 in Test. Under that null the dot-ball gradient is significant in all three formats, with $z$ of 9.3, 15.5 and 3.9. The Test permutation $p=0.06$ is an artefact, not a weak effect. The gradient is accurate and real.

## V. Three Attribution Tests

### A. The Coefficient Reverses by Phase

Table II refits the specification inside each phase, and the heterogeneity it exposes changes how the pooled number should be read.

TABLE II
*Age-by-spin coefficient inside each phase*
| Format | Phase | Dot | p | Runs | p |
| T20 | Powerplay | +0.00752 | <0.001 | −0.02589 | <0.001 |
| T20 | Middle | +0.00114 | 0.010 | +0.00408 | 0.002 |
| T20 | Death | −0.00623 | <0.001 | +0.01396 | 0.010 |
| ODI | Powerplay | +0.00240 | 0.024 | −0.01144 | <0.001 |
| ODI | Middle | +0.00109 | <0.001 | +0.00064 | 0.056 |
| ODI | Death | +0.00112 | 0.294 | −0.00410 | 0.195 |
| Test | New ball | −0.00101 | <0.001 | +0.00112 | 0.011 |
| Test | Middle | +0.00027 | 0.004 | −0.00028 | 0.173 |
| Test | Old ball | −0.00003 | 0.761 | +0.00041 | 0.085 |

Within T20, the powerplay's dot-ball coefficient is five times the pooled value and the death overs have the opposite sign. The pooled number is thus a weighted mix of tactical regimes, with weights given by phase frequency; the middle overs come closest to a surface process. Spin's dot share rises in every format, but boundary share also rises in T20 and ODI. A field change would produce that attacking pattern too, and the data cannot tell the two apart.

### B. The Runs Effect Is an Innings-Boundary Effect

Drop the first and last over of each innings and the T20 runs coefficient disappears, going from −0.00198 to −0.00010 ($p=0.87$). The dot-ball coefficient holds up under the same trim (+0.00142), under the established-bowler restriction (+0.00162) and in the middle-overs-only sample (+0.00114). The runs channel came from overs where pace dominates and spin is rare, so composition is at work again.

### C. The Trend Is Not Bowler Composition

Could the gradient simply reflect who bowls when? The pooled estimate fixes the match but lets the bowler mix move, so a shift toward pace at a given age can change $δ$ even if no individual bowler's outcomes vary with age. To rule this out we work at delivery level and absorb match-by-innings-by-bowler effects. That removes the spin main effect, leaving $δ$ as the difference between the age slopes of spin and pace bowlers. Four nested specifications (none; match state; batter experience and gender; phase dummies) give coefficients from 0.00196 to 0.00218 in T20, 0.00223 to 0.00260 in ODI and 0.00025 to 0.00035 in Test, so the estimate does not collapse against the pooled values of 0.00198, 0.00176 and 0.00014. Two coefficients alone prove little, however, and Table III turns the comparison into an identity. Write $x$ for the age-by-spin interaction and $Z$ for the match effects and controls. Residualise $x$ on $Z$ and split the residual between the part explained by bowler-innings effects and the part left inside them. The bowler-innings design nests the match design, so the two parts are orthogonal and the pooled coefficient is exactly

$$β_{pooled} = w β_{within} + (1 − w) β_{between},$$

with $w$ the share of the residual variance of $x$ that remains within bowler-innings units. The gap $C=β_{pooled}−β_{within}$ is the omitted-variable bias from leaving those effects out; its standard error allows for covariance between the two fits, since both are linear in the same outcomes. The identity holds to machine precision: the largest residual over the twelve decompositions is $4×10^{−17}$, and the dot-share rows of Table III close below $8×10^{−18}$.

TABLE III
*Exact decomposition of the pooled dot-ball coefficient*
| Format | Pooled | Within | Between | Comp. | SE |
| T20 | +0.00198 | +0.00196 | +0.00203 | +0.00002 | 0.00010 |
| ODI | +0.00176 | +0.00223 | +0.00036 | −0.00047 | 0.00006 |
| Test | +0.00014 | +0.00027 | −0.00012 | −0.00012 | 0.00002 |

Composition is small and, when it appears at all, negative. In T20 the within-bowler share of identifying variation is 71%; the between-bowler slope (+0.00203) is almost the same as the within-bowler slope (+0.00196), and composition adds 1% (SE 0.00010, $p=0.86$). ODI and Test have a smaller between-bowler slope, so omitting bowler effects understates the gradient — the reverse of the composition hypothesis. The coefficient is not built from between-bowler variation. Pooled and within-bowler terms are significant at $p<0.001$ everywhere; composition is significant in ODI and Test but not T20.

Two caveats remain. The comparison conditions on bowlers who appear on both sides of an age contrast, so the sample selects on spell length, and bowler fixed effects leave spell stage, field changes and batter adaptation inside the unit. One alternative explanation is gone; a surface process is still not identified.

### D. The Per-Match Index Does Not Persist

A surface measurement ought to reproduce. It does not: the two innings of a match produce innings-level coefficients that correlate at $r=−0.003$ in T20, $−0.047$ in ODI and $+0.030$ in Test (all $n≥763$), and the only nominally significant correlation is negative and tiny. Wear should also help predict held-out play, yet adding the age-by-spin term to a ridge model of over-level outcomes moves weighted mean squared error by −0.007% to +0.153% across the twelve format–outcome cells, and three cells get worse. A flexible baseline with splines, phase-specific age and spin slopes and venue-by-phase effects reduces held-out error by 1.9% on average (up to 3.4%) but leaves the wear term between −0.009% and +0.043%. Measurement error explains part of this, because one innings contains few spin overs, but attenuation does not rescue the design. At these sample sizes the estimator cannot measure an individual pitch. The population coefficient is a league-wide average of a mixture, not a physical rate.

## VI. The New Ball Is a Selection Trap

The tests above reject a uniform wear rate, but they do not say what the gradient represents. Section V-C dealt with bowler selection for the smooth trend; here we take up ball condition. A ball softens and scuffs as an innings goes on and moves the same outcomes, so the obvious way to separate the two is the second new ball, routinely taken at over 80 of a Test innings. The ball is renewed while the surface keeps ageing, so a jump at that boundary would look like ball condition. We estimate an event study in two-over bins against overs 78–79, using 162,467 Test deliveries in overs 72–87, with errors clustered by match. The design tells us what the boundary identifies. It is not a regression-discontinuity estimate of the new ball [16].

One could report both numbers, observe that the sign flips and put the difference down to the fixed effect. That reading is wrong. The within-bowler specification keeps only units that appear on both sides of the boundary, so the fixed effect and the sample change at the same time. Table IV untangles them by imposing one restriction at a time.

TABLE IV
*Second-new-ball jump in dot-ball share, match FE except last row (overs 80-81 versus 78-79); n = matches per style*
| Design | n | Pace | p | Spin | p |
| All deliveries | 877/860 | +0.0148 | 0.031 | −0.0100 | 0.129 |
| Attack turns over | 472/347 | +0.0487 | <0.001 | +0.0251 | 0.522 |
| Bowler continues | 405/513 | −0.0005 | 0.952 | −0.0125 | 0.069 |
| Continuing only | 405/513 | −0.0204 | 0.051 | −0.0306 | <0.001 |
| Bowler-innings FE | 405/513 | −0.0210 | 0.044 | −0.0344 | <0.001 |

The restriction ladder shows where the jump comes from. Among the 405 matches with a pace bowler operating on both sides of over 80, the naive estimate is already zero, and it turns slightly negative once only continuing bowlers are kept. The +1.5-point aggregate belongs to the other 472 matches, where the pace attack changes completely; in those matches a ball effect and a new bowler are indistinguishable. Fixed effects do not correct for composition here. Composition acts through which deliveries enter the sample.

Zero on continuing bowlers is a bound, not proof that the ball does nothing. The standard error of 0.008 rules out a pace jump larger than about 2.3 points, though it cannot exclude the 1.5-point aggregate. What supports selection is the 4.9-point difference between the two groups (3.2 standard errors), together with the exact decomposition in Section V-C. For continuing bowlers the decline still runs through overs 86–87.

Before over 80, 38% of deliveries are bowled by pace; after it, 74%. The ball is new, but so is the attack. Fig. 1 plots both paths: the naive series jumps at the boundary, while the continuing-bowler series falls smoothly on its restricted sample. Ball condition is not identified by the boundary. That does not make the smooth gradient a selection artefact, since Section V-C decomposes it exactly and finds composition negligible. A discontinuity and a trend are different objects; only the first is explained by the change of attack.

![Fig. 1](figures/fig1_new_ball.png)

**Fig. 1.** Pace-bowling event study around the second new ball. Grey: all deliveries with match fixed effects. Blue: bowlers who bowl on both sides of the boundary, within the same bowler and innings. Vertical line at over 80; bars are 95% confidence intervals from match-clustered standard errors. The blue series also changes the sample; Table IV separates the changes and reports spin.

Does the smooth gradient come from the ball getting older? Since 1 October 2011, ODI innings have used two new balls, one from each end, in alternate overs [20]. A ball then lasts at most about 25 overs instead of 50, so ball age accumulates half as fast while the pitch ages at the same rate; if the gradient tracked ball age, it should halve. It did not: the ODI coefficient went from +0.00129 (SE 0.00020) to +0.00138 (SE 0.00010), against a predicted −0.00064. The difference-in-differences across format-era strata, with T20 as the control, is +0.00069 (SE 0.00089, $p=0.44$). The control is imperfect, but the interval [−0.0011, +0.0024] contains the ball-ageing prediction, which is evidence against it. Together with the event study, this leaves ball condition unable to explain the gradient, and the within-innings coefficient is neither a wear rate nor a ball-age rate.

## VII. The Last Candidate

If the within-innings gradient is not wear, the obvious next step is a larger unit. A Test match gives the pitch days instead of overs, and the teams, venue and weather are fixed by the match itself. A surface effect would have its best chance in the contrast between innings, and in pooled data the contrast is there. At cell level, spin's dot-ball advantage is 1.07 percentage points larger in the second and later innings than in the first ($p<0.001$); wicket rate (+0.00113, $p=0.007$) and boundary share (+0.00284, $p=0.004$) show smaller positive gaps. Table V replicates the result at delivery level with +0.0122. Of all our estimates, this is the only one that is positive across several channels and of a size a slow surface process could produce.

The same confounds that spoiled the second-new-ball test return, because the side batting again is selected. Table V imposes one restriction at a time on the same 1.67 million Test deliveries, with standard errors clustered by match.

TABLE V
*Stress-testing the across-innings Test contrast (dot-ball share, delivery level)*
| Design | Matches | Coef. | SE | p |
| All matches | 922 | +0.0122 | 0.0028 | <0.001 |
| + follow-on & decl. | 922 | +0.0068 | 0.0029 | 0.020 |
| Without follow-on | 828 | +0.0091 | 0.0029 | 0.002 |
| With follow-on | 94 | +0.0390 | 0.0085 | <0.001 |
| Repeated innings | 828 | +0.0036 | 0.0024 | 0.135 |
| Second vs own first | 828 | +0.0035 | 0.0024 | 0.137 |

Rows marked without a follow-on use only the matches that had none. The "+ follow-on & decl." row adds follow-on and declaration indicators, each interacted with spin.

Three restrictions shift the number. The first is follow-on status: the contrast is 4.3 times larger in the 94 matches with a follow-on than in the 828 without one. A follow-on comes after a heavy lead, and the side batting again has just been dismissed cheaply, which is the Section VI selection problem at innings scale. The second is declaration pressure: interacting follow-on and declaration indicators with spin cuts the contrast by 44%, and such pressure is widespread, with a third of second innings and half of fourth innings starting after a declaration. The third is self-comparison: without a follow-on the innings alternate, so a side's second innings can be set against its own first, with match × team fixed effects absorbing the batting side. That estimate is +0.0035 (SE 0.0024, $p=0.14$), roughly a third of the headline, with a 95% interval of [−0.001, +0.008].

Even the strict design is not an experiment. Third innings often set up a declaration and fourth innings are chases, so the batting side is trying to do different things in the two observations, and the match-state controls cannot capture intent. We therefore do not call +0.0035 the surface effect. Most of the headline is composition and selection. The strict interval rules out +0.0107 and +0.0122 but includes zero, so a smaller surface effect, up to about 0.008, is still possible.

The data run out here. Over 20 to 50 overs the surface changes little, and composition is not the reason the within-innings estimator fails: its term is negative in ODI and Test and only 1% in T20. Attribution is the problem. Spell stage, field changes and batter adaptation can each generate the same coefficient, which does not survive across innings and buys at most 0.04% out of sample. A relative style gradient describes how the game is played, not what the surface is doing.

## VIII. An Audit for Learned Pitch Features

Six checks follow. All are cheap on ball-by-ball data, and each targets one of the failure modes above.

1. Centre the permutation null. Randomise the regressor inside the unit, refit and report the null mean. A mean that is a non-trivial share of the observed coefficient means the p-value is not a test of zero. Our null mean matches the observed T20 runs coefficient and is twenty-one times the wicket coefficient. Impose the null and resample residuals with a cluster-level wild bootstrap.

2. Report the estimate by phase. Wear should not flip sign between phases at the same ball age. If it does, call the estimate a mixture, not a rate.

3. Trim innings boundaries. The first and last overs have the most extreme style mix and can produce an entire runs effect on their own.

4. Keep the unit fixed and inspect the sample. Estimate the effect within a unit that spans the boundary, and give it separately where no such unit is available. Our aggregate jump is +1.5 points; without a continuing bowler it is +4.9 points, and with one it is zero. Every surviving result deserves this test; applied to the across-innings contrast, it cuts +1.1 points to +0.35.

5. Test persistence and prediction. Correlate the innings-level estimate between the innings of a match, and measure the out-of-sample gain.

6. Report the smallest detectable effect. Give $2.80×SE$ beside every null. In our data the threshold runs from 0.0004 per over for within-innings designs to 2.3 points for the continuing-bowler comparison, a span of two orders of magnitude that separates a null which excludes wear from one which does not.

## IX. Threats to Validity

None of this can be validated against soil moisture, hardness or grass cover, since those measurements are not public. Every result therefore concerns what play reveals, not the pitch itself. A further 22.6% of deliveries have no resolved style and are excluded; if that misclassification tracks over number, the gradient is biased. Keeping only the 1,491 bowlers with at least 300 legal balls leaves the dot-ball result intact, which bounds the problem without solving it.

The second new ball changes four things at once: the ball, the bowler, the field and the batter's intent. The within-bowler design takes out the bowler but leaves the tactics. Table IV shows that the sample restriction carries almost all of the result, so we treat it as evidence against a ball-condition bonus, not as a causal effect. The 2011 ODI rule also altered powerplay timing and field restrictions, and the T20 control does not absorb those changes.

The strict across-innings design fixes the batting side but not the match situation, and the state controls miss strategic intent. With the sign of the bias unknown, we report an unresolved bound. Twelve coefficients come from four outcomes and three formats; dot-ball share is primary because it is the only outcome with a consistent sign, and the others are reported without correction.

## X. Conclusion

Reading wear off ball-by-ball data appeals because it needs no equipment. The trouble is that the data contain no clean variation in the thing being measured. Phase, ball condition, bowler selection and batter adaptation all blend into what looks like wear, and our tests isolate only one of them.

The most useful result is negative: the natural experiment fails. A second new ball lifts the aggregate pace dot rate by 1.5 percentage points, by 4.9 points where the attack turns over and by zero where a seamer continues. A boundary that sharp can be pure selection. The smooth gradient is a different object. The exact decomposition puts 1% of the T20 coefficient on composition and a negative share in ODI and Test. As a description of how the relative effectiveness of spin and pace changes with ball age, the coefficient is real and precise. As surface wear it fails: it reverses by phase, ignores a halving of the rate at which the ball ages, and does not carry across innings.

Anyone reporting within-innings wear should publish these audits with the estimate, or say plainly that the number describes a mixture of play. The across-innings contrast is four times larger where a follow-on occurred, drops 44% once declaration pressure is controlled, and keeps a third of its headline size when each side is compared with itself. The 6.8 million deliveries pin down how spin and pace change with ball age; they cannot pin down why.

Collecting more of the same data will not settle the question. The variation that identifies wear—two comparable innings by one side, on one surface, with one objective—is scarce, because declarations, follow-ons and chases all react to the state of the game. It would take neutral first-class fixtures, repeated matches at a single venue, or instrumented surfaces of the kind used in [1]–[4] as validation. Until that exists, a ball-by-ball pitch-wear index should come with an upper bound and the audit behind it, not a point estimate.

## References

[1] W. A. Adams, S. W. Baker, D. M. James, and R. J. Young, "Measuring and modelling the bounce and pace of County Championship cricket pitches," *International Turfgrass Society Research Journal*, vol. 10, pp. 1021–1026, 2005.

[2] D. M. James, M. J. Carré, and S. J. Haake, "The playing performance of county cricket pitches," *Sports Engineering*, vol. 7, no. 1, pp. 1–14, 2004.

[3] D. M. James, M. J. Carré, and S. J. Haake, "Predicting the playing character of cricket pitches," *Sports Engineering*, vol. 8, no. 4, pp. 193–207, 2005, doi: 10.1007/BF02844162.

[4] R. H. Crowther, A. D. Gorman, W. A. Spratford, M. G. Sayers, and A. Kountouris, "Examining environmental constraints in sport: Spin characteristics of two cricket pitches with contrasting soil properties," *European Journal of Sport Science*, vol. 20, no. 8, pp. 1005–1012, 2020, doi: 10.1080/17461391.2019.1691269.

[5] J. D. Connor, W. H. Sinclair, A. S. Leicht, and K. Doma, "Analysis of cricket ball type and innings on state level cricket batter's performance," *Frontiers in Psychology*, vol. 10, art. 2347, 2019, doi: 10.3389/fpsyg.2019.02347.

[6] Y. Pandey, "Does the 'good length, outside off' wicket hotspot survive match context? A calibrated ball-tracking model for Twenty20 cricket, with a recency null and a validated where-to-bowl tool," in *Proc. 14th Int. Congr. Sport Sciences Research and Technology Support (icSPORTS)*, 2026, pp. 163–170, doi: 10.5220/0015306800004981.

[7] B. Morley and D. Thomas, "An investigation of home advantage and other factors affecting outcomes in English one-day cricket matches," *Journal of Sports Sciences*, vol. 23, no. 3, pp. 261–268, 2005.

[8] G. Sood and D. Willis, "Fairly random: The impact of winning the toss on the probability of winning," arXiv:1605.08753, 2016.

[9] S. Chakraborty et al., "Cricket data analytics: Forecasting T20 match winners through machine learning," *International Journal of Knowledge-Based and Intelligent Engineering Systems*, vol. 28, no. 1, pp. 73–92, 2024, doi: 10.3233/KES-230060.

[10] S. A. A. Shah, Q. Zaman, D. Wasim, J. Allohibi, A. A. Alharbi, and M. Shabbir, "Optimal model for predicting highest runs chase outcomes in T-20 international cricket using modern classification algorithms," *Alexandria Engineering Journal*, vol. 114, pp. 588–598, 2025.

[11] M. Bhatnagar and M. Bhatnagar, "Analyzing key factors influencing IPL cricket scores using explainability and multimodal data," *Journal of Quantitative Analysis in Sports*, vol. 21, no. 3, pp. 253–267, 2025, doi: 10.1515/jqas-2025-0006.

[12] C. de Chaisemartin and X. D'Haultfœuille, "Two-way fixed effects estimators with heterogeneous treatment effects," *American Economic Review*, vol. 110, no. 9, pp. 2964–2996, 2020.

[13] R. A. Fisher, *The Design of Experiments*. Edinburgh, U.K.: Oliver & Boyd, 1935.

[14] P. R. Rosenbaum, *Observational Studies*, 2nd ed. New York, NY, USA: Springer, 2002.

[15] S. Athey and G. W. Imbens, "The econometrics of randomized experiments," in *Handbook of Econometrics*, vol. 1, Amsterdam, The Netherlands: Elsevier, 2017, pp. 73–140.

[16] G. W. Imbens and T. Lemieux, "Regression discontinuity designs: A guide to practice," *Journal of Econometrics*, vol. 142, no. 2, pp. 615–635, 2008.

[17] A. C. Cameron, J. B. Gelbach, and D. L. Miller, "Robust inference with multiway clustering," *Journal of Business & Economic Statistics*, vol. 29, no. 2, pp. 238–249, 2011.

[18] M. Bertrand, E. Duflo, and S. Mullainathan, "How much should we trust differences-in-differences estimates?" *Quarterly Journal of Economics*, vol. 119, no. 1, pp. 249–275, 2004.

[19] Cricsheet. Ball-by-ball cricket data archive. [Online]. Available: https://cricsheet.org

[20] International Cricket Council. "David Richardson answers your questions." 4 October 2011. [Online]. Available: https://www.icc-cricket.com/news/david-richardson-answers-your-questions

[21] International Cricket Council. "Amendments to playing conditions take effect from 1 October." 6 April 2010. [Online]. Available: https://www.icc-cricket.com/news/amendments-to-playing-conditions-take-effect-from-1-october
