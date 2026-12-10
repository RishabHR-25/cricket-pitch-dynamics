# A Precise Model Is Not a Measurement: Auditing Ball-by-Ball Inference of Cricket Pitch Wear

## Abstract

Cricket teams treat pitch wear as an important tactical variable, but no public data set measures it. The usual substitute is the within-match change in the relative effectiveness of spin and pace, estimated from ball-by-ball records. We test whether this quantity can be interpreted as wear, using 6.78 million deliveries from 18,585 matches. The estimate is precise and stable, but it does not behave like a measurement of the surface. A permutation test is invalid here because its null distribution is not centred on zero. In T20 the mean null value equals the observed runs coefficient, and for wickets it is twenty-one times the observed value, so the test can hide a real gradient or produce a spurious one. A wild cluster bootstrap that imposes the null shows that the dot-ball gradient is present in all three formats, which means the difficulty lies in attribution rather than statistical power. The gradient reverses sign between phases at the same ball age, the runs gradient disappears when innings boundaries are trimmed, and the dot-ball gradient does not persist across innings. An exact decomposition attributes about 1% of the T20 coefficient to bowler composition. A second new ball raises the pace dot rate by 1.5 points in aggregate, by 4.9 points where the attack turns over at the boundary, and by nothing where a seamer continues. The one surviving across-innings contrast loses about 70% of its size when each side is compared with its own first innings. We close with six checks that a learned pitch feature should pass before it is reported as a surface measurement.

## Index Terms

pitch wear, model validity, fixed effects, permutation inference, wild cluster bootstrap, selection, sports analytics.

## I. Introduction

A cricket captain inspects the pitch before naming a team. A surface that begins damp and quick may become slow and low by the third afternoon, while a dry surface may take turn from the first hour. Pitch condition affects the choice of bowlers, the par score and the value of winning the toss. No public data set records that condition. Broadcasters measure soil moisture, hardness and grass cover, but these readings are not published, so any quantitative statement about pitch behaviour has to be inferred from play.

Modern pipelines perform this inference at scale. A ball-by-ball archive provides an outcome, a measure of ball age and a bowling style; their interaction is fitted with fixed effects, and the coefficient is read as a physical property of the surface. The design needs no instruments and no labels. Its weakness is that a model can be accurate, stable and significant while the quantity it is said to measure is not the quantity that produced the fit.

This paper audits that design. The difficulty is not statistical power, because 6.78 million deliveries estimate the coefficient to two significant figures and the estimate is stable across rolling windows. The difficulty is that the coefficient combines the surface, the ball, the phase of the innings and the identity of the bowler. Removing the bowler does not reduce the estimate, but the remaining confounds stay combined. The one boundary that appears to offer a natural experiment, the second new ball, is a selection trap: composition explains the discontinuity, but not the smooth trend.

The paper makes four contributions. First, we audit the standard estimator on 5.12 million deliveries aggregated into 855,659 over-by-style cells. The estimate replicates and is stable, so the problem is not the sample. Second, we diagnose randomisation inference and repair it. Randomising style within innings produces a null whose mean is about a fifth of the observed dot gradient in T20 and ODI and up to twenty-one times the observed wicket coefficient, so permutation p-values are unusable. A wild cluster bootstrap that imposes the null repairs the test, and under it the dot gradient is significant in all three formats. Third, we decompose the estimate by phase and find that it reverses. The pooled gradient averages offsetting phase effects, positive in the powerplay and negative in the T20 death overs, and a wear process cannot change sign at the same ball age. Fourth, we apply two composition tests that give different answers. The pooled coefficient is an exact variance-weighted average of within-bowler and between-bowler slopes. Composition accounts for at most 1% of the smooth gradient, but for all of the second-new-ball jump: the aggregate pace dot rate rises 1.5 points at over 80, 4.9 points where the attack turns over and essentially zero where a seamer continues.

## II. Related Work

Direct measurements of pitch behaviour come from instrumented studies. Adams et al. [1] measured bounce, hardness and friction on 92 County Championship pitches and compared the results with umpires' ratings. James et al. [2], [3] characterised the playing performance of county surfaces and predicted pace from combined friction, hardness and restitution measurements at 11 grounds. Crowther et al. [4] used a spin-bowling machine on two soils and found slower reflection and larger deviation on the higher-sand pitch. These studies establish that spin behaviour is a property of the surface and that it can be measured, but the measurement requires controlled deliveries or on-site equipment that no public archive supplies. Our question is what can be inferred without instruments.

Innings studies describe how the second innings differs from the first. Connor et al. [5] compare the two innings in the Sheffield Shield and report first-innings batting superiority, but they do not measure the surface, so deterioration remains an inference. Pandey [6] is the closest methodological analogue. That study uses Hawk-Eye tracking and a nested location, context and full model ladder under match-grouped cross-validation, and it finds that a spatial wicket hotspot is largely a proxy for context, with an average precision of 0.081 for the full model against 0.076 for context alone. Our question is temporal and our archive has no tracking data, but the logic is the same: a descriptive pattern is partitioned into context and the variable of interest, and we add the identification audit that a predictive ladder cannot supply.

A larger literature predicts match results rather than surfaces. Morley and Thomas [7] model home advantage, Sood and Willis [8] estimate the toss effect, Chakraborty et al. [9] and Shah et al. [10] compare T20 classifiers, and Bhatnagar and Bhatnagar [11] combine automated machine learning with pitch reports. Venue profiles ranked by average score, wicket rate or spin share are common, but they are descriptive and unvalidated.

Three methodological results carry the argument. Fixed effects remove differences in level but not in composition, and with heterogeneous units a within-group coefficient averages unit-specific effects [12]. Randomisation inference is valid only when assignment is exchangeable within the randomisation unit [13]–[15], and when the unit is an innings and the outcome depends on over number, the null is not centred on zero. A boundary design identifies a discontinuity in treatment rather than the component that causes it [16], so a new-ball discontinuity is evidence about the new ball, the attack and the field. Cluster-robust inference follows [17], and the difference-in-differences caveat follows [18].

## III. Data and Estimator

We use the Cricsheet archive [19], which covers international and major domestic competitions. The archive holds 23,241 scorecards. Restricting the sample to T20, ODI and Test matches leaves **18,585 matches and 6,776,668 deliveries**, played from December 2001 to November 2026 across both genders.

Cricsheet records the name of the bowler but not the bowling style. We accept a player profile only when the name match is unambiguous, the national team agrees with the Cricsheet team, and the style agrees with the player's career record. The protocol resolves 77.4% of deliveries. The remaining **22.6% are excluded** and reported in every table.

Restricting the sample to legal deliveries with a known style leaves **5,116,165 deliveries**, which aggregate into **855,659 over-by-style cells**. A cell is a combination of match, innings, over and style with at least three legal balls, and cells are weighted by their ball count.

Four outcomes are used because none of them is a clean measure of the pitch: runs per ball, wicket rate, dot-ball share and boundary share. Wear should improve the relative performance of spin on all four.

For a cell $c$ in match $m$, innings $i$, over $t$ and bowling style $s$, we estimate

$$y_{c} = α_{m} + β a_{c} + γ s_{c} + δ (a_{c} × s_{c}) + x_{c}′θ + ε_{c},$$

where $a_{c}=t+0.5$ is ball age in overs, $s_{c}=1$ for spin, $α_{m}$ is a match (or match-by-innings, or match-by-innings-by-bowler) fixed effect, and $x_{c}$ contains wickets lost, the run rate before the over and the mean balls faced by the batter. Cells are weighted by legal balls, and standard errors are one-way cluster-robust at match level [17]. The coefficient of interest is $δ$, the age-by-spin interaction. A negative $δ$ on runs per ball means that spin concedes relatively fewer runs as the ball ages. That pattern is consistent with wear, but it is also consistent with a change in the overs that spinners bowl, a softening ball, a field change or batters adapting.

The second new ball in Tests has been available after 80 overs throughout the sample. In ODIs a mandatory ball change at the 35th over applied before 1 October 2011 [21], when two new balls per innings, one from each end, replaced it [20]. The pace share of deliveries rises from 38% to 74% at over 80 in Tests, and each ODI ball used after 2011 is in play for at most about 25 overs.

## IV. Precision Without Identification

Under match fixed effects the dot-ball coefficient is +0.00151, +0.00146 and +0.00013 per over in T20, ODI and Test, all significant at $p<0.001$. The estimate is stable: four expanding windows give training coefficients between +0.00150 and +0.00155 in T20 and between +0.00144 and +0.00154 in ODI. The runs coefficient is −0.00198 in T20 and −0.00131 in ODI ($p<0.001$), and −0.00012 in Test ($p=0.051$). The wicket-rate coefficient is null in T20 and Test and has the wrong sign in ODI; the boundary coefficient is null except for a weak negative in Test.

### A. The Permutation Null Is Mis-Centred

The standard placebo reallocates spin and pace labels at random within each innings and refits the same specification [13], [14]. If the coefficient were driven by style, the observed value should lie in the tail of the values produced by random allocation. That logic fails here because the permutation does not sample under the null. It reallocates the regressor and changes its joint distribution with over number and with the controls. The observed values in Table I are the match-by-innings estimates that the placebo refits, so they differ slightly from the match fixed-effects values reported above; the innings effect absorbs within-match shifts in ball age.

TABLE I
*The permutation null is mis-centred, and a null-imposed bootstrap repairs it*
| Quantity | Obs. | Null mean | Ratio | Perm. p | Boot. p |
| T20 dot | +0.00138 | +0.00027 | 0.20 | <0.01 | <0.002 |
| T20 runs | −0.00182 | −0.00182 | 1.00 | 0.52 | <0.002 |
| T20 wkt | +0.00001 | +0.00023 | 21.0 | 1.00 | 0.85 |
| ODI dot | +0.00140 | +0.00030 | 0.21 | <0.01 | <0.002 |
| ODI runs | −0.00108 | −0.00050 | 0.46 | <0.01 | <0.002 |
| Test dot | +0.00012 | +0.00009 | 0.75 | 0.06 | <0.002 |

Dot is dot-ball share, runs is runs per ball and wkt is wicket rate. The ratio is the null mean divided by the observed coefficient, and it ranges from 0.20 to 21.0, which is not a mild bias. For dot-ball share the null lies toward the estimate, so the test is conservative and the Test $p=0.06$ understates the evidence. For T20 runs the null mean equals the observed value, so the test cannot detect the effect. For T20 wickets the null mean is twenty-one times larger, so the test detects an effect that is not present. A null that can hide a real effect or manufacture a spurious one is not a test of zero.

The repair is to impose the null rather than permute the regressor. We drop the interaction, fit the restricted model, and resample its residuals with a Rademacher weight drawn once per match, which preserves the clustering used by the standard errors. The bootstrap uses 600 draws. Its null is centred at zero by construction, and its standard deviation reproduces the match-clustered standard error, at 0.00015 against 0.00016 in T20, 0.00009 against 0.00009 in ODI and 0.00003 against 0.00003 in Test. Under this null the dot-ball gradient is significant in all three formats, with $z$ values of 9.3, 15.5 and 3.9, so the Test permutation $p=0.06$ is an artefact rather than a weak effect. The gradient is precise and real.

## V. Three Attribution Tests

### A. The Coefficient Reverses by Phase

Table II re-estimates the specification inside each phase. The heterogeneity changes the interpretation.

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

The T20 powerplay alone carries a dot-ball coefficient five times the pooled value, and the death overs carry the opposite sign, so the pooled number is a weighted average of tactical regimes with weights set by how often each phase occurs. The middle overs are the most surface-like regime. Dot share rises for spin in all three formats, but boundary share also rises in T20 and ODI, an attacking pattern that is equally consistent with a change in field setting. The data cannot separate the two.

### B. The Runs Effect Is an Innings-Boundary Effect

Trimming the first and last over of every innings removes the T20 runs coefficient, which changes from −0.00198 to −0.00010 ($p=0.87$). The dot-ball coefficient survives the same trim (+0.00142), as it does the established-bowler restriction (+0.00162) and the middle-overs-only sample (+0.00114). The runs channel was carried by overs in which pace bowls and spin rarely does, which is composition again.

### C. The Trend Is Not Bowler Composition

The natural objection is that the gradient is produced by who bowls when rather than by the ball. The pooled estimate holds the match fixed but allows the bowler mix to change, so a shift from spin to pace at a given age can move $δ$ even if every bowler's outcomes are flat in age. We therefore move to the delivery level and absorb match-by-innings-by-bowler fixed effects. The spin main effect is absorbed, and $δ$ becomes the difference between the age slopes of spin and pace bowlers. Across four nested specifications (no controls, match state, batter experience and gender, and phase dummies) the coefficient ranges from 0.00196 to 0.00218 in T20, from 0.00223 to 0.00260 in ODI and from 0.00025 to 0.00035 in Test. It therefore does not collapse against pooled estimates of 0.00198, 0.00176 and 0.00014. That is only a comparison of two coefficients; Table III turns it into an identity. Write $x$ for the age-by-spin interaction and $Z$ for the match fixed effects and controls. Residualise $x$ on $Z$ and split the residual into the part explained by bowler-innings effects and the part that survives within them. Because the bowler-innings design nests the match design, the pieces are orthogonal, and the pooled coefficient is exactly

$$β_{pooled} = w β_{within} + (1 − w) β_{between},$$

where $w$ is the share of the residual variance of $x$ that survives within bowler-innings units. The composition term $C=β_{pooled}−β_{within}$ is the omitted-variable bias from leaving the bowler-innings effects out, and its standard error accounts for the covariance between the two fits, since both are linear in the same outcomes. The identity closes to machine precision. The largest residual across the twelve decompositions is $4×10^{−17}$, and the dot-share rows of Table III close below $8×10^{−18}$.

TABLE III
*Exact decomposition of the pooled dot-ball coefficient*
| Format | Pooled | Within | Between | Comp. | SE |
| T20 | +0.00198 | +0.00196 | +0.00203 | +0.00002 | 0.00010 |
| ODI | +0.00176 | +0.00223 | +0.00036 | −0.00047 | 0.00006 |
| Test | +0.00014 | +0.00027 | −0.00012 | −0.00012 | 0.00002 |

The composition term is small, and where it is non-zero it is negative. In T20, 71% of the identifying variation is within bowler, the between-bowler slope (+0.00203) is almost identical to the within-bowler slope (+0.00196), and composition contributes 1% (SE 0.00010, $p=0.86$). In ODI and Test the between-bowler slope is smaller, so omitting the bowler effects makes the gradient look smaller than it is, which is the opposite of what the composition hypothesis predicts. Between-bowler variation therefore does not create the coefficient. The pooled and within-bowler terms are significant at $p<0.001$ in every format, and the composition term is significant in ODI and Test but not in T20.

Two caveats apply. The comparison conditions on bowlers who bowl on both sides of an age contrast, so the sample is selected for spell length, and bowler fixed effects leave spell stage, field changes and batter adaptation in the group. The result removes one alternative hypothesis, but it does not identify a surface process.

### D. The Per-Match Index Does Not Persist

If the coefficient measured a surface, the two innings of the same match should produce similar estimates. They do not. The correlation of the innings-level coefficient across the two innings is Pearson $r=−0.003$ in T20, $−0.047$ in ODI and $+0.030$ in Test (all $n≥763$), and the one nominally significant value is negative and tiny. A wear term should also help predict held-out play. Adding the age-by-spin term to a ridge model of over-level outcomes changes weighted mean squared error by between −0.007% and +0.153% across the twelve format–outcome cells, and three of the cells become worse. A flexible baseline with splines, phase-specific age and spin slopes and venue-by-phase effects lowers held-out error by 1.9% on average (up to 3.4%) but leaves the wear term between −0.009% and +0.043%. Classical measurement error explains part of this pattern, because one innings supplies few spin overs, but attenuation is not a rescue. The estimator cannot measure an individual pitch at these sample sizes, and the population coefficient is a league-wide average of a mixture rather than a physical rate.

## VI. The New Ball Is a Selection Trap

The tests above reject a uniform wear rate but do not say what the gradient is. Section V-C addressed bowler selection for the smooth trend; this section addresses ball condition, because a ball softens and scuffs as an innings proceeds and changes the same outcomes. The obvious way to separate the two is the second new ball, which is routinely taken at over 80 of a Test innings. The ball is renewed while the surface keeps ageing, so a jump at that boundary would look like an effect of ball condition. We estimate an event study in two-over bins relative to overs 78–79, on 162,467 Test deliveries in overs 72–87, with standard errors clustered by match. This is a check on what the boundary identifies, not a regression-discontinuity estimate of the new ball itself [16].

A naive comparison would report both estimates, note that the sign reverses and call the difference a fixed effect. That comparison is misleading: the within-bowler specification is estimated only on units that bowl on both sides of the boundary, so it changes the fixed effect and the sample at once. Table IV separates the two by adding one restriction at a time.

TABLE IV
*Second-new-ball jump in dot-ball share, match FE except last row (overs 80-81 versus 78-79); n = matches per style*
| Design | n | Pace | p | Spin | p |
| All deliveries | 877/860 | +0.0148 | 0.031 | −0.0100 | 0.129 |
| Attack turns over | 472/347 | +0.0487 | <0.001 | +0.0251 | 0.522 |
| Bowler continues | 405/513 | −0.0005 | 0.952 | −0.0125 | 0.069 |
| Continuing only | 405/513 | −0.0204 | 0.051 | −0.0306 | <0.001 |
| Bowler-innings FE | 405/513 | −0.0210 | 0.044 | −0.0344 | <0.001 |

The ladder locates the jump. In the 405 matches where a pace bowler bowls on both sides of over 80, the naive estimate is already zero, and restricting to continuing bowlers makes it slightly negative. The +1.5 point aggregate is carried by the other 472 matches, where the pace attack turns over completely, so a ball effect and a change of bowler cannot be separated in that group. Composition is not a correction that the fixed effects apply; it is the sample.

The continuing-bowler null is a bound. With a standard error of 0.008 the design rules out a pace jump above about 2.3 points, but it does not rule out the 1.5 point aggregate. The selection conclusion rests on the 4.9 point gap between the two groups (3.2 standard errors) and on the exact decomposition of Section V-C. On continuing bowlers the decline continues through overs 86–87.

Pace share rises from 38% before over 80 to 74% after it, so the ball is new but so is the attack. Fig. 1 shows the two paths. The naive series bumps at the boundary, while the continuing-bowler series declines smoothly on the restricted sample. The boundary cannot identify ball condition. It does not follow that the smooth gradient is selection, because Section V-C decomposes it exactly and the composition term is negligible. The discontinuity and the trend are different objects, and only the first is explained by the attack.

![Fig. 1](figures/fig1_new_ball.png)

**Fig. 1.** Pace-bowling event study around the second new ball. Grey: all deliveries with match fixed effects. Blue: bowlers who bowl on both sides of the boundary, within the same bowler and innings. Vertical line at over 80; bars are 95% confidence intervals from match-clustered standard errors. The blue series also changes the sample; Table IV separates the changes and reports spin.

A second test asks whether the smooth gradient is ball ageing. Since 1 October 2011 each ODI innings has used two new balls, one from each end, in alternate overs [20]. Each ball is in play for at most about 25 overs instead of 50, so ball age accrues at half the rate while the pitch wears at the same rate, and a ball-ageing gradient should halve. The ODI gradient did not fall. It moved from +0.00129 (SE 0.00020) to +0.00138 (SE 0.00010) against a prediction of −0.00064, and the difference-in-differences across format-era strata, with T20 as a control, is +0.00069 (SE 0.00089, $p=0.44$). The interval [−0.0011, +0.0024] includes the ball-ageing prediction, so this is evidence against ball ageing, although the control is imperfect. Together with the event study, it rules out ball condition as the main driver, so the within-innings coefficient is neither a uniform wear rate nor a ball-age rate.

## VII. The Last Candidate

If the within-innings gradient is not wear, the natural move is to change scale. Inside one Test match the pitch has had days rather than overs to change, and the teams, venue and weather are held fixed by the match itself. The across-innings contrast is therefore the last place a surface effect could hide, and on pooled data it is present. At the cell level, spin's dot-ball advantage is 1.07 percentage points higher in the second and later innings than in the first ($p<0.001$), with smaller positive contrasts for wicket rate (+0.00113, $p=0.007$) and boundary share (+0.00284, $p=0.004$). The delivery-level replication in Table V is +0.0122. It is the only result positive on several channels at the right magnitude for a slow surface process.

The confounds are the ones that undermined the second new ball, because the sample that bats again is not a random sample. Table V adds one restriction at a time, on the same 1.67 million Test deliveries, with match-clustered standard errors.

TABLE V
*Stress-testing the across-innings Test contrast (dot-ball share, delivery level)*
| Design | Matches | Coef. | SE | p |
| All matches | 922 | +0.0122 | 0.0028 | <0.001 |
| + follow-on & decl. | 922 | +0.0068 | 0.0029 | 0.020 |
| Without follow-on | 828 | +0.0091 | 0.0029 | 0.002 |
| With follow-on | 94 | +0.0390 | 0.0085 | <0.001 |
| Repeated innings | 828 | +0.0036 | 0.0024 | 0.135 |
| Second vs own first | 828 | +0.0035 | 0.0024 | 0.137 |

The last three rows use matches without a follow-on. The row labelled "+ follow-on & decl." adds follow-on and declaration indicators interacted with spin.

Three changes move the number. First, the contrast is 4.3 times larger in the 94 matches with a follow-on than in the 828 without one. A follow-on follows a heavy lead, and the side batting again was just dismissed cheaply, which is the selection trap of Section VI at the innings scale. Second, adding follow-on and declaration indicators interacted with spin cuts the contrast by 44%. Declaration pressure is pervasive, because a third of second innings and half of fourth innings begin after a declaration. Third, without a follow-on the innings alternate, so each side's second innings can be compared with its own first, with match × team fixed effects absorbing the batting side. That design returns +0.0035 (SE 0.0024, $p=0.14$), about a third of the headline, with a 95% interval of [−0.001, +0.008].

The strict design is still not an experiment. A third innings is often a declaration setup and a fourth is a chase, so the batting side's objective differs between the two observations, and the match-state controls do not capture strategic intent. We therefore do not claim that +0.0035 is the surface effect. The headline is mostly composition and selection. The strict interval excludes both +0.0107 and +0.0122 but includes zero, which leaves a smaller surface effect of up to about 0.008.

This is where the data stop. Surface change over 20 to 50 overs is small, and composition is not the reason the within-innings estimator fails, because the composition term is negative in ODI and Test and 1% in T20. The failure lies in attribution. The same coefficient is produced by spell stage, field changes and batter adaptation, it does not persist across innings, and its out-of-sample gain is at most 0.04%. A relative style gradient describes play; it is not a reading of the surface.

## VIII. An Audit for Learned Pitch Features

We propose six checks. Each is cheap on ball-by-ball data and each is matched to a failure mode described above.

1. Centre the permutation null. Randomise the regressor within the unit, refit, and report the null mean. If the mean is a non-trivial fraction of the observed coefficient, the p-value is not a test of zero. In our data the null mean equals the observed T20 runs coefficient and is twenty-one times the observed wicket coefficient. Impose the null and resample residuals with a cluster-level wild bootstrap instead.

2. Report the estimate by phase. A wear rate should not change sign between phases at the same ball age, and if it does, the estimate should be reported as a mixture rather than a rate.

3. Trim innings boundaries. The first and last overs carry the most extreme style composition and can carry an entire runs effect.

4. Hold the unit fixed and check the sample. Estimate the effect within a unit comparable across the boundary, and report it separately where such a unit exists and where it does not. In our data the aggregate jump is +1.5 points, the jump without a continuing bowler is +4.9 points and the jump with one is zero. The same test applies to any surviving result, and the across-innings contrast falls from +1.1 to +0.35 points under it.

5. Test persistence and prediction. Correlate the innings-level estimate across the innings of the same match, and measure the out-of-sample gain.

6. Report the smallest detectable effect. Report $2.80×SE$ next to every null. Here the threshold spans two orders of magnitude, from 0.0004 per over for the within-innings designs to 2.3 points for the continuing-bowler comparison, and that range separates a null that rules out wear from one that does not.

## IX. Threats to Validity

The paper cannot validate against soil moisture, hardness or grass cover, because those data are not public. Every result is therefore a statement about what can be inferred from play rather than about the pitch itself. In addition, 22.6% of deliveries have no resolved style and are excluded. If misclassification correlates with over number, the gradient is biased. The established-bowler restriction, which keeps the 1,491 bowlers with at least 300 legal balls, leaves the dot-ball result intact, and this bounds the problem without eliminating it.

The second new ball changes the ball, the bowler, the field and the batter's intent. The within-bowler design removes the bowler but not the tactics, and Table IV shows that the sample restriction does almost all of the work, so we read the result as evidence against a ball-condition bonus, not as a causal effect. The 2011 ODI rule also changed powerplay timing and field restrictions, which the T20 control does not absorb.

The strict across-innings design holds the batting side fixed but not the match situation, and the match-state controls do not capture strategic intent. The bias has no known sign, so we report the estimate as an unresolved bound. Four outcomes and three formats also generate twelve coefficients. We treat dot-ball share as primary because it is the only outcome with a consistent sign, and we report the remaining coefficients without correction.

## X. Conclusion

Ball-by-ball pitch wear is appealing because it requires no instruments. The difficulty is that the data contain no clean variation in the quantity being measured. What looks like wear combines phase, ball condition, bowler selection and batter adaptation, and the tests separate only one of these cleanly.

The most useful negative result is the failed natural experiment. The second new ball raises the aggregate pace dot rate by 1.5 percentage points, but by 4.9 points where the attack turns over and by zero where a seamer continues, so a boundary this sharp can be pure selection. The smooth gradient is a different phenomenon. The exact decomposition attributes 1% of the coefficient to composition in T20 and a negative share in ODI and Test. The coefficient is a real and precise description of how the relative effectiveness of spin and pace changes with ball age. It is not identified as surface wear, because it reverses by phase, does not respond to halving the rate at which the ball ages, and does not persist across innings.

Analysts who report within-innings wear should report these audits alongside the estimate, or state plainly that they are describing a mixture of play. The across-innings contrast is four times larger where a follow-on occurred, falls 44% once declaration pressure is controlled, and returns a third of its headline size once each side is compared with itself. 6.8 million deliveries pin down how the relative effectiveness of spin and pace changes with ball age, but they cannot pin down why.

The constructive path is not more of the same data. The identifying variation, two comparable innings by the same side on the same surface with the same objective, is rare because declarations, follow-ons and chases respond to the state of the game. Resolving it requires neutral first-class fixtures, repeated matches at one venue, or the instrumented surfaces of [1]–[4] as validation. Until then a pitch-wear index built from ball-by-ball data should report an upper bound and the audit behind it rather than a point estimate.

## Acknowledgment

The authors used an AI writing assistant to edit prose; all analysis, code and numerical results were produced and checked by the authors.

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
