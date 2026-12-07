# 4. Research Questions

One shared experiment grid (Section 6) answers all seven questions. Each comes with a hypothesis, which is an expectation to be tested; the opposite outcome is a reportable result too.

**RQ1 (measurement noise).** How does test-time measurement noise (3, 6 and 10 percent complex error relative to 1 p.u.) change the explanations of a clean-trained GNN fault localizer, relative to each explainer's own run-to-run variation, for scenarios whose predicted zone does not change?
*Hypothesis H1:* explanation change grows with noise; for at least one explainer it exceeds the clean run-to-run variation at 10 percent, while most predictions stay unchanged.

**RQ2 (PMU loss).** How does the loss of 5, 10 or 15 of the 25 nominal PMUs affect explanation stability, and does the effect depend on how close the lost PMUs are to the faulted bus?
*Hypothesis H2:* explanation change grows with the number of lost PMUs. Per perturbation draw, it is larger when the nearest lost PMU is at most two hops from the faulted bus on the nominal graph, and because prediction accuracy also falls, fewer scenarios remain in the main analysis at high loss.

**RQ3 (feeder reconfiguration).** When the same faults are re-simulated under the two switch reconfigurations of [@P12] and the frozen model receives the updated graph, how much do explanations change compared with predictions?
*Hypothesis H3:* explanations change more for faults in the re-routed section (buses whose path from the source changes under the reconfiguration) than for faults elsewhere, also when the predicted zone is unchanged.

**RQ4 (explanation change versus prediction change).** Does explanation instability track prediction instability, or do explanations change at a different rate from predictions under the same perturbation?
*Hypothesis H4:* there are conditions in which the GATv2 flip rate over all held-out scenario realizations stays at or below 5 percent while, for at least one explainer, the scenario-bootstrap 95 percent interval for D on the primary population lies entirely above zero. This is a descriptive screening criterion fixed in advance. The intervals are not adjusted across the 16 condition-explainer pairs and the threshold applies to the observed flip rate, so it is not a population-level equivalence claim; inferential statements about D rest on the Holm-corrected primary family.

**RQ5 (agreement between explainers).** Do a per-instance and an amortised mask-learning explainer select the same buses for the same scenarios, and how does their agreement change with perturbation type and severity?
*Hypothesis H5:* on clean data, agreement exceeds the random reference but stays below each explainer's agreement with itself, and it decreases as perturbation severity increases.

**RQ6 (topological plausibility).** How close to the faulted bus are the highest-ranked buses, compared with random and degree-based rankings, and does this proximity hold under perturbation?
*Hypothesis H6:* on clean data the explainers rank buses closer to the fault than both reference rankings do, and this advantage shrinks under perturbation, most under high PMU loss.

**RQ7 (sensitivity of conclusions).** Are the main findings of RQ1 to RQ6 robust to the choice of top-K (3, 5 or 10 buses), to explainer randomness (PGExplainer same-fit versus cross-fit comparison, and leave-one-repetition-out recomputation of B and D) and, if time permits, to the trained model seed?
*Hypothesis H7:* the main effects keep their direction across these settings but change in size.

P12 reference: Chen et al., Fault Location in Power Distribution Systems via Deep Graph Convolutional Networks, DOI: https://doi.org/10.1109/JSAC.2019.2951964

## Excerpt context

The section numbers and citation marker in the question/hypothesis block above are retained verbatim from proposal section4; the complete proposal is not part of this software release. Its Section6 experiment grid is described in the public [methods](methods.md) and exact run manifests under results/full_run/manifest/. The P12 reference is resolved to the DOI above. No question or hypothesis was changed for this excerpt.
