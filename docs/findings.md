# Findings and interpretation limits

The full run contains 2,220 initial nominal scenarios, 2,161 valid nominal scenarios and 100 preselected explanation scenarios. Both methods produced 21,000 mask records over 2,100 input realizations. All sixteen primary K=5 condition-by-method contrasts had positive mean excess loss and rejected their exact sign-test null after joint Holm correction, conditional on clean-correct unchanged decisions.

This does not establish that explanations fail before predictions: all eight conditions fail H4's aggregate at-most-5% flip-rate screen. RQ3 exposed subgroup counts 5 and 13 are below the inference guardrail. Clean MLP accuracy exceeds GATv2. PG masks can be empty, and proximity does not outperform the architectural field reference. No universal method/predictor superiority or physical causal validity is claimed. Bootstrap intervals condition on the selected predictor and realized explanation fits. One feeder and one explained checkpoint limit transfer.

The contribution is a bounded paired explanation-evaluation study. See docs/research_questions.md for the unchanged questions and results/full_run/tables/ for the actual values and denominators. Only the completed full run supplies scientific numbers; no reduced or failed-run results are pooled with it.
