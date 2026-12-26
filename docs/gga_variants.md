# GGA experiment variants

This integration retains the legacy ERM_GGA algorithm and adds a shared
Completion/V4 implementation derived from the supplied history.

All experiments use `--algorithm ERM_GGA` for GGA variants. The flags below
select methods; they are configuration recipes, not reconstructed historical
shell commands.

| Method | Additional flags |
| --- | --- |
| Legacy GGA | `--gga_variant legacy --fold_seed_protocol sequential` |
| Mean+Global | `--gga_variant completion --gga_similarity_target mean` |
| LC-GGA-Min | `--gga_variant completion --gga_perturbation_mode layerwise` |
| Min+Global | `--gga_variant completion` |
| V4 EMA+Budget | `--gga_variant v4 --gga_ema_beta 0.9 --gga_budget_min 128 --gga_budget_max 250` |
| NoEMA+Budget | `--gga_variant v4 --gga_ema_beta 0 --gga_budget_min 128 --gga_budget_max 250` |
| EMA+FixedBudget | `--gga_variant v4 --gga_ema_beta 0.9 --gga_budget_min 250 --gga_budget_max 250` |
| Beta07/Beta099 | V4 with `--gga_ema_beta 0.7` / `0.99` |

For historical R18 runs, also set `--dataset PACS --steps 5001
--checkpoint_freq 50 --batch_size 48 --resnet18 True
--resnet_dropout 0.5 --lr 3e-5 --weight_decay 1e-4 --swad False
--neighborhoodSize 1e-5 --start_step 100 --end_step 200 --na 250
--trial_seed 0 --deterministic`. Set the data directory and seed explicitly.
For the rho sweep, substitute the historical rho value. Omitting
`--test_envs` runs all four folds. Legacy ERM uses `--algorithm ERM` with
the legacy sequential-fold protocol.

The auto fold protocol is sequential for legacy and reset for Completion/V4.
Target evaluation is still logged at checkpoints, as in the historical code.
Use source-validation `train_out` to select the checkpoint, never target accuracy.
`iid (target all)` reports complete-target accuracy at the source-selected
checkpoint. `last (target all)` is a fixed-last-checkpoint description.
No full-target metric is emitted in debug mode because evaluation is truncated.

This patch adds diagnostic fields and does not assert bitwise full-training
reproduction. The historical training-time source, environment and logs
remain the evidence for already completed runs.

## Layerwise scale policies

The default `--gga_layer_scale_policy historical` retains the exact historical
clip-then-normalize order. Its final scales may exceed the pre-normalization
bounds. This is intentional for historical experiment traceability, not a claim
that the final scales are bounded.

For a new, explicitly different experiment choose
`--gga_layer_scale_policy bounded`. It contracts deviations toward one,
preserving their mean and order while enforcing the requested bounds (up to
floating-point tolerance). Historical LC-GGA results must not be attributed to
this new policy. No new accuracy results are claimed for it.

For a short GPU smoke test, use ResNet-18, batch size 4, `--debug`,
`--swad False --start_step 0 --end_step 2 --na 3` and, for V4,
`--gga_budget_min 1 --gga_budget_max 3`. Debug outputs are not formal results.
