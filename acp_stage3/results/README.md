# Results

- `stage3_10terrain_eval_goal.json` — `evaluate_goal` over 11 terrain types × 10 levels × 4 instances
  (the run actually evaluated the 10 types present at training time; `high_platform` was added later
  and was tested separately with the rollout scripts).
- `stage3_train_log.csv` — 30k-iteration training log.
- `stage3_planner_val.csv` — planner validation metrics.

Policy checkpoints and videos are not committed. Attach `last.pt` (216 MB) and the selected replays to
a GitHub Release when one is available.
