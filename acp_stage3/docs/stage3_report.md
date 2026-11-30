# Stage 3 report — ELF3 ACP with LiDAR

## Scope

Stage 3 extends the reference-tracking ACP policy (Stage 1/2) to procedural goal-reaching terrains.
Half of the environments follow the repaired competition reference (0.4 m entry, 1.0 m high platform,
0.4 m exit, with right-hand support on ascent/descent); the other half start on procedurally generated
terrains with a reachable goal and no reference motion.

## Model

- 29-DoF ELF3, 50 Hz control, 15 s goal episodes.
- ACP world model + contact planner + tracker; the planner predicts contacts for 9 bodies.
- LiDAR: simulated Livox Mid-360 height map, 10 Hz, 5 cm cells; 19-sphere self-occlusion.
- The world model and critic use the privileged exact height scan; the tracker/planner use the LiDAR map.

## Terrains

The full bank has 11 types × 10 levels × 16 instances: `stairs_up`, `stairs_down`, `walled_stairs`,
`stairs_17_30`, `platform` (legacy 0.10–0.40 m), `climb`, `gap`, `stepping_stones`, `balance_beam`,
`pallets`, and `high_platform` (0.50–0.70 m).

For competition-focused runs the bank is restricted to:

```text
high_platform, stairs_up, stairs_down, stairs_17_30
```

## Results

Run: 768 environments, 30k iterations, `goal_frac=0.5`, learning rate 8e-5.

| metric | value |
|---|---:|
| success (400 goal episodes) | 88.5% |
| fall | 7.8% |
| `stairs_17_30` success | 100% (all 10 levels) |
| `high_platform` 0.6/0.7 m zero-shot | success |
| reference `sim_r` / `term` | 0.893 / 0.02 |

Per-type: stairs_up 95%, stairs_down 55%, walled_stairs 85%, stairs_17_30 100%, platform 100%,
climb 97%, gap 80%, stepping_stones 82%, balance_beam 93%, pallets 97%.

## Known limitations

- Goal terrains have no wrist-support reward: the policy climbs 0.6/0.7 m platforms with feet/legs and
  does not reproduce the reference's hand support. The reference group still has that behavior.
- `stairs_down`, `gap`, and `stepping_stones` are the weak spots.
- The LiDAR mount/extrinsics are an assumption (`torso_link` + `(0.02, 0, 0.40)`, 60° down); replace
  with measured TF when available.
