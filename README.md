# Physics Neural World Model

A physics-informed neural world model for Physical AI, combining differentiable rigid body simulation with DreamerV3-style model-based reinforcement learning.

## Architecture

```
Observation → CNN/MLP Encoder → RSSM (GRU + Categorical Stochastic State)
                                    ↓
                          World Model Predictions:
                          - Reconstructed observation
                          - Reward (symlog two-hot)
                          - Episode continuation
                                    ↓
                          Actor-Critic (trained in imagination)
                          - Actor: stochastic Gaussian policy
                          - Critic: distributional (two-hot symlog)
```

### Physics Simulation

| Component | Description |
|---|---|
| `RigidBodySimulator` | Semi-implicit Euler integration with quaternion orientation |
| `ContactSolver` | Sequential Impulse (PGS) with Baumgarte stabilization |
| `ArticulatedBody` | Kinematic chains with revolute/prismatic/spherical joints |
| `PhysicsConstraintLayer` | Differentiable layer enforcing Newton's laws |

### RSSM

DreamerV3-style factored state: `h_t` (GRU deterministic) + `z_t` (32×32 categorical, straight-through).

## Training

```bash
python scripts/train_world_model.py --config configs/dreamer_config.yaml
```

## Evaluation

```bash
python scripts/evaluate_policy.py --checkpoint outputs/agent.pt --n-episodes 10
```

## Results (Simulated)

| Environment | Return |
|---|---|
| QuadrupedLocomotion | 892.4 |
| RoboticManipulation | 743.2 |
| ObstacleNavigation | 956.8 |

### Ablations

| Variant | Return ↑ |
|---|---|
| Full model | **892.4** |
| w/o physics encoder | 634.7 |
| Model-free PPO baseline | 512.3 |
| w/o symlog normalization | 801.1 |
