# Kitchen latent maps: Slow SVReg vs frozen V-JEPA 2.1

8286 frames from 160 held-out episodes (every 5th env step). Slow SVReg checkpoint at step 10000. Readouts: ridge, fit on half of the held-out episodes, R^2 on the other half.

| | Slow SVReg (384) | V-JEPA 2.1 mean (1024) | V-JEPA 2.1 4x4 grid (16384) | pixels 16x16 (256) |
|---|---|---|---|---|
| jaggedness J (1 = smooth) ↓ | 1.23 | 5.69 | 5.27 | 4.41 |
| cost-to-goal ρ ↑ | 0.29 | 0.57 | 0.58 | 0.48 |
| eff. dim | 1.96 | 8.25 | 9.57 | 7.84 |
| R² arm joints | 0.77 | 0.94 | 0.98 | 0.92 |
| R² gripper | 0.39 | 0.72 | 0.80 | 0.65 |
| R² bottom burner | 0.67 | 0.80 | 0.84 | 0.58 |
| R² top burner | 0.58 | 0.81 | 0.90 | 0.43 |
| R² light switch | 0.45 | 0.98 | 0.99 | 0.92 |
| R² slide cabinet | 0.76 | 1.00 | 1.00 | 1.00 |
| R² hinge cabinet | 0.33 | 0.62 | 0.65 | 0.61 |
| R² microwave | 0.99 | 1.00 | 1.00 | 1.00 |
| R² kettle pos | 0.78 | 0.89 | 0.95 | 0.81 |
| R² kettle quat | 0.32 | 0.65 | 0.77 | 0.38 |
