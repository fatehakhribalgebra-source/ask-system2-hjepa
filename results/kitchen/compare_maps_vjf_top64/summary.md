# Kitchen latent maps: Slow SVReg vs frozen V-JEPA 2.1

8286 frames from 160 held-out episodes (every 5th env step). Slow SVReg checkpoint at step 10000. Readouts: ridge, fit on half of the held-out episodes, R^2 on the other half.

| | Slow SVReg vjepa_frozen (384) | V-JEPA 2.1 frozen 2x2 grid | pixels 16x16 (256) |
|---|---|---|---|
| jaggedness J (1 = smooth) ↓ | 2.77 | 5.54 | 4.41 |
| cost-to-goal ρ ↑ | 0.51 | 0.57 | 0.48 |
| eff. dim | 10.00 | 9.12 | 7.84 |
| R² arm joints | 0.92 | 0.97 | 0.92 |
| R² gripper | 0.71 | 0.78 | 0.65 |
| R² bottom burner | 0.66 | 0.84 | 0.58 |
| R² top burner | 0.54 | 0.89 | 0.43 |
| R² light switch | 0.86 | 0.98 | 0.92 |
| R² slide cabinet | 0.99 | 1.00 | 1.00 |
| R² hinge cabinet | 0.64 | 0.66 | 0.61 |
| R² microwave | 1.00 | 1.00 | 1.00 |
| R² kettle pos | 0.84 | 0.93 | 0.81 |
| R² kettle quat | 0.51 | 0.76 | 0.38 |
