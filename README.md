# Bbot: a small biped robot that learns to get up, walk and keep its balance

Bbot is a personal project: a ~30 cm, two-legged robot whose movements are learned in simulation with
reinforcement learning (MuJoCo + PPO), then meant to be transferred to the real robot (sim-to-real).
It is inspired by small robots such as the Disney BDX and the Open Duck Mini.

| | |
|---|---|
| Size / mass | ~30 cm, ~1.1 kg target |
| Joints | 12: 5 per leg (hip yaw, roll, pitch, knee, ankle) + 2 for the neck |
| Actuators | Feetech STS3215 12 V bus servos |
| Brain | Raspberry Pi 5 + BNO085 IMU |
| Power | LiPo 3S 850 mAh (two packs used in turn), Mini560 5 V buck for the Pi |
| CAD | Fusion 360 |
| Budget | 300 to 400 € |

## Simulation progress

| | |
|---|---|
| Getting up from the back, without arms (`runs/getup_zero_c`) | ![getup](docs/img/relevage.jpg) |
| Walking, v15, 0.12 m/s command (`runs/marche_v15`) | ![walk](docs/img/marche.jpg) |
| Balance under 3 N pushes, v6 (`runs/equilibre_v6`) | ![balance](docs/img/equilibre.jpg) |

Regenerate these videos and images with `python sim\rendu_videos.py` (needs ffmpeg).
Training checkpoints (`sim/runs/`, ~800 MB) are not in the repository.

## Electrical architecture

```
LiPo 3S ─ 20 A fuse ─ switch ─┬─ 12 V distribution ─ STS3215 servo chains
                              └─ 5 V buck (Mini560) ─ Raspberry Pi 5
Raspberry Pi 5 ─ USB ─ servo bus adapter (FE-URT-2)
Raspberry Pi 5 ─ I2C / SPI ─ BNO085 IMU
```

## Repository layout

- `cad/test/`: first Fusion 360 export test.
- `sim/cad/`: Fusion 360 export of the robot (`export_bbot/` script, meshes, `bbot.json`).
- `sim/fusion_to_sim.py`: builds the MuJoCo model `proto_v5.xml` from the CAD export.
- `sim/proto_v2.xml` … `proto_v5.xml`, `jambes*.xml`: successive simulation models.
- Getting up: `getup_env.py`, `train.py`, `eval_getup.py`, `live_getup.py`, `pose_editor.py`, `sequence.py`.
- Walking: `marche_env*.py`, `train_marche*.py`, `eval_marche.py`, `voir_marche.py`, `piloter.py` (keyboard or gamepad),
  `politique_sym.py` (left/right symmetry preference), `choix_env.py`.
- Balance under pushes: `equilibre_env*.py`, `train_equilibre.py`, `eval_equilibre.py`, `voir_equilibre.py`,
  `demos_pas.py` + `imitation_pas.py` (recovery-step demonstrations).
- Self-collision checks on the exact CAD meshes: `collisions.py`, `voir_collisions.py`, `rapport_collisions.py`.

Scripts and comments are in French. Run them from `sim/`, for example:

```powershell
cd sim
python voir_marche.py --run runs/marche_v15 --meilleur --vx 0.12
python voir_equilibre.py --run runs/equilibre_v6 --pas 46000000
python piloter.py --run runs/marche_v15
```

## Next steps

1. Finish the leg CAD in Fusion 360 and order the parts.
2. Measure a real servo and fit the simulation (gains, damping, friction).
3. Run the policies on the Raspberry Pi 5 and measure the sim-to-real gap.
