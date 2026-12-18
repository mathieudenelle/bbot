# Bbot: a small biped robot that learns to get up, walk and keep its balance

Bbot is a personal project: a ~30 cm, two-legged robot whose movements are learned in simulation with
reinforcement learning (MuJoCo + PPO), then meant to be transferred to the real robot (sim-to-real).
It is inspired by small robots such as the Disney BDX and the Open Duck Mini.

| CAD (Fusion 360) | First printed leg (17/12/2026) |
|---|---|
| ![cad](docs/img/cao.jpg) | ![leg](docs/img/jambe.jpg) |

| | |
|---|---|
| Size / mass | ~30 cm, ~1.1 kg target |
| Joints | 12: 5 per leg (hip yaw, roll, pitch, knee, ankle) + 2 for the neck (fixed for now) |
| Actuators | Feetech STS3215 12 V bus servos |
| Brain | Raspberry Pi (Zero 2 W or 5, not decided) + BNO085 IMU |
| Power | FPV LiPo 3S (XT60), 5 V regulator for the Pi |
| CAD | Fusion 360, PETG parts, TPU soles |
| Budget | 300 to 400 € |

## Status (18/12/2026)

- **CAD**: both legs done; the first leg is printed and assembled. Torso in progress.
- **Servo bench**: one STS3215 measured on a test bench (`sim/banc_servo.py`, data in `sim/banc/`).
  Turning off the firmware acceleration profile (register 86 = 0) and setting P = D = 64 cuts the dead time from
  ~50 ms to ~19 ms (rise ~55 ms, max speed ~5.1 rad/s). Under load: ~45 N·m/rad stiffness, 0.66° backlash,
  2.4–2.8 A peaks. Regenerative braking pushed the bus to 19.4 V on a lab supply, so a ≥ 1000 µF capacitor is required.
- **Servo model in simulation** (`sim/servo_sts3215.py`): the STS3215 12 V model identified by Rhoban
  ([BAM](https://github.com/Rhoban/bam)), which matches the bench, with 4–14 ms latency and physical randomisation
  (battery voltage, resistance, gains, inertia, friction).
- **Balance** (`equilibre_env_v8.py`, `runs/equilibre_v8/ppo_110000016_steps.zip`): 98 % success on the nominal robot,
  96 % on randomised robots; 100 % up to 6 N pushes, failures only at 7–8 N, mostly forward.
- **Walking** (`marche_env_v16.py`, `runs/marche_v16/ppo_106000000_steps.zip`): 0.96 / 1 nominal, 0.91 randomised,
  no fall without pushes; remaining weak point: pushes during fast or sideways walking.
- **Rough terrain** (`playground.py`): the flat-ground walking policy handles a 3° slope and 0.5 cm steps,
  but stops at 6° and falls at 1 cm. Next: terrain curriculum.

## Simulation progress

| | |
|---|---|
| Getting up from the back, without arms (`runs/getup_zero_c`) | ![getup](docs/img/relevage.jpg) |
| Walking, v16 with the real servo model, 0.12 m/s command | ![walk](docs/img/marche.jpg) |
| Balance, v8, four 5 N pushes | ![balance](docs/img/equilibre.jpg) |

Regenerate these videos and images with `python sim\rendu_videos.py` (needs ffmpeg).
Training checkpoints (`sim/runs/`, ~800 MB) are not in the repository.

## Electrical architecture

```
LiPo 3S ─ fuse ─ switch ─┬─ 12 V distribution + 1000 µF ─ STS3215 servo chains
                         └─ 5 V regulator ─ Raspberry Pi
Raspberry Pi ─ USB ─ servo bus adapter (FE-URT-2)
Raspberry Pi ─ I2C / SPI ─ BNO085 IMU
```

## Repository layout

- `cad/test/`: first Fusion 360 export test.
- `sim/cad/`: Fusion 360 export of the robot (`export_bbot/` script, meshes, `bbot.json`).
- `sim/fusion_to_sim.py`: builds the MuJoCo model `proto_v5.xml` from the CAD export.
- `sim/proto_v2.xml` … `proto_v5.xml`, `jambes*.xml`: successive simulation models.
- Real servo: `banc_servo.py` (bench: configuration, step responses, load tests), `banc/` (measurements),
  `servo_sts3215.py` (shared actuator model).
- Getting up: `getup_env.py`, `train.py`, `eval_getup.py`, `live_getup.py`, `pose_editor.py`, `sequence.py`.
- Walking: `marche_env*.py` (v16 = real servo), `train_marche*.py`, `eval_marche.py`, `voir_marche.py`,
  `piloter.py` (keyboard or gamepad), `politique_sym.py` (left/right symmetry preference), `choix_env.py`.
- Balance under pushes: `equilibre_env*.py` (v8 = real servo), `train_equilibre.py`, `eval_equilibre.py`,
  `voir_equilibre.py`, `suivre_equilibre.py` (watch a run while it trains), `politique_asym.py` (asymmetric
  actor-critic), `ablation_dr.py`, `demos_pas.py` + `imitation_pas.py` (recovery-step demonstrations).
- Terrain and arena: `playground.py` + `terrain_playground.py` (slopes, steps, bumps, banked ground),
  `arene.py` + `arene_cartes.py` (generated maps with obstacles and traps).
- Self-collision checks on the exact CAD meshes: `collisions.py`, `voir_collisions.py`, `rapport_collisions.py`.
- Videos for the portfolio: `rendu_videos.py`.

Scripts and comments are in French. Run them from `sim/`, for example:

```powershell
cd sim
python playground.py
python voir_equilibre.py --run runs/equilibre_v8 --pas 110000016
python piloter.py --run runs/marche_v16
```

## Next steps

1. Finish the torso CAD (low centre of mass, removable battery), then put the real masses in the simulation.
2. Print the pelvis and check the joint ranges on the real parts.
3. Measure the real IMU noise and latency, then run the policies on the Raspberry Pi (numpy inference).
4. Train walking on rough terrain (curriculum).
