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

## Status (19/12/2026)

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
- **Getting up v2** (`getup_env_v2.py`, `train_getup_v2.py`, 19/12/2026): retrained from scratch with the real servo
  model, on the training server (`serveur/`). See [Getting up v2](#getting-up-v2) below.

## Simulation progress

| | |
|---|---|
| Getting up from the back, without arms (`runs/getup_zero_c`) | ![getup](docs/img/relevage.jpg) |
| Walking, v16 with the real servo model, 0.12 m/s command | ![walk](docs/img/marche.jpg) |
| Balance, v8, four 5 N pushes | ![balance](docs/img/equilibre.jpg) |

Regenerate these videos and images with `python sim\rendu_videos.py` (needs ffmpeg).
Training checkpoints (`sim/runs/`, ~800 MB) are not in the repository.

## Getting up v2

The first get-up policy (`getup_env.py`) was trained with an estimated servo (kp 25, 2.2 N·m, whole 20 ms delays)
and used the neck as a lever. Version 2 starts from scratch with everything learned since, plus ideas from three
recent papers:

| | Where it comes from |
|---|---|
| Measured STS3215 model (BAM), 4–14 ms latency, physical randomisation (voltage, hot motor, gains, inertia, friction, masses, floor, calibration) | servo bench, balance v8 / walking v16 |
| Neck fixed in its rest pose, 10 leg actions | design decision (14/12) |
| Action = joint-target **velocity** (target += a·v_max·20 ms, kept within 0.2 rad of the measured angle): smooth by construction | FRASA (Rhoban, 2024) |
| **Vertical help** on the torso (60 % of the weight) only once the torso is fairly upright, −5 % per successful get-up down to 0 | HoST (RSS 2025), like the balance "training wheels" |
| **Speed bound** β: 4 rad/s at the start, −0.01 per success down to 2.4 rad/s, so the final motion is calm | HoST action rescaler |
| Weak regularisation first (discover a way up), strong later (smooth, low torque) | HumanUP (RSS 2025) two-stage idea |
| Starts: on the back, front, side, any orientation, a real fall from standing (push), and 10 % standing | FRASA, HoST, HumanUP |
| Asymmetric actor-critic (actor: 3 noisy frames; critic: true height, torso speed, feet, contacts, help, robot draw) | balance v7 |
| Left/right mirror preference and symmetric normalisation | walking v14 |
| Safety for the real robot: head/torso impact penalty above 15 N, torque above 3 N·m (heating), power, hips near neutral | earlier get-up runs |

Success = standing (torso at 90 % of the rest height, upright, both feet flat, still) for 0.5 s within 8 s.
Every 5 M steps the run is tested without help on 20 nominal and 20 randomised falls (`tests.txt`, TensorBoard `test/*`).

```bash
# on the server (see serveur/README.md)
bash serveur/installer.sh
bash serveur/lancer_getup_v2.sh          # 100 M steps, 4 environments, in tmux (~1 day on the i5-6500)
```

```powershell
# on the laptop, after copying sim/runs/getup_v2 back
python voir_getup_v2.py --zip runs/getup_v2/best_model.zip
python eval_getup_v2.py --zip runs/getup_v2/best_model.zip
```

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
- Getting up v2 (real servo, from scratch): `getup_env_v2.py`, `train_getup_v2.py`, `eval_getup_v2.py`,
  `voir_getup_v2.py`. Training server setup and launch: `serveur/` (`installer.sh`, `lancer_getup_v2.sh`, README).
- Getting up v1 (estimated servo): `getup_env.py`, `train.py`, `eval_getup.py`, `live_getup.py`, `pose_editor.py`,
  `sequence.py`.
- Walking: `marche_env*.py` (v16 = real servo), `train_marche*.py`, `eval_marche.py`, `voir_marche.py`,
  `piloter.py` (keyboard or gamepad), `politique_sym.py` (left/right symmetry preference), `choix_env.py`.
- Balance under pushes: `equilibre_env*.py` (v8 = real servo), `train_equilibre.py`, `eval_equilibre.py`,
  `voir_equilibre.py`, `suivre_equilibre.py` (watch a run while it trains), `politique_asym.py` (asymmetric
  actor-critic), `ablation_dr.py`, `demos_pas.py` + `imitation_pas.py` (recovery-step demonstrations).
- Terrain and arena: `playground.py` + `terrain_playground.py` (slopes, steps, bumps, banked ground),
  `arene.py` + `arene_cartes.py` (generated maps with obstacles and traps).
- Self-collision checks on the exact CAD meshes: `collisions.py`, `voir_collisions.py`, `rapport_collisions.py`.
- Videos for the portfolio: `rendu_videos.py`.

Python packages: `sim/requirements.txt`. Scripts and comments are in French. Run them from `sim/`, for example:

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
5. Finish get-up v2 on the server, then write the on-robot supervisor (balance / walking / get-up).
