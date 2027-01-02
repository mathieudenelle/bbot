# Bbot: a small biped robot that learns to get up, walk and keep its balance

Bbot is a personal project: a ~35 cm, two-legged robot whose movements are learned in simulation with
reinforcement learning (MuJoCo + PPO), then meant to be transferred to the real robot (sim-to-real).
It is inspired by small robots such as the Disney BDX and the Open Duck Mini.

| Full robot (CAD, 02/01/2027) | First printed leg (17/12/2026) |
|---|---|
| ![robot](docs/img/robot.png) | ![leg](docs/img/jambe.jpg) |

| | |
|---|---|
| Size / mass | ~35 cm tall, ~1.5 kg (calculated from the CAD, not weighed yet) |
| Joints | 12: 5 per leg (hip yaw, roll, pitch, knee, ankle) + neck pitch + head yaw |
| Actuators | 12 Feetech STS3215 12 V bus servos |
| Brain | Raspberry Pi Zero 2 W + GY-BNO085 IMU |
| Servo board | Feetech FE-URT-2, wired to the Pi's serial pins |
| Power | LiPo 3S (never 4S), pack not chosen yet; Mini560 PRO 5 V regulator for the Pi |
| CAD | Legs in Fusion 360; body, neck and head in CadQuery. PETG parts, TPU soles |
| Printer | Every part fits a 115 × 115 mm bed |
| Budget | 300 to 400 € |

## Status (02/01/2027)

- **CAD**: legs, body, neck and head are designed. Two test plates have been printed and used to set the clearances;
  most body parts are ready to print. The body has not been printed or assembled yet.
  Verdict for each part: [cad/RAPPORT.md](cad/RAPPORT.md). Print order, settings and assembly:
  [cad/IMPRESSION.md](cad/IMPRESSION.md).
- **On-robot code** (`pi/`): walking and getting up are chained by `cerveau.py`, which runs the same code in simulation
  and on the Pi, in plain numpy. So far the servo code only reads; nothing drives the real servos yet.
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
- **Rough terrain**: the flat-ground v16 policy handles a 3° slope and 0.5 cm steps, but stops at 6° and falls at 1 cm.
  v17 (`marche_env_v17.py`) therefore trains blind on 7 terrain types, with the difficulty adapting to each robot.
  It can also be trained on a GPU (`marche_gpu.py`, MuJoCo Warp).
- **Getting up**: v5 succeeds 99 % of the time on flat ground (slopes up to 3°) but can get stuck on slopes and steps.
  v6 (`getup_env_v6.py`) trains on that terrain. The method started with [v2](#getting-up-v2).

The simulation model (`proto_v6.xml`) predates the latest CAD changes: run `sim/corps_vers_sim.py` before any new training.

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
LiPo 3S ─ 15 A fuse ─ FE-URT-2 terminal block ─┬─ capacitor (≥ 1000 µF)
                                               ├─ left leg servos
                                               ├─ right leg, neck and head servos
                                               └─ Mini560 PRO (5 V) ─ Raspberry Pi
Raspberry Pi ─ UART (/dev/serial0) ─ FE-URT-2
Raspberry Pi ─ SPI ─ BNO085 IMU
```

**Before connecting the Pi:** set the FE-URT-2 switch to **3V3** and check its TXD/RXD pins with a multimeter, then check
that the regulator gives 5 V. A USB adapter is used instead of the serial pins when one is plugged in.
Wiring, cable lengths and colours: [cad/corps/CABLAGE.md](cad/corps/CABLAGE.md).

## Repository layout

- `cad/corps/`, `cad/tete/`: body, neck and head (CadQuery source, STEP and print-ready STL files).
- `cad/eprouvettes/`: small test prints for fits, screws and inserts, with the results.
- `cad/verif/`, `cad/verif.py`: automatic checks (geometry, assembly, collisions, strength, slicing).
- `cad/assemblage Bbot.step`: leg assembly. `cad/test/`: first Fusion 360 export test.
- `pi/`: code for the Raspberry Pi: servo reading, IMU, walking and get-up policies.
- `sim/cad/`: Fusion 360 export of the robot (`export_bbot/` script, meshes, `bbot.json`).
- `sim/fusion_to_sim.py`: builds the MuJoCo model `proto_v5.xml` from the CAD export.
- `sim/corps_vers_sim.py`: adds the CadQuery body, neck and head to it (`proto_v6.xml`).
- `sim/proto_v2.xml` … `proto_v6.xml`, `jambes*.xml`: successive simulation models.
- Real servo: `banc_servo.py` (bench: configuration, step responses, load tests), `banc/` (measurements),
  `servo_sts3215.py` (shared actuator model).
- Getting up v2 (real servo, from scratch): `getup_env_v2.py`, `train_getup_v2.py`, `eval_getup_v2.py`,
  `voir_getup_v2.py`. Training server setup and launch: `serveur/` (`installer.sh`, `lancer_getup_v2.sh`, README).
- Getting up v3 to v6: `getup_env_v3.py` … `getup_env_v6.py`, with matching `train_getup_*`, `exam_getup_*` files.
- Walking and getting up chained: `enchainement.py`. Jumping: `saut_env.py`, `train_saut.py`, `voir_saut.py`.
- Getting up v1 (estimated servo): `getup_env.py`, `train.py`, `eval_getup.py`, `live_getup.py`, `pose_editor.py`,
  `sequence.py`.
- Walking: `marche_env*.py` (v16 = real servo, v17 = rough terrain),
  `marche_gpu.py` (GPU), `postures.py` (direct gesture search), `train_marche*.py`, `eval_marche.py`, `voir_marche.py`,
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

1. Print the body, neck and head, and check the shell fit with `plateau_joints` first.
2. Bench-test the electronics: 3.3 V serial level, 5 V regulator, then servo and IMU reading on the Pi.
3. Choose the battery, print its tray, then assemble the robot and check the joint ranges by hand.
4. Put the final masses and shapes in the simulation (`corps_vers_sim.py`) and retrain.
5. Measure the real IMU noise and latency, add servo commands to the Pi code, then try the policies on the robot.
