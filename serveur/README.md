# Training server

Headless Ubuntu Server 26.04 at home, reached over SSH (`ssh daniel@192.168.0.46` on the LAN, WireGuard from
outside). Currently the test bench: i5-6500 (4 cores, no hyper-threading), 16 GB. MuJoCo + PPO run on the CPU,
so cores set the speed: 4 environments, about 1,000–1,500 steps/s (the laptop does 2,500–3,800).

> The test bench's system SSD reports SMART FAILED. Treat it as disposable: code lives in git, and copy
> `sim/runs/getup_v3` to the laptop regularly (section 3).

## 1. Install (once)

```bash
git clone https://github.com/mathieudenelle/bbot.git
cd bbot
bash serveur/installer.sh
```

Installs `build-essential git tmux htop curl` and `uv`, creates `sim/.venv` with Python 3.12 (wheels for
PyTorch/MuJoCo may lag behind the system Python), installs CPU PyTorch, MuJoCo, Gymnasium, stable-baselines3
and TensorBoard, then runs the get-up environment for 1,000 steps and prints its speed.

## 2. Train get-up v3

```bash
cd ~/bbot && git pull
ENVS=16 bash serveur/lancer_getup_v3.sh               # get-up v3, 60 M steps, in tmux (~9 h at 1,800 steps/s)
ENVS=16 STEPS=20000000 bash serveur/lancer_getup_v3.sh   # shorter first run to check it learns (~3 h)
```

| | |
|---|---|
| Console | `tmux attach -t getup` (leave with Ctrl+B then D) |
| Log | `tail -f sim/runs/getup_v3/train.log` |
| Tests every 5 M steps | `cat sim/runs/getup_v3/tests.txt` |
| TensorBoard | http://192.168.0.46:6006 (`tmux attach -t tb`) |
| Stop | `tmux attach -t getup` then Ctrl+C (checkpoints every 5 M steps stay) |
| Resume | `RESUME=runs/getup_v3/ppo_30000000_steps.zip STEPS=70000000 bash serveur/lancer_getup_v3.sh` |
| More envs | `ENVS=6 bash serveur/lancer_getup_v3.sh` if `htop` shows idle cores |

What to watch in TensorBoard: `rew/progres` should climb in the first few million steps, then `rew/debout`
and `releve/tous` (share of episodes ending standing), and `test/reussite_dr` every 5 M steps. `train/std` should
stay at or above `train/std_plancher` (0.25 for the first half of the run, then down to 0.10).

## 3. Copy results to the laptop

PowerShell on the laptop:

```powershell
cd C:\Users\mat79\Documents\AI\biped-robot\sim
scp -r daniel@192.168.0.46:bbot/sim/runs/getup_v3 runs/
python voir_getup_v3.py --zip runs/getup_v3/best_model.zip
```

Test without a window, on the server:

```bash
cd ~/bbot/sim && source .venv/bin/activate
python eval_getup_v3.py --zip runs/getup_v3/best_model.zip
python eval_getup_v3.py --run runs/getup_v3 --tous 60        # every checkpoint from 60 M steps on
```

TensorBoard listens on all interfaces: fine behind the router and VPN, never forward port 6006.
