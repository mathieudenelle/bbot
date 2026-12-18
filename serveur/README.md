# Training server

The training runs headless on the home server (Ubuntu Server, Intel i5-6500 4 cores, 32 GB RAM, no GPU).
MuJoCo runs on the CPU, so the number of cores sets the speed: about 2 environments per core.

## 1. Install (once)

On the server (over SSH, through the home WireGuard VPN):

```bash
git clone https://github.com/mathieudenelle/bbot.git
cd bbot
bash serveur/installer.sh
```

The script installs `python3-venv`, `tmux` and `htop`, creates `.venv/` with PyTorch (CPU build), MuJoCo,
Gymnasium, stable-baselines3 and TensorBoard, then runs the get-up environment for 1000 steps and prints its speed.

If `pip` cannot find a wheel for the system Python (too new for PyTorch or MuJoCo), use Python 3.12 through
[uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r sim/requirements.txt
```

## 2. Train get-up v2

```bash
cd bbot && git pull
bash serveur/lancer_getup_v2.sh            # from scratch, 100 M steps, 2 envs per core
```

Training runs in a `tmux` session, so it keeps going after you disconnect.

| | |
|---|---|
| Watch the console | `tmux attach -t getup` (leave with Ctrl+B then D) |
| Log | `tail -f sim/runs/getup_v2/train.log` |
| Periodic tests (every 5 M steps) | `cat sim/runs/getup_v2/tests.txt` |
| TensorBoard | `http://<server-address>:6006` from the laptop (VPN), or `ssh -L 6006:localhost:6006 user@server` then `http://localhost:6006` |
| Stop | `tmux attach -t getup` then Ctrl+C (the last 5 M checkpoint stays) |
| Resume | `RESUME=runs/getup_v2/ppo_60000000_steps.zip STEPS=40000000 bash serveur/lancer_getup_v2.sh` |
| CPU load | `htop` (all cores should be near 100 %) |

Useful TensorBoard curves: `releve/tous` (share of episodes that end standing), `releve/temps_s`,
`releve/choc_max_N` (head/torso impacts), `curriculum/aide` (vertical help, should reach 0),
`curriculum/beta` (speed limit, should reach 0.6), `test/reussite_nominal` and `test/reussite_dr`.

## 3. Bring the results back to the laptop

Checkpoints are not in git (`sim/runs/` is ignored). From the laptop (PowerShell, OpenSSH is built into Windows):

```powershell
cd C:\Users\mat79\Documents\AI\biped-robot\sim
scp -r user@server:bbot/sim/runs/getup_v2 runs/
python voir_getup_v2.py --zip runs/getup_v2/best_model.zip
```

Or test without a window directly on the server:

```bash
cd bbot/sim && source ../.venv/bin/activate
python eval_getup_v2.py --zip runs/getup_v2/best_model.zip
python eval_getup_v2.py --run runs/getup_v2 --tous 60      # every checkpoint from 60 M steps on
```

## Notes

- `tensorboard --bind_all` listens on every interface of the server: fine behind the home router and VPN,
  do not forward port 6006 to the internet.
- The i5-6500 has no hyper-threading: 8 environments on 4 cores is a good start; if `htop` shows idle cores,
  try `ENVS=12`.
