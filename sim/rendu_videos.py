"""
rendu_videos.py — rejoue les politiques entraînées hors écran et enregistre, pour chaque étape :
une vidéo MP4, une image (-poster.jpg) et une planche de 4 images (-sequence.jpg).

Usage (depuis sim/) :
  python rendu_videos.py                              # toutes les étapes, dans videos/
  python rendu_videos.py --sortie videos --force 3    # dossier de sortie, force des poussées (N)
  python rendu_videos.py --etapes 03-marche           # une seule étape
  python rendu_videos.py --ffmpeg C:\\chemin\\ffmpeg.exe

Il faut ffmpeg : sur le PATH, via --ffmpeg, ou le paquet imageio-ffmpeg (pip install imageio-ffmpeg).
Pour une nouvelle étape, ajouter une ligne à ETAPES (module d'env, classe, checkpoint, options de reset).
"""
import argparse
import importlib
import os
import pickle
import shutil
import subprocess
import sys
import traceback

import mujoco
import numpy as np
from PIL import Image
from stable_baselines3 import PPO

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
L, H = 960, 540          # taille de la vidéo
FPS = 50                 # 1 pas de contrôle = 0,02 s

ETAPES = [
    # nom, module d'env, classe, checkpoint (None = commandes au hasard), kwargs env, options reset, pas max,
    # poussées {pas: angle en degrés dans le repère du robot, 0 = vers l'avant}
    ("01-sans-apprentissage", "marche_env_v15", "MarcheEnv", None, {}, {"cmd": (0.12, 0, 0)}, 150, {}),
    ("02-relevage", "getup_env", "GetupEnv", "runs/getup_zero_c/final.zip", {}, {"depart": "dos"}, 350, {}),
    ("03-marche", "marche_env_v16", "MarcheEnv", "runs/marche_v16/ppo_106000000_steps.zip", {}, {"cmd": (0.12, 0, 0)},
     400, {}),
    ("04-equilibre-poussees", "equilibre_env_v8", "MarcheEnv", "runs/equilibre_v8/ppo_110000016_steps.zip",
     dict(dr=False, poussees_auto=False), None, 450, {90: 0.0, 190: 180.0, 290: 90.0, 380: 270.0}),
]


def trouver_ffmpeg(chemin):
    if chemin:
        return chemin
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg introuvable : installez-le, passez --ffmpeg, ou pip install imageio-ffmpeg")


def stats_normalisation(z):
    """Fichier VecNormalize qui accompagne un checkpoint."""
    b = os.path.basename(z)
    if b == "best_model.zip":
        return os.path.join(os.path.dirname(z), "best_vecnormalize.pkl")
    if b == "final.zip":
        return os.path.join(os.path.dirname(z), "vecnormalize.pkl")
    return z.replace("ppo_", "ppo_vecnormalize_").replace(".zip", ".pkl")


def charger_politique(z):
    model = PPO.load(z, device="cpu", custom_objects={"learning_rate": 1e-4, "lr_schedule": lambda _: 1e-4})
    with open(stats_normalisation(z), "rb") as f:
        vn = pickle.load(f)
    mu, sd, clip = vn.obs_rms.mean, np.sqrt(vn.obs_rms.var + vn.epsilon), getattr(vn, "clip_obs", 10.0)
    return lambda o: model.predict(np.clip((o - mu) / sd, -clip, clip).astype(np.float32), deterministic=True)[0]


def filmer(etape, sortie, ffmpeg, force_n):
    nom, module, classe, z, kw, options, pas_max, poussees = etape
    env = getattr(importlib.import_module(module), classe)(**kw)
    m, d = env.m, env.d
    m.vis.global_.offwidth = max(L, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(H, m.vis.global_.offheight)
    politique = charger_politique(z) if z else None
    rng = np.random.default_rng(3)
    obs, _ = env.reset(seed=3, options=options) if options is not None else env.reset(seed=3)

    rendu = mujoco.Renderer(m, H, L)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING      # la caméra suit le torse
    cam.trackbodyid = env.torse
    cam.distance, cam.azimuth, cam.elevation = 0.62, 140.0, -12.0
    vis = mujoco.MjvOption()

    mp4 = os.path.join(sortie, nom + ".mp4")
    enc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{L}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "slow", "-movflags", "+faststart", mp4],
                           stdin=subprocess.PIPE)
    images, force, chute, reste_poussee = [], np.zeros(3), None, 0
    for t in range(pas_max):
        if t in poussees:                              # poussée de 0,1 s sur le torse
            R = d.xmat[env.torse].reshape(3, 3)
            a = np.radians(poussees[t])
            force = R @ np.array([force_n * np.cos(a), force_n * np.sin(a), 0.0])
            force[2] = 0.0
            reste_poussee = 5
        if poussees:
            d.xfrc_applied[env.torse, :3] = force if reste_poussee > 0 else 0.0
            reste_poussee = max(0, reste_poussee - 1)
        a = politique(obs) if politique else rng.uniform(-1, 1, env.action_space.shape)
        obs, _, term, _, _ = env.step(np.asarray(a, dtype=np.float32))
        rendu.update_scene(d, cam, vis)
        img = rendu.render()
        enc.stdin.write(img.tobytes())
        images.append(img)
        if term and chute is None:
            chute = t
        if chute is not None and t - chute > 40:      # garder 0,8 s après la chute
            break
    enc.stdin.close()
    enc.wait()

    Image.fromarray(images[min(len(images) - 1, int(len(images) * 0.55))]).save(
        os.path.join(sortie, nom + "-poster.jpg"), quality=85)
    idx = np.linspace(0, len(images) - 1, 4).astype(int)
    Image.fromarray(np.concatenate([images[i] for i in idx], axis=1)).resize((L * 2, H // 2)).save(
        os.path.join(sortie, nom + "-sequence.jpg"), quality=85)
    print(f"{nom}: {len(images)} images ({len(images) / FPS:.1f} s), "
          f"chute {'non' if chute is None else f'à {chute / FPS:.1f} s'}, x final {float(d.qpos[0]):.2f} m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--sortie", default="videos")
    ap.add_argument("--etapes", nargs="*", help="noms des étapes à filmer (toutes par défaut)")
    ap.add_argument("--force", type=float, default=5.0, help="force des poussées en N (v8 : 100 %% jusqu'à 6 N)")
    ap.add_argument("--ffmpeg", default=None)
    args = ap.parse_args()

    os.chdir(ICI)                                      # les checkpoints sont relatifs à sim/
    os.makedirs(args.sortie, exist_ok=True)
    ffmpeg = trouver_ffmpeg(args.ffmpeg)
    for etape in ETAPES:
        if args.etapes and etape[0] not in args.etapes:
            continue
        try:
            filmer(etape, args.sortie, ffmpeg, args.force)
        except Exception:
            print(f"{etape[0]}: ERREUR\n{traceback.format_exc()}")
