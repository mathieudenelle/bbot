from getup_env import GetupEnv, politique_sequence, POSE_DEMI_CHEVALIER, miroir
import time

P1 = dict(perso={'cou_tangage': 2, 'cou_lacet': 4, 'hanche_lacet_G': -1, 'hanche_roulis_G': 1, 'hanche_tangage_G': -6, 'genou_G': 109, 'cheville_G': 68, 'hanche_lacet_D': -1, 'hanche_roulis_D': -3, 'hanche_tangage_D': -9, 'genou_D': 115, 'cheville_D': 69})
P2 = dict(perso={'cou_tangage': -70, 'cou_lacet': -1, 'hanche_lacet_G': -45, 'hanche_roulis_G': 1, 'hanche_tangage_G': -60, 'genou_G': 155, 'cheville_G': -70, 'hanche_lacet_D': 0, 'hanche_roulis_D': 1, 'hanche_tangage_D': -1, 'genou_D': 114, 'cheville_D': 50})
P3 = dict(perso={'cou_tangage': 70, 'cou_lacet': -1, 'hanche_lacet_G': -1, 'hanche_roulis_G': 1, 'hanche_tangage_G': -60, 'genou_G': 155, 'cheville_G': -70, 'hanche_lacet_D': 0, 'hanche_roulis_D': 1, 'hanche_tangage_D': -1, 'genou_D': 114, 'cheville_D': 50})
P4 = dict(perso={'cou_tangage': 70, 'cou_lacet': -1, 'hanche_lacet_G': -1, 'hanche_roulis_G': 1, 'hanche_tangage_G': -92, 'genou_G': 110, 'cheville_G': -9, 'hanche_lacet_D': 0, 'hanche_roulis_D': 1, 'hanche_tangage_D': -15, 'genou_D': 114, 'cheville_D': 50})
DC_G = dict(perso=miroir(POSE_DEMI_CHEVALIER["perso"]))   # pied avant = G

SEQ = [
    (P1, 50),
    (P2, 50),
    (P3, 50),
    (P4, 50),
    (DC_G, 50),
    # ensuite : accroupi -> debout, à ajouter quand ça passe
    (DC_G, 50),
]

env = GetupEnv(render_mode="human")
obs, info = env.reset(options={"depart": "genoux"})
pol = politique_sequence(SEQ)
for _ in range(sum(n for _, n in SEQ)):
    obs, r, *_ = env.step(pol(env, obs))
print("z =", round(env.hauteur(), 3), " vertical =", round(env.verticalite(), 2))

while env.viewer is not None and env.viewer.is_running():
    env.viewer.sync()
    time.sleep(0.05)