"""exam_getup_v6.py — examen de exam_getup_v4.py, avec les mesures sur terrain (nominal = sol plat, randomisé = 16 terrains)."""
import runpy

import getup_env_v6 as V6                                    # en premier : sol en relief + proto_v6
import eval_getup_v3
import getup_env_v4 as V

V.mesurer, eval_getup_v3.vecnorm = V6.mesurer, (lambda z, f=eval_getup_v3.vecnorm: f(z) if "ppo_" in z or "best_model" in z
                                                else z.replace(".zip", ".pkl"))
if __name__ == "__main__":
    runpy.run_path("exam_getup_v4.py", run_name="__main__")
