"""A small training job that checkpoints and resumes: fits y = 3x + 1 by SGD, one sample per step.

    python resumable_train.py STEPS EVERY SLEEP_S

Each step's sample comes from the step number alone, so a run resumed from step k ends with exactly the weights of
a run that never stopped. Every EVERY steps it writes ``step-NNNNNN.json`` into ``$RPLAT_CHECKPOINT_DIR`` (whole,
through a dot name, then renamed). On start it loads the newest checkpoint there. At the end it writes
``final.json`` with the weights and the step it resumed from.
"""

import json
import os
import random
import sys
import time

steps, every, sleep_s = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
d = os.environ["RPLAT_CHECKPOINT_DIR"]
names = sorted(n for n in os.listdir(d) if n.startswith("step-") and n.endswith(".json"))
w, b, start = 0.0, 0.0, 0
if names:
    with open(os.path.join(d, names[-1])) as f:
        ck = json.load(f)
    w, b, start = ck["w"], ck["b"], ck["step"]
print(f"resumed from step {start}" if start else "starting from step 0", flush=True)


def save(name, body):
    tmp = os.path.join(d, f".{name}.tmp")
    with open(tmp, "w") as f:
        json.dump(body, f)
    os.replace(tmp, os.path.join(d, name))


for step in range(start, steps):
    rng = random.Random(step)
    x = rng.uniform(-1, 1)
    y = 3 * x + 1
    err = (w * x + b) - y
    w -= 0.1 * err * x
    b -= 0.1 * err
    if (step + 1) % every == 0:
        save(f"step-{step + 1:06d}.json", {"w": w, "b": b, "step": step + 1})
    time.sleep(sleep_s)
save("final.json", {"w": w, "b": b, "steps": steps, "resumed_from": start})
print(f"done: w={w:.6f} b={b:.6f}", flush=True)
