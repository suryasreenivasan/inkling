"""Reload the saved weights and reproduce the accuracy on a held-out sample."""
import os
import numpy as np
from export import load_net
from train import HERE, predict

d = np.load(os.path.join(HERE, "heldout.npz"))
right = (predict(load_net(), d["x"]).argmax(1) == d["y"]).sum()
print(f"{right} of {len(d['y'])} right = {right / len(d['y']):.2%} (recorded: {d['correct']})")
assert abs(int(right) - int(d["correct"])) <= 1
print("PASS accuracy")
