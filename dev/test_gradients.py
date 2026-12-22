"""Check backpropagation against slow, direct measurement.

Nudge one number, see how much the loss really changes, and compare that with
what backward() claimed. Uses 64-bit numbers so rounding does not hide errors.
"""
import numpy as np
from net import Net

rng = np.random.default_rng(3)
net = Net(13, seed=5, dtype=np.float64)
x, y = rng.random((3, 1, 28, 28)), np.array([0, 5, 12])
drop = (rng.random((3, 64)) > 0.2) / 0.8
_, dx = net.backward(net.forward(x, drop), y, need_input=True)
targets = [(getattr(l, n), getattr(l, "d" + n).copy(), f"layer {i} {n}") for i, l in enumerate(net.layers) for n in ("W", "b")] + [(x, dx, "input")]
loss = lambda: net.backward(net.forward(x, drop), y)[0]
eps, worst = 1e-6, 0
for arr, grad, name in targets:
    # Layers with many zero gradients would pass trivially, so test the busiest entries too.
    busy = np.argsort(-np.abs(grad.ravel()))[:15]
    errs = []
    for i in np.concatenate([busy, rng.integers(0, arr.size, 15)]):
        old = arr.flat[i]
        arr.flat[i] = old + eps; up = loss()
        arr.flat[i] = old - eps; down = loss()
        arr.flat[i] = old
        errs.append(abs((up - down) / (2 * eps) - grad.flat[i]))
    rel = max(errs) / np.abs(grad).max()
    worst = max(worst, rel)
    print(f"{name:10s} worst error {rel:.1e} of the largest gradient")
assert worst < 1e-5, worst
print("PASS gradients")
