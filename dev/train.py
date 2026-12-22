"""Train the network and save weights.npz. Takes a few minutes on two CPU cores."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import sys, time
import numpy as np
from labels import *
from net import Net, Adam, softmax

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def load(name, a, b):
    return np.load(os.path.join(DATA, name + ".npy"), mmap_mode="r")[a:b]


def split():
    xs, ys, xt, yt = [], [], [], []
    for i, c in enumerate(CLASSES):
        xt.append(load(c, 0, TEST)); yt += [i] * TEST
        xs.append(load(c, TEST, TEST + TRAIN)); ys += [i] * TRAIN
    for c in OTHER:
        k = len(CLASSES)
        xt.append(load(c, 0, OTHER_TEST)); yt += [k] * OTHER_TEST
        xs.append(load(c, OTHER_TEST, OTHER_TEST + OTHER_TRAIN)); ys += [k] * OTHER_TRAIN
    return np.concatenate(xs), np.array(ys), np.concatenate(xt), np.array(yt)


def images(rows):
    return (rows.astype(np.float32) / 255).reshape(-1, 1, 28, 28)


def predict(net, rows):
    return np.concatenate([softmax(net.forward(images(rows[i:i + 500]))) for i in range(0, len(rows), 500)])


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    x, y, xt, yt = split()
    net = Net(len(CLASSES) + 1)
    opt, rng, B = Adam(net), np.random.default_rng(0), 128
    total, t0 = epochs * (len(x) // B), time.time()
    for ep in range(epochs):
        order, losses = rng.permutation(len(x)), []
        for i in range(len(x) // B):
            pick = order[i * B:(i + 1) * B]
            # Dropout: ignore a random fifth of the 64 features so it can't lean on any one.
            drop = (rng.random((B, 64)) > 0.2).astype(np.float32) / 0.8
            loss, _ = net.backward(net.forward(images(x[pick]), drop), y[pick])
            opt.step(0.002 * 0.5 * (1 + np.cos(np.pi * opt.t / total)))
            losses.append(loss)
            if i % 200 == 0:
                print(f"  {i} loss {np.mean(losses[-200:]):.3f} {time.time() - t0:.0f}s", flush=True)
        acc = (predict(net, xt).argmax(1) == yt).mean()
        print(f"epoch {ep + 1}: loss {np.mean(losses):.3f}, held-out accuracy {acc:.4f}, {time.time() - t0:.0f}s", flush=True)
        np.savez(os.path.join(HERE, "weights.npz"), **{f"{n}{k}": getattr(l, n) for k, l in enumerate(net.layers) for n in ("W", "b")})
