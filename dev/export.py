"""Measure the trained network, then write model.js, examples.js and test files."""
import base64, json, os
import numpy as np
from labels import *
from net import Net, softmax
from raster import raster
from train import DATA, HERE, images, load, predict, split

SURE = 0.6  # below this the page says "I'm not sure"
ROOT = os.path.join(HERE, "..")


def load_net():
    net, w = Net(len(CLASSES) + 1), np.load(os.path.join(HERE, "weights.npz"))
    for k, l in enumerate(net.layers):
        l.W, l.b = w[f"W{k}"], w[f"b{k}"]
    return net


def b64(a):
    return base64.b64encode(a.tobytes()).decode()


def drawings(name):
    return json.load(open(os.path.join(DATA, name + ".strokes.json")))


def not_sure(p):
    return (p.argmax(1) == len(CLASSES)) | (p.max(1) < SURE)


if __name__ == "__main__":
    net, K = load_net(), len(CLASSES)
    x, y, xt, yt = split()
    p = predict(net, xt)
    guess, real = p.argmax(1), yt < K
    confusion = np.zeros((K + 1, K + 1), int)
    np.add.at(confusion, (yt, guess), 1)
    unsure = not_sure(p)
    # The same held-out drawings, but drawn by our own renderer from pen strokes.
    own, own_y = [], []
    for i, c in enumerate(CLASSES):
        d = drawings(c)[:150]
        own += [raster(s) for s in d]; own_y += [i] * len(d)
    own, own_y = np.array(own, np.float32)[:, None], np.array(own_y)
    theirs = np.concatenate([load(c, 0, 150) for c in CLASSES])
    unseen = {c: float(not_sure(predict(net, load(c, 0, 500))).mean()) for c in UNSEEN}
    stats = {
        "tested": int(len(yt)), "accuracy": float((guess == yt).mean()),
        "accuracy12": float((guess == yt)[real].mean()),
        "answered": float((~unsure[real]).mean()),
        "accuracyWhenSure": float((guess == yt)[real & ~unsure].mean()),
        "otherNotSure": float(unsure[~real].mean()), "unseenNotSure": unseen,
        "ownRenderer": float((net.forward(own).argmax(1) == own_y).mean()),
        "googleBitmaps": float((predict(net, theirs).argmax(1) == own_y).mean()),
        "parameters": int(sum(getattr(l, n).size for l, n in net.params())),
    }
    print(json.dumps(stats, indent=1))
    print("per class", dict(zip(CLASSES + ["else"], (confusion.diagonal() / confusion.sum(1)).round(3).tolist())))
    # A few training drawings per class, stored as the 64 numbers the network
    # makes of them. Teaching needs these so a new category can't take over.
    EACH, bank = 30, []
    for k in range(K + 1):
        rows = np.random.default_rng(k).choice(np.flatnonzero(y == k), EACH, replace=False)
        bank.append(net.features(images(x[np.sort(rows)])))
    bank = np.concatenate(bank)
    scale = float(bank.max() / 255)
    model = {"labels": CLASSES + ["something else"], "sure": SURE,
             "weights": {f"{n}{k}": b64(getattr(l, n).astype("<f4")) for k, l in enumerate(net.layers) for n in ("W", "b")},
             "bank": b64((bank / scale).round().astype(np.uint8)), "bankScale": scale, "bankEach": EACH,
             "confusion": confusion.tolist(), "stats": stats}
    open(os.path.join(ROOT, "model.js"), "w").write("// Written by dev/export.py\nconst MODEL = " + json.dumps(model) + ";\n")
    # Held-out doodles for the "show me one" button: the first three of each, not hand-picked.
    ex = [{"label": c, "strokes": d} for c in CLASSES for d in drawings(c)[:3]]
    open(os.path.join(ROOT, "examples.js"), "w").write(
        "// Held-out drawings from Google's Quick, Draw! dataset (CC BY 4.0)\nconst EXAMPLES = " + json.dumps(ex, separators=(",", ":")) + ";\n")
    # Test files: a held-out sample, and exact numpy answers for the JavaScript to match.
    keep = np.concatenate([np.flatnonzero(yt == k)[:200] for k in range(K)] + [np.flatnonzero(yt == K)[::8]])
    np.savez_compressed(os.path.join(HERE, "heldout.npz"), x=xt[keep], y=yt[keep], correct=(guess == yt)[keep].sum())
    fix = []
    for e in ex[::3]:
        im = raster(e["strokes"]).astype(np.float32)
        fix.append({"strokes": e["strokes"], "image": (im * 16).round().astype(int).ravel().tolist(),
                    "scores": net.forward(im[None, None])[0].tolist()})
    teach = {c: drawings(c)[:35] for c in UNSEEN}
    old = [{"y": i, "strokes": d} for i, c in enumerate(CLASSES) for d in drawings(c)[20:40]]
    open(os.path.join(HERE, "fixtures.js"), "w").write(
        "// Drawings from Quick, Draw! (CC BY 4.0) with numpy's answers\nconst FIX = " + json.dumps({"same": fix, "teach": teach, "old": old}, separators=(",", ":")) + ";\n")
