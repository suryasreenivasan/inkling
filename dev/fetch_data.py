"""Download a small slice of Quick, Draw! into data/ (git-ignored).

Each category file is about 100 MB, but the bucket supports range requests, so
we ask for only the first rows. A .npy file is a short header followed by raw
bytes, 784 per drawing, so rows can be cut out without the rest of the file.
Data: Google's Quick, Draw! dataset, CC BY 4.0.
"""
import json, os, struct, urllib.parse, urllib.request
import numpy as np
from labels import CLASSES, OTHER, UNSEEN, TEST, TRAIN, OTHER_TRAIN, OTHER_TEST

BASE = "https://storage.googleapis.com/quickdraw_dataset/full/"
DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def get(url, nbytes):
    req = urllib.request.Request(BASE + urllib.parse.quote(url), headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(nbytes)


def bitmaps(name, rows):
    raw = get(f"numpy_bitmap/{name}.npy", rows * 784 + 256)
    assert raw[:6] == b"\x93NUMPY"
    if raw[6] == 1:
        start = 10 + struct.unpack("<H", raw[8:10])[0]
    else:
        start = 12 + struct.unpack("<I", raw[8:12])[0]
    assert b"'fortran_order': False" in raw[:start] and b"|u1" in raw[:start]
    return np.frombuffer(raw, np.uint8, rows * 784, start).reshape(rows, 784)


def strokes(name, nbytes=250_000):
    lines = get(f"simplified/{name}.ndjson", nbytes).split(b"\n")[:-1]
    return [json.loads(l)["drawing"] for l in lines]


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    jobs = [(c, TEST + TRAIN) for c in CLASSES] + [(c, OTHER_TEST + OTHER_TRAIN) for c in OTHER] + [(c, 500) for c in UNSEEN]
    for name, rows in jobs:
        path = os.path.join(DATA, name + ".npy")
        if not os.path.exists(path):
            np.save(path, bitmaps(name, rows))
            print(name, rows, flush=True)
    for name in CLASSES + UNSEEN:
        path = os.path.join(DATA, name + ".strokes.json")
        if not os.path.exists(path):
            json.dump(strokes(name), open(path, "w"))
    print("done")
