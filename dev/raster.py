"""Turn pen strokes into the 28x28 picture the network was trained on.

Quick, Draw! made its small pictures by centring the drawing in a 256 box,
adding a margin, and drawing it with a round 16-unit pen. This repeats that
without a graphics library: each pixel is split into 4x4 dots, and its
brightness is the share of dots within the pen's radius of a stroke.
ink.js does exactly the same thing in the browser.
"""
import numpy as np

SIDE, SUB = 28, 4
SCALE = SIDE / (256 + 16 * 2 + 16)
RADIUS = 8 * SCALE


def raster(strokes):
    """strokes: [[xs, ys], ...] already scaled so the longest side is 255."""
    mx = max(max(s[0]) for s in strokes)
    my = max(max(s[1]) for s in strokes)
    dots = (np.arange(SIDE * SUB) + 0.5) / SUB
    X, Y = np.meshgrid(dots, dots)
    hit = np.zeros(X.shape, bool)
    for s in strokes:
        px = (np.array(s[0], float) + (256 - mx) / 2 + 24) * SCALE
        py = (np.array(s[1], float) + (256 - my) / 2 + 24) * SCALE
        for i in range(max(1, len(px) - 1)):
            j = min(i + 1, len(px) - 1)
            dx, dy = px[j] - px[i], py[j] - py[i]
            L = dx * dx + dy * dy
            t = np.clip(((X - px[i]) * dx + (Y - py[i]) * dy) / L, 0, 1) if L else 0
            hit |= (X - px[i] - t * dx) ** 2 + (Y - py[i] - t * dy) ** 2 <= RADIUS ** 2
    return hit.reshape(SIDE, SUB, SIDE, SUB).mean((1, 3))
