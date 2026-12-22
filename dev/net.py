"""A small convolutional network written with numpy only.

image 28x28 -> 12 filters 5x5 -> ReLU -> shrink by 2 -> 24 filters 3x3 -> ReLU
-> shrink by 2 -> 64 numbers -> ReLU -> 13 scores -> softmax
Every layer has forward() and backward(). backward() receives how much the loss
changes when the layer's output changes, and returns the same for its input.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv:
    def __init__(self, cin, cout, k, rng):
        self.k = k
        self.W = rng.normal(0, np.sqrt(2 / (cin * k * k)), (cout, cin * k * k))
        self.b = np.zeros(cout)

    def forward(self, x):
        self.shape = x.shape
        n, c, h, w = x.shape
        k = self.k
        self.oh, self.ow = h - k + 1, w - k + 1
        # Cut out every k x k patch, so sliding a filter becomes one matrix product.
        p = sliding_window_view(x, (k, k), axis=(2, 3)).transpose(0, 2, 3, 1, 4, 5)
        self.patches = p.reshape(-1, c * k * k)
        out = self.patches @ self.W.T + self.b
        return out.reshape(n, self.oh, self.ow, -1).transpose(0, 3, 1, 2)

    def backward(self, g, need_input=True):
        n, c, h, w = self.shape
        k = self.k
        flat = g.transpose(0, 2, 3, 1).reshape(-1, g.shape[1])
        self.dW, self.db = flat.T @ self.patches, flat.sum(0)
        if not need_input:
            return None
        back = (flat @ self.W).reshape(n, self.oh, self.ow, c, k, k).transpose(0, 3, 1, 2, 4, 5)
        dx = np.zeros(self.shape, g.dtype)
        for i in range(k):
            for j in range(k):
                dx[:, :, i:i + self.oh, j:j + self.ow] += back[..., i, j]
        return dx


class Dense:
    def __init__(self, nin, nout, rng):
        self.W = rng.normal(0, np.sqrt(2 / nin), (nout, nin))
        self.b = np.zeros(nout)

    def forward(self, x):
        self.x = x
        return x @ self.W.T + self.b

    def backward(self, g):
        self.dW, self.db = g.T @ self.x, g.sum(0)
        return g @ self.W


class ReLU:
    def forward(self, x):
        self.on = x > 0
        return x * self.on

    def backward(self, g):
        return g * self.on


class Pool:
    """Keep the largest value in each 2x2 block."""
    def forward(self, x):
        n, c, h, w = x.shape
        b = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
        self.shape, self.arg = x.shape, b.argmax(-1)[..., None]
        return np.take_along_axis(b, self.arg, -1)[..., 0]

    def backward(self, g):
        n, c, h, w = self.shape
        b = np.zeros((n, c, h // 2, w // 2, 4), g.dtype)
        np.put_along_axis(b, self.arg, g[..., None], -1)
        return b.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class Net:
    def __init__(self, outputs, seed=1, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.c1, self.c2 = Conv(1, 12, 5, rng), Conv(12, 24, 3, rng)
        self.d1, self.d2 = Dense(24 * 25, 64, rng), Dense(64, outputs, rng)
        self.r1, self.r2, self.r3, self.p1, self.p2 = ReLU(), ReLU(), ReLU(), Pool(), Pool()
        self.layers = [self.c1, self.c2, self.d1, self.d2]
        for l in self.layers:
            l.W, l.b = l.W.astype(dtype), l.b.astype(dtype)

    def features(self, x):
        x = self.p1.forward(self.r1.forward(self.c1.forward(x)))
        x = self.p2.forward(self.r2.forward(self.c2.forward(x)))
        return self.r3.forward(self.d1.forward(x.reshape(len(x), -1)))

    def forward(self, x, drop=None):
        f = self.features(x)
        self.mask = drop
        return self.d2.forward(f if drop is None else f * drop)

    def backward(self, scores, y, need_input=False):
        """Cross-entropy loss; fills in dW and db for every layer."""
        p = softmax(scores)
        n = len(y)
        loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
        p[np.arange(n), y] -= 1
        g = self.d2.backward(p / n)
        if self.mask is not None:
            g = g * self.mask
        g = self.d1.backward(self.r3.backward(g)).reshape(n, 24, 5, 5)
        g = self.c2.backward(self.r2.backward(self.p2.backward(g)))
        return loss, self.c1.backward(self.r1.backward(self.p1.backward(g)), need_input)

    def params(self):
        return [(l, n) for l in self.layers for n in ("W", "b")]


class Adam:
    def __init__(self, net):
        self.net, self.t = net, 0
        self.m = [np.zeros_like(getattr(l, n)) for l, n in net.params()]
        self.v = [np.zeros_like(m) for m in self.m]

    def step(self, lr):
        self.t += 1
        for i, (l, n) in enumerate(self.net.params()):
            g = getattr(l, "d" + n)
            self.m[i] += 0.1 * (g - self.m[i])
            self.v[i] += 0.001 * (g * g - self.v[i])
            step = lr * (self.m[i] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)
            setattr(l, n, (getattr(l, n) - step).astype(self.m[i].dtype))
