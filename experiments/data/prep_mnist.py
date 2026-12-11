"""Parse the MNIST training set (idx format), project to 10 principal components, fit a multinomial logistic
regression model, and save the features and class probabilities needed for Fisher-information blocks.
Usage: python3 -I prep_mnist.py <download_dir> <out_npz>"""

import sys, gzip, struct, numpy as np

src, out = sys.argv[1], sys.argv[2]


def idx(path):
    """Read a gzip-compressed IDX array using its encoded shape and big-endian header."""
    with gzip.open(path) as f:
        (magic,) = struct.unpack(">I", f.read(4))
        nd = magic & 0xFF
        dims = struct.unpack(">" + "I" * nd, f.read(4 * nd))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


X = idx(src + "/train-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float64) / 255.0
y = idx(src + "/train-labels-idx1-ubyte.gz").astype(int)
assert X.shape == (60000, 784) and y.shape == (60000,)
mu = X.mean(0)
cov = (X - mu).T @ (X - mu) / len(X)
ev, V = np.linalg.eigh(cov)
V = V[:, ::-1][:, :10]
rng = np.random.default_rng(0)
sub = rng.choice(len(X), 10000, replace=False)
Z = (X[sub] - mu) @ V
Z = (Z - Z.mean(0)) / Z.std(0)
Zb = np.hstack([Z, np.ones((len(Z), 1))])  # intercept as a constant feature
ys = y[sub]
C, p = 10, Zb.shape[1]
W = np.zeros((p, C))  # reference-class parametrization: last column stays 0
Y = np.eye(C)[ys]
lr, lam = 0.5, 1e-3
for it in range(400):
    L = Zb @ W
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    G = Zb.T @ (P - Y) / len(Zb) + lam * W
    G[:, -1] = 0
    W -= lr * G
L = Zb @ W
P = np.exp(L - L.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
acc = (P.argmax(1) == ys).mean()
np.savez(out, X=Zb, P=P, y=ys, train_accuracy=acc)
print(f"saved {out}: X {Zb.shape}, P {P.shape}, training accuracy {acc:.3f}")
