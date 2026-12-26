"""A quantum SVM with its kernel from cosmiq's neutral-atom emulator: exact, then estimated
from shots."""

import numpy as np
from sklearn.datasets import make_moons
from sklearn.svm import SVC

import cosmiq as cq
from cosmiq.library import iqp

X, y = make_moons(n_samples=24, noise=0.15, random_state=7)
lo, hi = X[:16].min(0), X[:16].max(0)  # scale with the training points only
X = (X - lo) / (hi - lo)  # training features in [0, 1]
X_train, y_train, X_test, y_test = X[:16], y[:16], X[16:], y[16:]

# Two atoms 5 micrometres apart (within CZ range): one feature per atom
register = cq.Register.from_coordinates([[0.0, 0.0], [5.0, 0.0]])
feature_map = iqp.zz_map(register, reps=2)


def training_kernel_from_shots(X, shots):
    """K is symmetric with K[i, i] = 1, so only the pairs above the diagonal need circuits."""
    K = np.eye(len(X))
    for i in range(len(X) - 1):
        row = iqp.kernel(
            X[i : i + 1], X[i + 1 :], feature_map=feature_map, shots=shots, seed=i
        ).numpy()[0]
        K[i, i + 1 :] = K[i + 1 :, i] = row
    return K


kernels = {
    "exact": (
        iqp.kernel(X_train, feature_map=feature_map).numpy(),
        iqp.kernel(X_test, X_train, feature_map=feature_map).numpy(),
    ),
    "500 shots": (
        training_kernel_from_shots(X_train, shots=500),
        iqp.kernel(X_test, X_train, feature_map=feature_map, shots=500, seed=7).numpy(),
    ),
}
for label, (K_train, K_test) in kernels.items():
    svm = SVC(kernel="precomputed", C=10.0).fit(K_train, y_train)
    f = svm.decision_function(K_test)  # > 0 means class 1
    print(
        f"{label}: support vectors {svm.n_support_.tolist()}, "
        f"train accuracy {svm.score(K_train, y_train):.3f}, "
        f"test accuracy {svm.score(K_test, y_test):.3f}"
    )
    print(f"{label} f(x) on the test points: {np.round(f, 2).tolist()}")
print(f"Test labels: {y_test.tolist()}")
