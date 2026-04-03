import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)  # reduced display precision on numpy arrays

def zscore_normalize_features(X):
    X = np.array(X, dtype=float)
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    sigma[sigma == 0] = 1.0
    return (X - mu) / sigma

def run_gradient_descent_feng(X, y, iterations=1000, alpha=1e-2):
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float).reshape(-1)

    m, n = X.shape
    w = np.zeros(n)
    b = 0.0

    for _ in range(iterations):
        y_hat = X @ w + b
        err = y_hat - y

        dj_dw = (X.T @ err) / m
        dj_db = np.sum(err) / m

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

    return w, b


def plot_result(x, y, y_pred, title):
    plt.figure(figsize=(7, 4))
    plt.scatter(x, y, marker='x', c='r', label="Actual Value")
    plt.plot(x, y_pred, label="Predicted Value")
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


# ---------------------------------------------------
# 1) No feature engineering
# modelo recebe só x para tentar aprender y = 1 + x^2
# ---------------------------------------------------
x = np.arange(0, 20, 1)
y = 1 + x**2
X = x.reshape(-1, 1)

model_w, model_b = run_gradient_descent_feng(X, y, iterations=1000, alpha=1e-2)
y_pred = X @ model_w + model_b

print("Experimento 1 - no feature engineering")
print("w =", model_w)
print("b =", model_b)

plot_result(x, y, y_pred, "No feature engineering")


# ---------------------------------------------------
# 2) Added x**2 feature
# agora sim adicionando x e x^2
# normalização ajuda bastante
# ---------------------------------------------------
x = np.arange(0, 20, 1)
y = 1 + x**2
X = np.c_[x, x**2]   # agora x^2 foi realmente adicionado
X = zscore_normalize_features(X)

model_w, model_b = run_gradient_descent_feng(X, y, iterations=20000, alpha=1e-1)
y_pred = X @ model_w + model_b

print("\nExperimento 2 - added x**2 feature")
print("w =", model_w)
print("b =", model_b)

plot_result(x, y, y_pred, "Added x**2 feature")


# ---------------------------------------------------
# 3) x, x**2, x**3 features
# ---------------------------------------------------
x = np.arange(0, 20, 1)
y = x**2
X = np.c_[x, x**2, x**3]

# sem normalização, precisa alpha pequeno
model_w, model_b = run_gradient_descent_feng(X, y, iterations=10000, alpha=1e-7)
y_pred = X @ model_w + model_b

print("\nExperimento 3 - x, x**2, x**3 features")
print("w =", model_w)
print("b =", model_b)

plot_result(x, y, y_pred, "x, x**2, x**3 features")


# ---------------------------------------------------
# 4) Visualizando cada feature
# ---------------------------------------------------
x = np.arange(0, 20, 1)
y = x**2
X = np.c_[x, x**2, x**3]
X_features = ['x', 'x^2', 'x^3']

fig, ax = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X[:, i], y)
    ax[i].set_xlabel(X_features[i])
ax[0].set_ylabel("y")
fig.suptitle("Feature visualization")
plt.tight_layout()
plt.show()


# ---------------------------------------------------
# 5) Comparando escalas antes e depois da normalização
# ---------------------------------------------------
x = np.arange(0, 20, 1)
X = np.c_[x, x**2, x**3]
print(f"\nPeak to Peak range by column in Raw        X: {np.ptp(X, axis=0)}")

X_norm = zscore_normalize_features(X)
print(f"Peak to Peak range by column in Normalized X: {np.ptp(X_norm, axis=0)}")


# ---------------------------------------------------
# 6) x, x**2, x**3 com normalização
# ---------------------------------------------------
x = np.arange(0, 20, 1)
y = x**2

X = np.c_[x, x**2, x**3]
X = zscore_normalize_features(X)

model_w, model_b = run_gradient_descent_feng(X, y, iterations=50000, alpha=1e-1)
y_pred = X @ model_w + model_b

print("\nExperimento 4 - normalized x, x**2, x**3")
print("w =", model_w)
print("b =", model_b)

plot_result(x, y, y_pred, "Normalized x, x**2, x**3 features")


# ---------------------------------------------------
# 7) Extra: aproximação de cos(x/2)
# deixe este bloco por último
# ---------------------------------------------------
x = np.arange(0, 20, 1)
y = np.cos(x / 2)

X = np.c_[x, x**2, x**3, x**4, x**5, x**6]
X = zscore_normalize_features(X)

model_w, model_b = run_gradient_descent_feng(X, y, iterations=200000, alpha=5e-2)
y_pred = X @ model_w + model_b

print("\nExperimento 5 - polynomial approximation for cos(x/2)")
print("w =", model_w)
print("b =", model_b)

plot_result(x, y, y_pred, "Polynomial approximation of cos(x/2)")