# Complete examples

Every block runs on its own, top to bottom. Take the closest one and replace the
data. Where data are simulated, they only show the expected form.

1. [Classify a table and explain the result](#1-classify-a-table-and-explain-the-result)
2. [Text labels and missing values](#2-text-labels-and-missing-values)
3. [Every feature with class information](#3-every-feature-with-class-information)
4. [Probabilities and rejection](#4-probabilities-and-rejection)
5. [Time series with several channels](#5-time-series-with-several-channels)
6. [Covariance matrices](#6-covariance-matrices)
7. [Detection, trained on normal samples only](#7-detection-trained-on-normal-samples-only)
8. [Detection with labelled outliers](#8-detection-with-labelled-outliers)
9. [Clusters and a map](#9-clusters-and-a-map)
10. [Images](#10-images)

## 1. Classify a table and explain the result

```python
import numpy as np
from sklearn.datasets import load_wine
from prosemble.core.evaluation import evaluate
from prosemble.core.model_selection import StratifiedKFold, cross_val_score
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.core.utils import train_test_split_jax
from prosemble.models import GLVQ, GMLVQ

wine = load_wine()
X, y, names = wine.data, wine.target, wine.feature_names
X_train, X_test, y_train, y_test = train_test_split_jax(
    X, y, test_size=0.3, random_seed=0, stratify=True)

def scaled(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])

# Compare the candidates on the same folds of the training part.
folds = StratifiedKFold(5, random_seed=0)
print("largest class", np.bincount(y_train).max() / len(y_train))
for candidate in (GLVQ(max_iter=300), GMLVQ(max_iter=1000)):
    scores = cross_val_score(scaled(candidate), X_train, y_train, cv=folds)
    print(type(candidate).__name__, scores.mean(), scores.std())

# Fit the chosen model and evaluate it once on the test part.
pipe = scaled(GMLVQ(max_iter=1000)).fit(X_train, y_train)
result = evaluate(pipe, X_test, y_test, class_names=wine.target_names)
print(result.summary(), "recall per class", result.recall)

# Explain it: relevances as shares, prototypes in the original units.
scaler, model = pipe.steps[0][1], pipe.steps[-1][1]
relevance = np.diag(model.lambda_matrix) / np.trace(model.lambda_matrix)
leading = np.argsort(-relevance)[:5]
print({names[i]: round(float(relevance[i]), 2) for i in leading})

prototypes = np.asarray(model.prototypes_ * scaler.std_ + scaler.mean_)
labels = np.asarray(model.classes_)[np.asarray(model.prototype_labels_)]
for label, prototype in zip(labels, prototypes):
    print(wine.target_names[label],
          {names[i]: round(float(prototype[i]), 2) for i in leading})
```

## 2. Text labels and missing values

A transformer of scikit-learn can be a step of the pipeline. The imputer and the
scaler then learn from the training part of each fold only.

```python
import numpy as np
from sklearn.impute import SimpleImputer
from prosemble.core.model_selection import StratifiedKFold, cross_val_score
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.models import GLVQ

rng = np.random.default_rng(0)                   # simulated: 120 rows, 3 features
text = np.repeat(["healthy", "ill"], 60)
X = rng.normal(size=(120, 3)) + 1.5 * (text == "ill")[:, None]
X[rng.random(X.shape) < 0.05] = np.nan
print("missing values:", int(np.isnan(X).sum()))

class_names, y = np.unique(text, return_inverse=True)      # 0 = healthy, 1 = ill
pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                 ("scale", StandardScaler()),
                 ("model", GLVQ(max_iter=300))])
scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5),
                         scoring="balanced_accuracy")
print(scores.mean(), scores.std())

pipe.fit(X, y)
print(class_names[np.asarray(pipe.predict(X[:3]))])        # back to text
```

## 3. Every feature with class information

`IRMA` measures its rounds by cross-validation itself, so no test part is needed
for the analysis.

```python
import numpy as np
from sklearn.datasets import load_wine
from prosemble.core import plot_irma_directions
from prosemble.core.pipeline import StandardScaler
from prosemble.models import IRMA

wine = load_wine()
X = StandardScaler().fit_transform(wine.data)
model = IRMA(max_iter=1000, max_rounds=5, random_seed=0).fit(X, wine.target)

for r, share in enumerate(np.asarray(model.round_relevances_), start=1):
    leading = np.argsort(-share)[:3]
    print(r, "balanced accuracy", round(float(model.round_accuracies_[r - 1]), 2),
          [(wine.feature_names[i], round(float(share[i]), 2)) for i in leading])

print("all rounds together")
for i in np.argsort(-np.asarray(model.relevances_)):
    print(wine.feature_names[i], round(float(model.relevances_[i]), 3),
          "+/-", round(float(model.relevances_std_[i]), 3))

figure = plot_irma_directions(model, X, wine.target,
                              feature_names=wine.feature_names)
figure.savefig("irma.pdf")
```

## 4. Probabilities and rejection

```python
import numpy as np
from prosemble.core.evaluation import expected_calibration_error, selective_accuracy
from prosemble.core.pipeline import StandardScaler
from prosemble.core.utils import train_test_split_jax
from prosemble.datasets import load_breast_cancer_jax
from prosemble.models import DKLMRSLVQ

data = load_breast_cancer_jax()
X_train, X_test, y_train, y_test = train_test_split_jax(
    data.input_data, data.labels, test_size=0.3, random_seed=0, stratify=True)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

model = DKLMRSLVQ(max_iter=200).fit(X_train, y_train)
model.calibrate(X_train, y_train, cv=3)          # fits three further models

proba = model.predict_proba(X_test)              # columns follow model.classes_
column = np.searchsorted(model.classes_, y_test)
print("calibration error", expected_calibration_error(proba, column))
print("accuracy on the surest 80 %", selective_accuracy(proba, column, coverage=0.8))

labels = np.asarray(model.predict_with_rejection(X_test, confidence=0.9))
kept = labels != -1
print("kept", kept.mean(), "accuracy of the kept", (labels == y_test)[kept].mean())
```

## 5. Time series with several channels

```python
import numpy as np
from prosemble.core.model_selection import StratifiedKFold, cross_val_score
from prosemble.models import SoftDTWMRSLVQ

# Simulated: 60 series, 40 time points, 2 channels. A pulse at a random time in
# channel 0 is narrow in class 0 and wide in class 1; channel 1 is noise.
rng = np.random.default_rng(0)
T, C = 40, 2
y = np.repeat([0, 1], 30)
time = np.arange(T)[None, :]
centre = rng.uniform(12, 28, size=(60, 1))
width = np.where(y == 0, 2.0, 5.0)[:, None]
series = rng.normal(0, 0.2, size=(60, T, C))
series[:, :, 0] += np.exp(-0.5 * ((time - centre) / width) ** 2)

# z-normalise every channel of every series, then one row per series: all
# channels of the first time point, then of the second, ...
series = ((series - series.mean(axis=1, keepdims=True))
          / series.std(axis=1, keepdims=True))
X = series.reshape(len(series), T * C)

model = SoftDTWMRSLVQ(n_channels=C, gamma=float(C), max_iter=60, lr=0.05)
print(cross_val_score(model, X, y, cv=StratifiedKFold(3)))
model.fit(X, y)
print("channel relevances", model.channel_relevances)
curves = np.asarray(model.prototypes_).reshape(-1, T, C)   # to plot by channel
```

## 6. Covariance matrices

```python
import numpy as np
from prosemble.core.manifolds import SPD
from prosemble.core.model_selection import StratifiedKFold, cross_val_score
from prosemble.models import RiemannianSRNG

# Simulated: 60 recordings with 4 channels and 200 time points. In class 1 the
# first channel has more power.
rng = np.random.default_rng(0)
y = np.repeat([0, 1], 30)
signals = rng.normal(size=(60, 4, 200))
signals[y == 1, 0] *= 1.6
covariances = np.stack([np.cov(s) for s in signals])       # (60, 4, 4)

X = covariances.reshape(len(covariances), -1)              # one row per matrix
model = RiemannianSRNG(manifold=SPD(4), max_iter=30, lr=0.05)
print(cross_val_score(model, X, y, cv=StratifiedKFold(3)))
model.fit(X, y)
prototypes = model.prototypes_.reshape(-1, 4, 4)           # covariance matrices
```

## 7. Detection, trained on normal samples only

The distance of these models treats the features as unrelated. When features move
together, a sample can be normal in each of them and still break the relation. `PCA`
with all components and a second scaling remove the correlation, so that the distance
sees such samples too.

```python
import numpy as np
from prosemble.core.pipeline import PCA, Pipeline, StandardScaler
from prosemble.models import OCDKRSLVQ

# Simulated: 4 sensors, of which 0 and 1 rise and fall together. In the unusual
# readings sensor 1 moves against sensor 0; every single value is in the normal range.
rng = np.random.default_rng(0)

def readings(n, sign=1.0):
    values = rng.normal(size=(n, 4))
    values[:, 1] = sign * values[:, 0] + 0.2 * values[:, 1]
    return values

normal = readings(400)
unusual = readings(400, sign=-1.0)
unusual = unusual[np.abs(unusual[:, 0]) > 1.0][:40]

def detector(*steps):
    # nu: the share of normal readings to reject, that is the false alarms to accept
    model = OCDKRSLVQ(n_prototypes=3, nu=0.02, max_iter=300, lr=0.02)
    return Pipeline([("scale", StandardScaler()), *steps, ("model", model)])

decorrelate = ("rotate", PCA(n_components=4)), ("rescale", StandardScaler())
for name, pipe in (("scaled", detector()), ("decorrelated", detector(*decorrelate))):
    pipe.fit(normal)                                       # 0 = normal, 1 = outlier
    print(name, "found", np.asarray(pipe.predict(unusual)).mean(),
          "false alarms", np.asarray(pipe.predict(readings(1000))).mean())
```

## 8. Detection with labelled outliers

```python
import numpy as np
from prosemble.core.evaluation import evaluate
from prosemble.core.model_selection import StratifiedKFold, cross_val_score
from prosemble.core.pipeline import Pipeline, StandardScaler
from prosemble.core.utils import train_test_split_jax
from prosemble.models import OCGLVQ

rng = np.random.default_rng(0)                   # simulated: 200 normal, 40 outliers
X = np.concatenate([rng.normal(size=(200, 4)), rng.normal(3.0, 1.5, size=(40, 4))])
y = np.repeat([0, 1], [200, 40])                 # 0 = normal, 1 = outlier
X_train, X_test, y_train, y_test = train_test_split_jax(
    X, y, test_size=0.3, random_seed=0, stratify=True)

pipe = Pipeline([("scale", StandardScaler()),
                 ("model", OCGLVQ(n_prototypes=2, target_label=0, max_iter=500))])
print(cross_val_score(pipe, X_train, y_train, cv=StratifiedKFold(5),
                      scoring="balanced_accuracy"))
result = evaluate(pipe.fit(X_train, y_train), X_test, y_test,
                  class_names=["normal", "outlier"])
print("recall", result.recall, "precision", result.precision)
```

## 9. Clusters and a map

```python
import numpy as np
from prosemble.core.pipeline import StandardScaler
from prosemble.datasets import load_iris_jax
from prosemble.models import FCM, KohonenSOM

X = StandardScaler().fit_transform(load_iris_jax().input_data)

model = FCM(n_clusters=3, random_seed=0).fit(X)
membership = np.asarray(model.predict_proba(X))            # rows sum to 1
print("cluster sizes", np.bincount(np.asarray(model.predict(X))))
print("samples between clusters", int((membership.max(axis=1) < 0.6).sum()))
print("centres", model.centroids_)                         # in scaled units

som = KohonenSOM(grid_height=6, grid_width=6, random_seed=0).fit(X)
positions = som.bmu_map(X)                                 # (row, column) per sample
print(np.asarray(positions).shape)
```

## 10. Images

```python
import numpy as np
from sklearn.datasets import load_digits
from prosemble.core.evaluation import evaluate
from prosemble.core.utils import train_test_split_jax
from prosemble.models import ImageGLVQ

digits = load_digits()
X, y = digits.data / 16.0, digits.target                   # rows of 64 = 8 x 8 x 1
X_train, X_test, y_train, y_test = train_test_split_jax(
    X, y, test_size=0.3, random_seed=0, stratify=True)

model = ImageGLVQ(input_shape=(8, 8, 1), max_iter=15, lr=0.005, batch_size=128)
model.fit(X_train, y_train)
print(evaluate(model, X_test, y_test).summary())
prototypes = np.asarray(model.prototypes_)                 # (10, 8, 8, 1), images
```
