"""
Evaluating a classifier on the digits data.

This example demonstrates:
- The accuracy after every epoch, on training and on validation data
- The confusion matrix with recall and precision per class
- Which classes are confused with which
- Figures of the training curves and of the confusion matrix
"""

import jax.numpy as jnp
import matplotlib
import numpy as np
from sklearn.datasets import load_digits

matplotlib.use('Agg')

from prosemble.core import AccuracyHistory, plot_confusion_matrix, plot_training_curves
from prosemble.core.evaluation import evaluate
from prosemble.core.utils import train_test_split_jax
from prosemble.models import GMLVQ

digits = load_digits()
X = jnp.asarray(digits.data / 16.0, dtype=jnp.float32)      # pixels from 0 to 1
y = jnp.asarray(digits.target)

# Test data are put aside first; the validation part is taken from the rest
X_train, X_test, y_train, y_test = train_test_split_jax(
    X, y, test_size=0.3, random_seed=0, stratify=y)
X_fit, X_val, y_fit, y_val = train_test_split_jax(
    X_train, y_train, test_size=0.25, random_seed=0, stratify=y_train)
print(f"Fit: {len(X_fit)}, validation: {len(X_val)}, test: {len(X_test)} samples")

# The callback predicts both parts after every epoch
history = AccuracyHistory(X_fit, y_fit, validation_data=(X_val, y_val))
model = GMLVQ(n_prototypes_per_class=1, max_iter=150, lr=0.01, random_seed=0,
              callbacks=[history])
model.fit(X_fit, y_fit, validation_data=(X_val, y_val))

best = int(np.argmax(history.val_accuracy_))
print(f"\nAccuracy after the last epoch: training {history.accuracy_[-1]:.3f}, "
      f"validation {history.val_accuracy_[-1]:.3f}")
print(f"Highest validation accuracy {history.val_accuracy_[best]:.3f} "
      f"at epoch {history.epochs_[best]}")

# Scores on data that played no part in training
result = evaluate(model, X_test, y_test)
print("\nTest data:", result.summary())
print("\nDigit   recall   precision")
for digit, (recall, precision) in enumerate(zip(result.recall, result.precision)):
    print(f"  {digit}     {float(recall):.3f}    {float(precision):.3f}")

# The largest entries off the diagonal
counts = np.asarray(result.matrix)
errors = counts - np.diag(np.diag(counts))
print("\nMost frequent confusions:")
for flat in np.argsort(-errors, axis=None)[:3]:
    true, predicted = np.unravel_index(flat, errors.shape)
    print(f"  {errors[true, predicted]} of {counts[true].sum()} digits {true} "
          f"were predicted as {predicted}")

plot_training_curves(model, history=history).savefig(
    'evaluation_digits_curves.png', dpi=150, bbox_inches='tight')
plot_confusion_matrix(result, normalized=True).savefig(
    'evaluation_digits_matrix.png', dpi=150, bbox_inches='tight')
print("\nSaved evaluation_digits_curves.png and evaluation_digits_matrix.png")
