"""Callbacks: code that runs at the start, after every epoch and at the end of training.

For the clustering models, the topology models (neural gas and the
self-organising maps) and the supervised models that train by gradient
steps. :class:`AccuracyHistory` records the accuracy of a
classifier after every epoch.
"""

import numpy as np


class Callback:
    """Base class for training callbacks.

    Subclass this and override methods to hook into the training loop.
    All methods are no-ops by default.
    """

    def on_fit_start(self, model, X):
        """Called once before training begins.

        Parameters
        ----------
        model : object
            The model being trained
        X : array-like
            Training data
        """
        pass

    def on_iteration_end(self, model, info):
        """Called after each iteration.

        Parameters
        ----------
        model : object
            The model being trained
        info : dict
            What the model reports. Every model gives ``iteration``
            (counted from 0) and ``max_iter``, and further

            - supervised models: ``prototypes``, ``prototype_labels``,
              ``params``, ``loss``, and ``val_loss`` with validation data
            - neural gas models and maps: ``prototypes``, ``loss``
            - clustering models: ``centroids``, ``labels``, ``weights``,
              ``objective``, as they are before the iteration
        """
        pass

    def on_fit_end(self, model, info):
        """Called once after training ends.

        Parameters
        ----------
        model : object
            The model being trained
        info : dict
            Same format as on_iteration_end
        """
        pass


class VisualizationCallback(Callback):
    """Live visualization during clustering training.

    Wraps LiveVisualizer and translates callback events into
    visualizer calls with correctly formatted arguments.

    Parameters
    ----------
    pause_time : float, default=0.15
        Seconds to pause between updates
    show_confidence : bool, default=True
        Show confidence values as point sizes
    show_pca_variance : bool, default=True
        Show PCA variance explained in title
    save_path : str, optional
        Path to save final plot
    """

    def __init__(self, pause_time=0.15, show_confidence=True,
                 show_pca_variance=True, save_path=None):
        from prosemble.core.visualizer import LiveVisualizer
        self.visualizer = LiveVisualizer(
            pause_time, show_confidence, show_pca_variance, save_path
        )

    def on_fit_start(self, model, X):
        X_np = np.asarray(X)
        title = model.__class__.__name__ + " Training"
        self.visualizer.setup(X_np, title)

    def on_iteration_end(self, model, info):
        self.visualizer.update(**info)

    def on_fit_end(self, model, info):
        self.visualizer.update(**info)
        self.visualizer.close()


def _accuracies(y_true, y_pred):
    """Accuracy and balanced accuracy (mean recall over the classes of y_true)."""
    correct = y_true == y_pred
    recalls = [correct[y_true == label].mean() for label in np.unique(y_true)]
    return float(correct.mean()), float(np.mean(recalls))


class AccuracyHistory(Callback):
    """Record the accuracy of a classifier after every epoch of training.

    After each epoch the callback predicts the given data with the
    parameters the model has at that moment, and stores the accuracy and
    the balanced accuracy. Training is not changed by it: the model ends
    with the same parameters as without the callback in the same training
    loop. The predictions cost time, one pass over the data per recorded
    epoch; ``every`` reduces that.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Data to predict, usually the training data.
    y : array-like of shape (n_samples,)
        Its labels.
    validation_data : tuple (X_val, y_val), optional
        A second dataset to record, usually held-out data.
    every : int, default=1
        Record every ``every``-th epoch.

    Attributes
    ----------
    epochs_ : list of int
        The recorded epochs, counted from 1.
    accuracy_, balanced_accuracy_ : list of float
        On ``X``, after each recorded epoch.
    val_accuracy_, val_balanced_accuracy_ : list of float
        On the validation data; empty without ``validation_data``.

    Notes
    -----
    The values belong to the parameters after the update of the epoch,
    like ``val_loss_history_``. With ``ema_decay`` or ``lookahead`` the
    fitted model holds averaged parameters, and with ``restore_best`` the
    best ones, so its accuracy can differ from the last recorded value.

    The callback works with the supervised prototype models that train by
    gradient steps. A model that does not report its epochs to callbacks
    records nothing, and reading the history then raises an error.

    Examples
    --------
    >>> history = AccuracyHistory(X_train, y_train, validation_data=(X_val, y_val))
    >>> model = GMLVQ(n_prototypes_per_class=1, max_iter=100, callbacks=[history])
    >>> model.fit(X_train, y_train)
    >>> history.val_accuracy_[-1]          # after the last epoch
    >>> history.epochs_[int(np.argmax(history.val_accuracy_))]   # best epoch
    """

    def __init__(self, X, y, validation_data=None, every=1):
        if int(every) < 1:
            raise ValueError(f"every must be at least 1, got {every!r}")
        self._data = [self._checked(X, y, 'X', 'y')]
        if validation_data is not None:
            X_val, y_val = validation_data
            self._data.append(self._checked(X_val, y_val, 'X_val', 'y_val'))
        self.every = int(every)
        self._reset()

    @staticmethod
    def _checked(X, y, name_X, name_y):
        y = np.asarray(y)
        if y.ndim != 1 or len(y) == 0 or len(X) != len(y):
            raise ValueError(
                f"{name_X} and {name_y} must hold the same, non-zero number "
                f"of samples, got {len(X)} and {y.shape}")
        return X, y

    def _reset(self):
        self._epochs = []
        self._scores = [([], []) for _ in self._data]
        self._started = False

    def on_fit_start(self, model, X):
        self._reset()
        self._started = True

    def on_iteration_end(self, model, info):
        epoch = int(info['iteration']) + 1
        if epoch % self.every:
            return
        if 'params' not in info or not hasattr(model, '_snapshot'):
            raise TypeError(
                "AccuracyHistory needs a supervised prototype model that "
                f"trains by gradient steps, got {type(model).__name__}")
        current = model._snapshot(info['params'], info['prototype_labels'])
        self._epochs.append(epoch)
        for (X, y), (plain, balanced) in zip(self._data, self._scores):
            accuracy, balanced_accuracy = _accuracies(y, np.asarray(current.predict(X)))
            plain.append(accuracy)
            balanced.append(balanced_accuracy)

    def _history(self, dataset, column):
        if not self._epochs:
            raise RuntimeError(
                "No epoch was recorded. Pass the callback to the model "
                "(callbacks=[history]) and fit it; a model that does not "
                "report its epochs to callbacks, or fewer epochs than "
                "`every`, records nothing.")
        if dataset >= len(self._scores):
            return []
        return list(self._scores[dataset][column])

    @property
    def epochs_(self):
        self._history(0, 0)
        return list(self._epochs)

    @property
    def accuracy_(self):
        return self._history(0, 0)

    @property
    def balanced_accuracy_(self):
        return self._history(0, 1)

    @property
    def val_accuracy_(self):
        return self._history(1, 0)

    @property
    def val_balanced_accuracy_(self):
        return self._history(1, 1)
