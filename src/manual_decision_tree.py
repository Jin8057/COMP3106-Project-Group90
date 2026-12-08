"""Manual entropy/information-gain decision tree for binary classification.

All tree training and prediction logic is implemented here, without sklearn.tree.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass
class TreeNode:
    # A leaf predicts class proportions; an internal node stores a binary rule.
    samples: int
    up_count: int
    entropy: float
    # Split information is None by default until a valid split is found
    feature_index: int | None = None
    threshold: float | None = None
    gain: float = 0.0

    # Child nodes are optional, leaf nodes have no children
    # Quotes allow a forward reference to the TreeNode class
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None

    @property
    def prob_up(self):
        return self.up_count / self.samples

    @property
    def is_leaf(self):
        return self.feature_index is None


class ManualDecisionTreeClassifier:
    """Binary CART-style classification tree, splitting by information gain.

    Implements entropy, continuous-feature threshold search, recursive splitting,
    prediction, leaf probabilities, and impurity-based feature importance.
    """

    # Constructor
    def __init__(self, max_depth=None, min_samples_leaf=1, min_samples_split=2):
        # Hyperparameters used to control tree growth and prevent overfitting
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split

        # Model attributes initialized before training
        self.root_ = None
        self.feature_names_ = None
        self.feature_importances_ = None
        self.classes_ = np.array([0, 1])

        # Accumulate weighted information gain for feature importance
        self._gain_totals = None

    @staticmethod
    def entropy(up_count, total):
        # Binary entropy H(Y), with 0 log(0) defined as zero
        if total == 0 or up_count == 0 or up_count == total:
            return 0.0
        p = up_count / total
        return -p * np.log2(p) - (1 - p) * np.log2(1 - p)

    @staticmethod
    def _entropy_arrays(up_counts, totals):
        # Vectorized entropy for every candidate threshold
        p = up_counts / totals
        q = 1 - p

        # Handle p=0 or p=1 using the convention 0 * log2(0) = 0
        # Suppress expected warnings from log2(0) during array operations
        with np.errstate(divide="ignore", invalid="ignore"):
            return -(np.where(p > 0, p * np.log2(p), 0.0)
                     + np.where(q > 0, q * np.log2(q), 0.0))

    def _best_split(self, X, y, parent_entropy):
        """Find the feature and threshold that maximize information gain
        X: Feature matrix for samples at the current node
        y: Corresponding binary target labels (0 = Not Up, 1 = Up)
        parent_entropy: Entropy of the current node before splitting
        """
        n, n_features = X.shape
        best_gain, best_feature, best_threshold = 0.0, None, None
        for feature in range(n_features):
            # Only thresholds between distinct adjacent feature values are valid
            order = np.argsort(X[:, feature], kind="mergesort")
            values = X[order, feature]
            labels = y[order]
            positions = np.flatnonzero(values[:-1] < values[1:]) + 1
            positions = positions[(positions >= self.min_samples_leaf)
                                  & (n - positions >= self.min_samples_leaf)]
            if len(positions) == 0:
                continue

            cumulative_up = np.cumsum(labels)
            left_up = cumulative_up[positions - 1]
            right_up = cumulative_up[-1] - left_up
            left_entropy = self._entropy_arrays(left_up, positions)
            right_entropy = self._entropy_arrays(right_up, n - positions)
            weighted_entropy = (positions / n * left_entropy
                                + (n - positions) / n * right_entropy)
            gains = parent_entropy - weighted_entropy
            candidate = int(np.argmax(gains))
            gain = float(gains[candidate])
            if gain > best_gain + 1e-12:
                cut = int(positions[candidate])
                # Midpoint avoids putting existing equal values on opposite sides
                threshold = float(values[cut - 1] / 2 + values[cut] / 2)
                best_gain, best_feature, best_threshold = gain, feature, threshold
        return best_feature, best_threshold, best_gain

    def _build(self, X, y, depth):
        """Recursively create child nodes until a stopping condition is reached."""
        n = len(y)
        up_count = int(y.sum())
        entropy = self.entropy(up_count, n)
        node = TreeNode(samples=n, up_count=up_count, entropy=entropy)

        # Early stopping prevents an overly deep tree from fitting noise.
        if (entropy == 0.0 or
            (self.max_depth is not None and depth >= self.max_depth) or
            n < max(self.min_samples_split, 2 * self.min_samples_leaf)):
            return node

        feature, threshold, gain = self._best_split(X, y, entropy)
        if feature is None:
            return node

        left_mask = X[:, feature] <= threshold
        node.feature_index, node.threshold, node.gain = feature, threshold, gain
        self._gain_totals[feature] += n * gain
        node.left = self._build(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return node

    def fit(self, X, y):
        """Learn the complete tree using training rows only."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f"feature_{i}" for i in range(np.asarray(X).shape[1])]
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2 or len(X) != len(y) or not len(y):
            raise ValueError("X must be a nonempty 2D matrix matching y")
        if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
            raise ValueError("Features must be finite and labels must be binary (0/1)")
        self._gain_totals = np.zeros(X.shape[1], dtype=float)
        self.root_ = self._build(X, y, depth=0)
        total = self._gain_totals.sum()
        self.feature_importances_ = (self._gain_totals / total if total > 0
                                     else np.zeros(X.shape[1]))
        return self

    def _leaf_for_row(self, row):
        node = self.root_
        while not node.is_leaf:
            node = node.left if row[node.feature_index] <= node.threshold else node.right
        return node

    def predict_proba(self, X):
        """Estimate P(class=0) and P(class=1) from each reached leaf."""
        if self.root_ is None:
            raise ValueError("Fit the tree before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        p_up = np.array([self._leaf_for_row(row).prob_up for row in X])
        return np.column_stack([1 - p_up, p_up])

    def predict(self, X):
        """Classify using the largest leaf probability (ties go to class 0)."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


