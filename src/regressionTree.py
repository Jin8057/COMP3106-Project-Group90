# Decision tree regressor from scratch. Same structure as the entropy
# classifier, but splits on variance reduction instead of information gain.

import numpy as np


class Node:
    def __init__(self, value, nSamples, variance):
        self.value = value
        self.nSamples = nSamples
        self.variance = variance
        self.feature = None
        self.threshold = None
        self.gain = 0.0
        self.left = None
        self.right = None

    def isLeaf(self):
        return self.feature is None


class RegressionTree:
    def __init__(self, maxDepth=None, minSamplesLeaf=1, minSamplesSplit=2):
        self.maxDepth = maxDepth
        self.minSamplesLeaf = minSamplesLeaf
        self.minSamplesSplit = minSamplesSplit
        self.root = None
        self.featureNames = None
        self.featureImportance = None

    def fit(self, X, y, featureNames=None):
        if featureNames is None:
            featureNames = [f"feature_{i}" for i in range(np.asarray(X).shape[1])]
        self.featureNames = list(featureNames)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X must be a nonempty 2D matrix matching y")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Features and targets must be finite")

        self.gainTotals = np.zeros(X.shape[1])
        self.root = self.buildNode(X, y, 0)

        total = self.gainTotals.sum()
        if total > 0:
            self.featureImportance = self.gainTotals / total
        else:
            self.featureImportance = np.zeros(X.shape[1])
        return self

    def buildNode(self, X, y, depth):
        n = len(y)
        node = Node(y.mean(), n, y.var())

        # same stopping rules as the classifier
        tooDeep = self.maxDepth is not None and depth >= self.maxDepth
        tooSmall = n < max(self.minSamplesSplit, 2 * self.minSamplesLeaf)
        if node.variance == 0 or tooDeep or tooSmall:
            return node

        feature, threshold, gain = self.findBestSplit(X, y, node.variance)
        if feature is None:
            return node

        goLeft = X[:, feature] <= threshold
        node.feature, node.threshold, node.gain = feature, threshold, gain
        self.gainTotals[feature] += n * gain

        node.left = self.buildNode(X[goLeft], y[goLeft], depth + 1)
        node.right = self.buildNode(X[~goLeft], y[~goLeft], depth + 1)
        return node

    def findBestSplit(self, X, y, parentVariance):
        n = len(y)
        bestGain, bestFeature, bestThreshold = 0.0, None, None

        for j in range(X.shape[1]):
            order = np.argsort(X[:, j], kind="mergesort")
            values = X[order, j]
            targets = y[order]

            # cut only between different values, with enough rows on each side
            cuts = np.flatnonzero(values[:-1] < values[1:]) + 1
            cuts = cuts[(cuts >= self.minSamplesLeaf) & (n - cuts >= self.minSamplesLeaf)]
            if len(cuts) == 0:
                continue

            # cumulative sums give every cut's variance at once:
            # variance = mean of squares - square of mean
            sums = np.cumsum(targets)
            squares = np.cumsum(targets ** 2)
            nLeft = cuts
            nRight = n - cuts
            sumLeft = sums[cuts - 1]
            sqLeft = squares[cuts - 1]
            sumRight = sums[-1] - sumLeft
            sqRight = squares[-1] - sqLeft

            varLeft = sqLeft / nLeft - (sumLeft / nLeft) ** 2
            varRight = sqRight / nRight - (sumRight / nRight) ** 2
            childVariance = nLeft / n * varLeft + nRight / n * varRight
            gains = parentVariance - childVariance

            best = int(np.argmax(gains))
            if gains[best] > bestGain + 1e-12:
                cut = int(cuts[best])
                bestGain = float(gains[best])
                bestFeature = j
                bestThreshold = float(values[cut - 1] / 2 + values[cut] / 2)

        return bestFeature, bestThreshold, bestGain

    def leafForRow(self, row):
        node = self.root
        while not node.isLeaf():
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node

    def predict(self, X):
        if self.root is None:
            raise ValueError("Fit the tree before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return np.array([self.leafForRow(row).value for row in X])

    def predictStd(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return np.array([self.leafForRow(row).variance ** 0.5 for row in X])

    def treeText(self):
        lines = []
        self.addLines(self.root, 0, lines)
        return "\n".join(lines)

    def addLines(self, node, depth, lines):
        pad = "    " * depth
        if node.isLeaf():
            lines.append(f"{pad}Leaf: predict {node.value:.2f}% "
                         f"(samples={node.nSamples}, std={node.variance ** 0.5:.2f})")
            return
        name = self.featureNames[node.feature]
        lines.append(f"{pad}{name} <= {node.threshold:.3g} "
                     f"(samples={node.nSamples}, mean={node.value:.2f}%)")
        self.addLines(node.left, depth + 1, lines)
        lines.append(f"{pad}{name} > {node.threshold:.3g}")
        self.addLines(node.right, depth + 1, lines)