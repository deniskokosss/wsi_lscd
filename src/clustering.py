import typing as tp
import numpy as np
import networkx as nx
from dataclasses import dataclass

from correlation_clustering import cluster_correlation_search



class Clusterer:  # Actually should be tp.Protocol (python>=3.8)
    def fit_predict(self, matrix: tp.Any) -> tp.Any:
        pass

class CorrelationClustering(Clusterer):
    def __init__(self, s=20, max_attempts=2000, max_iters=50000, threshold=0.5):
        super().__init__()
        self.s = s
        self.max_attempts = max_attempts
        self.max_iters = max_iters
        self.threshold = threshold

    def fit_predict(self, matrix: tp.Any) -> tp.Any:
        # X is a precomputed dist matrix
        m = np.array(matrix)
        if np.all(m.diagonal() < 1e-6):
            print("It seems vectorizer produces distance matrix instead of similarity matrix, performing 1 - m")
            m = 1 - m
        elif np.all(m.diagonal() == 1.0):
            pass
        else:
            raise ValueError("It seems vectorizer produces similarity matrix with diagonal != 1.0")
        m = m - self.threshold
        graph = nx.from_numpy_array(m)
        classes, _ = cluster_correlation_search(
            graph, s=self.s, max_attempts=self.max_attempts, max_iters=self.max_iters
        )
        labels = list()
        res = np.zeros(len(matrix))
        print("Distribution of classes:")
        for k, c in enumerate(classes):
            print(k, len(c))
            for idx in c:
                res[idx] = k
        return res
