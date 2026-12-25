import warnings

#suppress warnings
warnings.filterwarnings('ignore')

import argparse
from pathlib import Path
import os
import csv
import json
import zlib
import re
import asyncio
import aiohttp
import dill
import numpy as np
import networkx as nx
import pandas as pd
from scipy.stats import spearmanr as spearmanr_with_nans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, rand_score, homogeneity_score, fowlkes_mallows_score, adjusted_mutual_info_score
from sklearn.metrics import average_precision_score as average_precision_score_orig
from sklearn import metrics
# from correlation_clustering import cluster_correlation_search
from correlation_clustering import cluster_correlation_search
from collections import defaultdict, Counter
from scipy.spatial.distance import cdist, jensenshannon
import hydra
import omegaconf
from tqdm import tqdm

from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import silhouette_score

from vectorizer.interfaces import Sample
import importlib
# import multilang_wsi_evaluation.utils as mwsi_utils

np.random.seed(42)


def load_obj(obj_path: str, default_obj_path: str = ""):
    """Extract an object from a given path.
    Taken from: https://github.com/kedro-org/kedro/blob/e78990c6b606a27830f0d502afa0f639c0830950/kedro/utils.py#L8
    Args:
        obj_path: Path to an object to be extracted, including the object name.
        default_obj_path: Default object path.
    Returns:
        Extracted object.
    Raises:
        AttributeError: When the object does not have the given named attribute.
    """
    obj_path_list = obj_path.rsplit(".", 1)
    obj_path = obj_path_list.pop(0) if len(obj_path_list) > 1 else default_obj_path
    obj_name = obj_path_list[0]
    module_obj = importlib.import_module(obj_path)
    if not hasattr(module_obj, obj_name):
        raise AttributeError(f"Object `{obj_name}` cannot be loaded from `{obj_path}`.")
    return getattr(module_obj, obj_name)


class SummerWSIAdapter:
    def __init__(self, vectorizer_cfg_path, clusterers_cfg_path, metric='from_cfg', best_by='silhouette', benchmark=None):
        self.benchmark = benchmark
        vectorizer_cfg = omegaconf.OmegaConf.load(vectorizer_cfg_path)
        print(vectorizer_cfg)
        self.vectorizer = hydra.utils.instantiate(vectorizer_cfg)
        clusterers_cfg = omegaconf.OmegaConf.load(clusterers_cfg_path)
        clusterers_cfg = omegaconf.OmegaConf.to_container(clusterers_cfg, resolve=True)
        for k,v in clusterers_cfg['clusterer'].items():
            if type(v) in {int, float, str}:
                clusterers_cfg['clusterer'][k] = [v]
        print(clusterers_cfg)
        self.best_by = best_by
        self.clusterers = []
        self.clusterer_configs = []
        for clusterer_cfg in ParameterGrid(clusterers_cfg['clusterer']):
            self.clusterers.append(hydra.utils.instantiate(clusterer_cfg))
            self.clusterer_configs.append(clusterer_cfg)
        if metric == 'precomputed':
            self.distance = lambda x: np.array(x)
        else:
            if metric != 'from_cfg':
                clusterers_cfg['callable_metrics'] = [metric]
            assert len(clusterers_cfg.get('callable_metrics', [])) < 2, "Currently only precomputed or a single distance is supported."
            if clusterers_cfg.get('callable_metrics'):
                def distance_matrix(vectors, metric):
                    matrix = np.ones((len(vectors), len(vectors)))
                    for i in range(len(vectors)):
                        for j in range(len(vectors)):
                            matrix[i][j] = metric(vectors[i], vectors[j])
                            if i == j and matrix[i][j] < 1e-6:
                                matrix[i][j] = 0.0
                    return np.array(matrix)

                metric_fn = load_obj(clusterers_cfg['callable_metrics'][0])
                self.distance = lambda x: distance_matrix(x, metric_fn)


    def clusterize(self, df: pd.DataFrame):
        # columns identifier, cluster, context, indices_target_token
        samples = []
        for _, row in df.iterrows():
            start, end = map(int, row["indexes_target_token"].split(':'))
            if start == end:
                end = start + 1
            sample = Sample(
                context=row['context'],
                begin=start,
                end=end,
                lemma=row.lemma, lang=self.benchmark
            )
            samples.append(sample)

        self.vectorizer.fit(samples)
        vectors = self.vectorizer.predict(samples)
        dist_matrix = self.distance(vectors)
        assert dist_matrix.shape[0] == dist_matrix.shape[1], f"Failed to compute dist matrix, check callable m, {dist_matrix.shape=}"

        best_metric = -100.0
        logs = []
        for clusterer, clusterer_config in zip(self.clusterers, self.clusterer_configs):
            clusters = clusterer.fit_predict(dist_matrix)
            if len(set(clusters)) == 1 or len(set(clusters)) == len(clusters):
                preds = clusters
                continue
            if self.best_by == 'silhouette':
                metric = silhouette_score(dist_matrix, clusters, metric='precomputed')
                if metric > best_metric:
                    best_metric = metric
                    preds = clusters
            logs.append((clusterer_config, clusters, dist_matrix, df))

        Path(f"probs/{benchmark}/{not args.comp_annot}/{model}/{layer}/per_word/").mkdir(exist_ok=True, parents=True)
        with open(Path(f"probs/{benchmark}/{not args.comp_annot}/{model}/{layer}/per_word/{df['lemma'].iloc[0]}.pkl"), "wb") as f:
            dill.dump(logs, f)
        return preds, dist_matrix


class AutoSenseJSDAdapter:
    def __init__(
        self,
        vectorizer_cfg_path,
        metric,
        benchmark=None,
        distance_power=3.0,
        distance_threshold=0.579,
        linkage="average",
        smoothing=0.0,
    ):
        self.benchmark = benchmark
        self.metric = metric
        self.distance_power = distance_power
        self.distance_threshold = distance_threshold
        self.linkage = linkage
        self.smoothing = smoothing

        vectorizer_cfg = omegaconf.OmegaConf.load(vectorizer_cfg_path)
        print(vectorizer_cfg)
        self.vectorizer = hydra.utils.instantiate(vectorizer_cfg)
        if metric == "precomputed":
            self.distance = lambda x: np.array(x)
        else:
            metric_fn = load_obj(metric)
            self.distance = lambda x: self._distance_matrix(x, metric_fn)

    def clusterize(self, df: pd.DataFrame):
        samples = samples_from_df(df, self.benchmark)
        self.vectorizer.fit(samples)
        vectors = self.vectorizer.predict(samples)
        base_dist_matrix = np.array(self.distance(vectors), dtype=float)
        if base_dist_matrix.shape[0] != base_dist_matrix.shape[1]:
            raise ValueError(
                f"AutoSenseJSD expected a square matrix, got {base_dist_matrix.shape}"
            )
        np.fill_diagonal(base_dist_matrix, 0.0)

        cluster_dist_matrix = np.power(
            np.clip(base_dist_matrix, 0.0, None), self.distance_power
        )
        labels = self._cluster(cluster_dist_matrix).astype(int)
        sense_scores = self._one_hot_sense_scores(labels)
        jsd_dist_matrix = self._jsd_distance_matrix(sense_scores)
        return labels, jsd_dist_matrix

    def _distance_matrix(self, vectors, metric):
        matrix = np.ones((len(vectors), len(vectors)))
        for i in range(len(vectors)):
            for j in range(len(vectors)):
                matrix[i][j] = metric(vectors[i], vectors[j])
                if i == j and matrix[i][j] < 1e-6:
                    matrix[i][j] = 0.0
        return np.array(matrix)

    def _cluster(self, dist_matrix):
        kwargs = {
            "n_clusters": None,
            "linkage": self.linkage,
            "distance_threshold": self.distance_threshold,
        }
        try:
            return AgglomerativeClustering(
                metric="precomputed", **kwargs
            ).fit_predict(dist_matrix)
        except TypeError:
            return AgglomerativeClustering(
                affinity="precomputed", **kwargs
            ).fit_predict(dist_matrix)

    def _one_hot_sense_scores(self, labels):
        unique_labels = sorted({int(label) for label in labels.tolist()})
        label_to_index = {label: index for index, label in enumerate(unique_labels)}
        scores = np.zeros((len(labels), len(unique_labels)), dtype=float)
        if self.smoothing > 0 and len(unique_labels) > 1:
            scores.fill(self.smoothing / len(unique_labels))
            peak = 1.0 - self.smoothing + (self.smoothing / len(unique_labels))
        else:
            peak = 1.0
        for row, label in enumerate(labels):
            scores[row, label_to_index[int(label)]] = peak
        return scores

    def _jsd_distance_matrix(self, scores):
        dist = np.zeros((scores.shape[0], scores.shape[0]), dtype=float)
        for i in range(scores.shape[0]):
            for j in range(i + 1, scores.shape[0]):
                d = jensenshannon(scores[i], scores[j])
                dist[i, j] = d
                dist[j, i] = d
        return dist


def benchmark_language(benchmark: str) -> str:
    if benchmark.startswith("dwug_") and len(benchmark) >= len("dwug_") + 2:
        return benchmark[len("dwug_"):len("dwug_") + 2]
    return benchmark


def samples_from_df(df: pd.DataFrame, benchmark: str):
    samples = []
    for _, row in df.iterrows():
        start, end = map(int, row["indexes_target_token"].split(':'))
        if start == end:
            end = start + 1
        samples.append(
            Sample(
                context=row['context'],
                begin=start,
                end=end,
                lemma=row.lemma,
                lang=benchmark,
            )
        )
    return samples


class WSDAdapter:
    def __init__(
        self,
        sense_inventory_cfg_path,
        wsd_cfg_path,
        benchmark=None,
        distance_mode="hard",
    ):
        self.benchmark = benchmark
        self.distance_mode = distance_mode
        sense_inventory_cfg = omegaconf.OmegaConf.load(sense_inventory_cfg_path)
        print(sense_inventory_cfg)
        self.sense_inventory = hydra.utils.instantiate(sense_inventory_cfg)

        wsd_cfg = omegaconf.OmegaConf.load(wsd_cfg_path)
        print(wsd_cfg)
        self.wsd_classifier = hydra.utils.instantiate(wsd_cfg)

    def clusterize(self, df: pd.DataFrame):
        samples = samples_from_df(df, self.benchmark)
        target_word = str(df["lemma"].iloc[0])
        language = benchmark_language(self.benchmark or "")
        senses = self.sense_inventory.infer_sense_descriptions(
            samples, target_word, language
        )
        if len(senses) == 1:
            labels = np.zeros(len(samples), dtype=int)
            dist_matrix = np.zeros((len(samples), len(samples)), dtype=float)
            return labels, dist_matrix

        if self.distance_mode == "soft":
            scores = self.wsd_classifier.score_usages(
                samples, senses, target_word, language
            )
            if scores is None:
                raise ValueError(
                    f"{type(self.wsd_classifier).__name__} does not support soft scores"
                )
            scores = np.array(scores)
            if scores.shape[0] != len(samples):
                raise ValueError(
                    f"WSD classifier returned scores for {scores.shape[0]} usages; expected {len(samples)}"
                )
            labels = scores.argmax(axis=1).astype(int)
            dist_matrix = self._soft_distance_matrix(scores)
        else:
            labels = self.wsd_classifier.classify_usages(
                samples, senses, target_word, language
            )
            labels = np.array(labels, dtype=int)
            if labels.shape[0] != len(samples):
                raise ValueError(
                    f"WSD classifier returned {labels.shape[0]} labels for {len(samples)} usages"
                )
            dist_matrix = (labels[:, None] != labels[None, :]).astype(float)
        return labels, dist_matrix

    def _soft_distance_matrix(self, scores: np.ndarray) -> np.ndarray:
        scores = scores - scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / probs.sum(axis=1, keepdims=True)
        dist = np.zeros((probs.shape[0], probs.shape[0]), dtype=float)
        for i in range(probs.shape[0]):
            for j in range(i + 1, probs.shape[0]):
                d = jensenshannon(probs[i], probs[j])
                dist[i, j] = d
                dist[j, i] = d
        return dist


class DefinitionHDBSCANAdapter:
    """LlamaDictionary-style WSI/LSC adapter.

    This follows the original LlamaDictionary WSI/LSC script: generate one
    definition per usage, embed generated definitions, cluster unique generated
    definitions with HDBSCAN over the precomputed cosine matrix, then assign
    duplicate definitions the same label.
    """

    def __init__(
        self,
        sense_inventory_cfg_path,
        benchmark=None,
        min_definition_token_length=1,
        hdbscan_min_cluster_size=2,
        hdbscan_allow_single_cluster=True,
        hdbscan_cluster_selection_method="leaf",
    ):
        self.benchmark = benchmark
        self.min_definition_token_length = min_definition_token_length
        self.hdbscan_min_cluster_size = hdbscan_min_cluster_size
        self.hdbscan_allow_single_cluster = hdbscan_allow_single_cluster
        self.hdbscan_cluster_selection_method = hdbscan_cluster_selection_method
        self.paper_scores = defaultdict(dict)

        sense_inventory_cfg = omegaconf.OmegaConf.load(sense_inventory_cfg_path)
        print(sense_inventory_cfg)
        self.sense_inventory = hydra.utils.instantiate(sense_inventory_cfg)
        if not hasattr(self.sense_inventory, "generate_usage_definitions"):
            raise TypeError(
                f"{type(self.sense_inventory).__name__} must expose "
                "generate_usage_definitions(usages, target_word, language)"
            )
        if not hasattr(self.sense_inventory, "_embed_definitions"):
            raise TypeError(
                f"{type(self.sense_inventory).__name__} must expose "
                "_embed_definitions(definitions)"
            )

    def clusterize(self, df: pd.DataFrame):
        samples = samples_from_df(df, self.benchmark)
        target_word = str(df["lemma"].iloc[0])
        language = benchmark_language(self.benchmark or "")
        definitions = self.sense_inventory.generate_usage_definitions(
            samples, target_word, language
        )
        if len(definitions) != len(samples):
            raise ValueError(
                f"Definition generator returned {len(definitions)} definitions "
                f"for {len(samples)} usages of {target_word}"
            )

        definitions = [
            self._clean_definition(definition, target_word) for definition in definitions
        ]
        embeddings = np.asarray(self.sense_inventory._embed_definitions(definitions))
        if embeddings.shape[0] != len(definitions):
            raise ValueError(
                f"Definition embedder returned {embeddings.shape[0]} embeddings "
                f"for {len(definitions)} definitions of {target_word}"
            )

        unique_definitions, unique_indices = self._unique_definitions(definitions)
        unique_embeddings = embeddings[unique_indices]
        unique_labels = self._cluster_unique_definitions(unique_embeddings)
        definition_to_label = {
            definition: int(unique_labels[index])
            for index, definition in enumerate(unique_definitions)
        }
        labels = np.array(
            [definition_to_label[definition] for definition in definitions],
            dtype=int,
        )

        distance_matrix = pairwise_distances(embeddings, metric="cosine")
        distance_matrix = np.nan_to_num(distance_matrix, nan=0.0, posinf=1.0, neginf=0.0)
        np.fill_diagonal(distance_matrix, 0.0)

        self.paper_scores.setdefault(target_word, {})
        self.paper_scores[target_word]["apd"] = self._paper_apd(
            unique_embeddings,
            np.asarray(df["grouping"].values)[unique_indices],
        )
        self.paper_scores[target_word]["apdp"] = self._paper_apdp(
            embeddings,
            labels,
            np.asarray(df["grouping"].values),
        )
        return labels, distance_matrix

    def change_scores(self, score_name, gold_lsc_df):
        scores = []
        for lemma in gold_lsc_df.lemma.values:
            if lemma not in self.paper_scores:
                raise KeyError(f"No {score_name} score recorded for {lemma}")
            scores.append(self.paper_scores[lemma][score_name])
        return np.array(scores, dtype=float)

    def _clean_definition(self, definition, target_word):
        definition = str(definition or "").strip()
        definition = " ".join(
            token
            for token in definition.split()
            if len(token) > self.min_definition_token_length
        )
        if not definition or definition.startswith("Please provide"):
            definition = f"the meaning of {target_word}"
        return definition

    def _unique_definitions(self, definitions):
        seen = set()
        unique_definitions = []
        unique_indices = []
        for index, definition in enumerate(definitions):
            if definition in seen:
                continue
            seen.add(definition)
            unique_definitions.append(definition)
            unique_indices.append(index)
        return unique_definitions, np.array(unique_indices, dtype=int)

    def _cluster_unique_definitions(self, embeddings):
        if embeddings.shape[0] == 1:
            return np.zeros(1, dtype=int)
        cluster_input = cosine_similarity(embeddings)
        clusterer = HDBSCAN(
            metric="precomputed",
            allow_single_cluster=self.hdbscan_allow_single_cluster,
            min_cluster_size=self.hdbscan_min_cluster_size,
            cluster_selection_method=self.hdbscan_cluster_selection_method,
        )
        return np.asarray(clusterer.fit(cluster_input).labels_, dtype=int)

    def _paper_apd(self, unique_embeddings, unique_groups):
        e1 = unique_embeddings[unique_groups == 1]
        e2 = unique_embeddings[unique_groups == 2]
        if len(e1) == 0 or len(e2) == 0:
            return 0.0
        return float(cdist(e1, e2, metric="cosine").mean().item())

    def _paper_apdp(self, embeddings, labels, groups):
        e1 = embeddings[groups == 1]
        e2 = embeddings[groups == 2]
        labels1 = labels[groups == 1]
        labels2 = labels[groups == 2]
        if len(e1) == 0 or len(e2) == 0:
            return 0.0
        centroids1 = np.array(
            [e1[labels1 == label].mean(axis=0) for label in np.unique(labels1)]
        )
        centroids2 = np.array(
            [e2[labels2 == label].mean(axis=0) for label in np.unique(labels2)]
        )
        return float(cdist(centroids1, centroids2, metric="canberra").mean().item())


def spearmanr(y, ytrue):
    corr = spearmanr_with_nans(y, ytrue)
    return (
        corr[0] if not np.isnan(corr[0]) else np.float32(0.01),
        corr[1] if not np.isnan(corr[1]) else np.float32(0.01)
    )


def average_precision_score(y_true, y_pred):
    score1 = average_precision_score_orig(y_true, y_pred)
    score2 = average_precision_score_orig([1 if t==0 else 0 for t in y_true], [-t for t in y_pred])
    return (score1 + score2) / 2.0


def hri(clusters_pred, pairs_true, thresh=2.5):
    """
    clusters_pred: columns ["identifier", "cluster"]
    pairs_true: columns ["identifier1", "identifier2", "judgment"]
    """
    df_res = pairs_true.copy()
    df_res = df_res.merge(clusters_pred[["identifier", "cluster"]], left_on="identifier1", right_on='identifier').drop(columns=["identifier"])
    df_res = df_res.merge(clusters_pred[["identifier", "cluster"]], left_on="identifier2", right_on='identifier', suffixes=("1", "2"))

    df_res["correct"] = ((df_res['judgment'] > thresh) == (df_res['cluster1'] == df_res['cluster2'])).astype(int)
    assert df_res.correct.notna().mean() > 0.95, df_res

    return df_res['correct'].mean(), df_res['correct'].isna().mean()




def auto_discretize(arr, num_bins=4):
    # Determine bin edges based on the distribution of values in the array
    bin_edges = np.histogram_bin_edges(arr, bins=num_bins)

    # Discretize the values in 'arr' into the determined bins and assign integers
    result = np.digitize(arr, bin_edges, right=True)

    return result

def purity_score(y_true, y_pred):
    # compute contingency matrix (also called confusion matrix)
    contingency_matrix = metrics.cluster.contingency_matrix(y_true, y_pred)
    # return purity
    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)

def load_gold_lsc(benchmark):
    if benchmark.startswith('dwug_ru'):
        df = pd.read_csv(f'{benchmark}/stats/stats_groupings.csv', sep='\t')
        df = df.rename(columns={'COMPARE':'change_graded'})
    elif benchmark.startswith('dwug_no'):
        df = pd.read_csv(f'{benchmark}/stats/stats_groupings.tsv', sep='\t')
    else:
        df = pd.read_csv(f'{benchmark}/stats/opt/stats_groupings.csv', sep='\t')

    return df


def load_gold_lsc_compare(wic_df):
    df = wic_df.copy()

    compare_group = df[df.grouping1 != df.grouping2]
    print(f"Compare group: {100 * compare_group.shape[0] / df.shape[0]:.2f}% of all judgments")

    gold_df = compare_group.groupby(['lemma'])[['judgment']].mean().reset_index()
    gold_df = gold_df.rename(columns={'judgment': 'change_graded'})
    return gold_df

def load_word_usages(benchmark, target):
    df = pd.read_csv(f'{benchmark}/data/{target}/uses.csv', sep='\t', quoting=csv.QUOTE_NONE)


    if 'dwug_ru12' in benchmark:
        df['grouping'] = [1 if '1700-1916' == i else 2 for i in df['grouping']]
    elif 'dwug_ru23' in benchmark:
        df['grouping'] = [1 if '1918-1990' == i else 2 for i in df['grouping']]
    elif 'dwug_ru13' in benchmark:
        df['grouping'] = [1 if '1700-1916' == i else 2 for i in df['grouping']]
    elif 'dwug_no12' in benchmark:
        df['grouping'] = [1 if '1970-2015' == i else 2 for i in df['grouping']]
    elif 'dwug_no23' in benchmark:
        df['grouping'] = [1 if '1980-1990' == i else 2 for i in df['grouping']]

    if 'dwug_ru' in benchmark:
        df['identifier'] = [str(i) for i in df['identifier']]

    return df

def read_data(benchmark):
    # read targets
    targets = sorted(os.listdir(f'{benchmark}/data/'))

    # read judgments by LM

    gold_wic_dfs = list()
    gold_wsi_dfs = list()
    for i, target in enumerate(targets):

        # read gold judgments
        if 'dwug_no' in benchmark:
            gold_wic_df = pd.read_csv(f'{benchmark}/data_joint/data_joint.tsv', sep='\t')
            gold_wic_df = gold_wic_df[gold_wic_df['lemma']==target][['lemma', 'identifier1', 'identifier2', 'judgment']]
        else:
            gold_wic_df = pd.read_csv(f'{benchmark}/data/{target}/judgments.csv', sep='\t')[['lemma', 'identifier1', 'identifier2', 'judgment']]

        gold_wic_df['id1backup'] = gold_wic_df['identifier1'].astype(str)
        gold_wic_df['id2backup'] = gold_wic_df['identifier2'].astype(str)
        gold_wic_df['identifier1'] = gold_wic_df.apply(lambda x: min(x['id1backup'], x['id2backup']), axis=1)
        gold_wic_df['identifier2'] = gold_wic_df.apply(lambda x: max(x['id1backup'], x['id2backup']), axis=1)
        gold_wic_df = gold_wic_df.drop(columns=['id1backup', 'id2backup'])

        count_annotators = gold_wic_df.groupby(['identifier1', 'identifier2']).size().reset_index(name='nannot')
        if 'maj_' in benchmark:
            gold_wic_df = (1 + (3 * gold_wic_df.sort_values(['identifier1', 'identifier2']).groupby(['lemma', 'identifier1', 'identifier2'])['judgment'].mean())).reset_index()
        else:
            gold_wic_df = gold_wic_df.sort_values(['identifier1', 'identifier2']).groupby(['lemma', 'identifier1', 'identifier2'])['judgment'].mean().reset_index()
        gold_wic_df = gold_wic_df.merge(count_annotators, on=['identifier1', 'identifier2'])


        # ignore noisy word usages (i.e. cluster = -1)

        if benchmark.startswith('dwug_no'):
            gold_wsi_df = pd.read_csv(f'{benchmark}/clusters/{target}.tsv', sep='\t')
        elif 'dwug_ru' in benchmark:
            # not provided, fake wsi data
            gold_wsi_df = load_word_usages(benchmark, target)[['identifier']]
            gold_wsi_df['cluster'] = 0
        else:
            gold_wsi_df = pd.read_csv(f'{benchmark}/clusters/opt/{target}.csv', sep='\t')
        if 'maj_' in benchmark:
            gold_wsi_df['cluster'] = gold_wsi_df['cluster'].apply(lambda x: int(x[len('sense'):] if 'sense' in x else x))


        # add grouping info
        uses = load_word_usages(benchmark, target)
        gold_wsi_df = gold_wsi_df.merge(uses[['identifier', 'context', 'indexes_target_token', 'grouping', 'lemma']], on='identifier')

        uses = uses[['identifier', 'grouping']]
        uses = {row['identifier']: row['grouping'] for _, row in uses.iterrows()}
        # drop judgment pairs referencing identifiers absent from uses —
        # e.g. dwug_la judgments include usage-vs-SENSE-anchor pairs
        # (identifiers like 'acerbus0') that are not usages
        known = {str(k) for k in uses}
        n_pairs0 = len(gold_wic_df)
        gold_wic_df = gold_wic_df[
            gold_wic_df['identifier1'].astype(str).isin(known)
            & gold_wic_df['identifier2'].astype(str).isin(known)
        ]
        if len(gold_wic_df) < n_pairs0:
            print(
                f'{target}: dropped {n_pairs0 - len(gold_wic_df)} judgment '
                f'pairs with non-usage identifiers (sense anchors)'
            )
        gold_wic_df['grouping1'] = [uses[row['identifier1']] for _, row in gold_wic_df.iterrows()]
        gold_wic_df['grouping2'] = [uses[row['identifier2']] for _, row in gold_wic_df.iterrows()]

        if benchmark.startswith('dwug_no'):
            gold_wic_df = gold_wic_df[gold_wic_df['identifier1'].isin(gold_wsi_df['identifier'].unique()) & gold_wic_df['identifier2'].isin(gold_wsi_df['identifier'].unique())]

        gold_wic_dfs.append(gold_wic_df)

        gold_wsi_dfs.append(gold_wsi_df)

    gold_lsc_df = load_gold_lsc(benchmark)[['lemma', 'change_graded']]
    gold_lsc_df_compare = load_gold_lsc_compare(pd.concat(gold_wic_dfs))
    if 'dwug_es' in benchmark:
        gold_lsc_df['lemma'] = gold_lsc_df['lemma'].str.normalize('NFKD')
    gold_lsc_df = gold_lsc_df[gold_lsc_df['lemma'].isin(targets)].sort_values('lemma')
    print(gold_lsc_df.shape, len(targets))

    return gold_wic_dfs, gold_wsi_dfs, gold_lsc_df, gold_lsc_df_compare

def align_wic_pairs(df, gold_df):
    """Join predicted judgments onto gold rows by the usage-pair key.

    `df` (predictions) and `gold_df` (gold annotations) are NOT guaranteed to
    share row order: `df` comes out of a pandas merge whose output order is
    version-dependent (pandas 1.x happened to keep it aligned with the gold
    frame, pandas 2.x does not), which silently corrupted every positional
    zip over the two frames. Returns the gold frame with an extra `pred`
    column, one row per gold pair that has a prediction; the pair key is
    normalized to (min, max) so orientation never matters.
    """
    pred = df[['identifier1', 'identifier2', 'judgment']].copy()
    pred.columns = ['identifier1', 'identifier2', 'pred']
    ids = np.sort(pred[['identifier1', 'identifier2']].astype(str).values, axis=1)
    pred[['identifier1', 'identifier2']] = ids
    pred = pred.drop_duplicates(['identifier1', 'identifier2'])
    merged = gold_df.merge(pred, on=['identifier1', 'identifier2'], how='inner')
    if len(merged) != len(gold_df):
        print(f"align_wic_pairs: {len(gold_df) - len(merged)} gold pairs have no prediction; they are ignored")
    return merged


def WiC(dfs, gold_dfs):
    # store gold judgments and predicted judgments
    y, y_true = list(), list()
    for df, gold_df in zip(dfs, gold_dfs):
        merged = align_wic_pairs(df, gold_df)
        y.extend(merged.pred.values.tolist())
        y_true.extend(merged.judgment.values.tolist())

    return spearmanr(y, y_true)


def WiC_AP(dfs, gold_dfs, count_annotators=False):
    # NOTE: y/y_true intentionally accumulate across the threshold loop and
    # across the mask-metric loop below (they are NOT reset per metric).
    # Preserve the original metric definitions while aligning predicted and gold pairs.
    merged_dfs = [align_wic_pairs(df, gold_df) for df, gold_df in zip(dfs, gold_dfs)]
    y, y_true = list(), list()
    res = {}
    for thresh in [1.5, 2.5, 3.5]:
        for merged in merged_dfs:
            if count_annotators:
                keep = (merged['nannot'] > 1).values
                if not keep.any():
                    continue
                y.extend(merged.pred.values[keep].tolist())
                y_true.extend((merged.judgment.values[keep] > thresh).astype(int).tolist())
            else:
                y.extend(merged.pred.values.tolist())
                y_true.extend((merged.judgment.values > thresh).astype(int).tolist())
        res[f"AP{'2+' if count_annotators else ''}@{thresh:.1f}"] = average_precision_score(y_true, y)
    y, y_true = list(), list()
    count1vs4 = 0
    all_ = 0
    masks = {
        '1vs4': (2.5, lambda x: x.judgment.round().isin([1,4])),
        '1vs2': (1.5, lambda x: x.judgment.round().isin([1,2])),
        '2vs3': (2.5, lambda x: x.judgment.round().isin([2,3])),
        '3vs4': (3.5, lambda x: x.judgment.round().isin([3,4])),
    }
    for metric_name, (thresh, mask_f) in masks.items():
        for merged in merged_dfs:
            mask = mask_f(merged).values
            count1vs4 += mask.sum()
            all_ += len(merged)
            if count_annotators:
                mask2 = ((merged['nannot'] > 1)).values
            else:
                mask2 = np.ones(len(merged), dtype=bool)
            if not (mask & mask2).any():
                continue
            y.extend(merged[mask & mask2].pred.values.tolist())
            y_true.extend((merged[mask & mask2].judgment.values > thresh).astype(int).tolist())
        res[f"AP{'2+' if count_annotators else ''}_{metric_name}"] = average_precision_score(y_true, y)
        res[f"Count{'2+' if count_annotators else ''}_{metric_name}"] = count1vs4 / all_
    return res


def WSI(clusters_per_word, gold_wsi_dfs, gold_wic_dfs, filter_fix=False):
    # wrappers
    clusters_dists = list() # cluster distributions
    clusters_labels = list() # cluster labels
    clusters_metrics = defaultdict(list) # cluster metrics

    for i, (classes, gold_wsi_df, gold_wic_df) in enumerate(
        zip(clusters_per_word, gold_wsi_dfs, gold_wic_dfs)
    ):

        labels = gold_wsi_df.copy()
        labels['cluster'] = classes
        # store cluster labels
        labels = labels.sort_values('identifier')
        clusters_labels.append(classes)

        # compute cluster metrics
        gold_wsi_dfs[i] = gold_wsi_dfs[i].sort_values('identifier')

        if filter_fix:
            print(f"{(gold_wsi_dfs[i].cluster!=-1).sum()=}, {gold_wsi_dfs[i].shape=}")
            labels = labels[(gold_wsi_dfs[i].cluster!=-1).values]
            gold_wsi_dfs[i] = gold_wsi_dfs[i][(gold_wsi_dfs[i].cluster!=-1).values]

        for thr in [1.5, 2.5, 3.5]:
            clusters_metrics[f"human_rand_score@{thr}"].append(hri(labels, gold_wic_df, thresh=thr)[0])
        clusters_metrics['adjusted_rand_score'].append(adjusted_rand_score(labels.cluster.values, gold_wsi_dfs[i].cluster.values))
        clusters_metrics['rand_score'].append(rand_score(labels.cluster.values, gold_wsi_dfs[i].cluster.values))
        clusters_metrics['normalized_mutual_info'].append(normalized_mutual_info_score(labels.cluster.values, gold_wsi_dfs[i].cluster.values))
        clusters_metrics['adjusted_mutual_info'].append(adjusted_mutual_info_score(labels.cluster.values, gold_wsi_dfs[i].cluster.values))
        clusters_metrics['purity'].append(purity_score(labels.cluster.values, gold_wsi_dfs[i].cluster.values))
        clusters_metrics['homogeneity'].append(homogeneity_score(labels.cluster.values, gold_wsi_dfs[i].cluster.values))
        clusters_metrics['fowlkes_mallows'].append(fowlkes_mallows_score(labels.cluster.values, gold_wsi_dfs[i].cluster.values))

        # compute cluster distributions
        classes = labels.groupby('cluster').groups.values()
        count = defaultdict(lambda: defaultdict(int))
        for j, cluster in enumerate(classes):
            for node in cluster:
                time_period = labels.loc[node]['grouping']
                count[time_period][j]+=1

        prob = [[], []]
        for j in range(len(classes)):
            for t, time_period in enumerate(list(count.keys())):
                if j in count[time_period]:
                    prob[t].append(count[time_period][j] / sum(count[time_period].values()))
                else:
                    prob[t].append(0.)

        clusters_dists.append(prob)

    clusters_metrics = {m: np.mean(v) for m, v in clusters_metrics.items()}

    return clusters_metrics, clusters_labels, clusters_dists


def jsd(dists):
    return np.array([jensenshannon(d[0], d[1]) for d in dists])

def apd(dfs):
    return np.array([np.mean(df.judgment.values) for df in dfs])

def LSC_spearman(y, gold_lsc_df):
    y_true = gold_lsc_df.change_graded.values
    return spearmanr(y_true, y)


# ---------------------------------------------------------------------------
# WiC-LLM adapter: two-stage DWUG-style annotation pipeline.
#
# Round 1 (cheap):  GLM vectorizer scores all n*(n-1)/2 pairs → CC clustering
#                   gives a reference set of clusters.
# Round 2+ (LLM):   DWUG combination + exploration edges are sent to the LLM.
#   - Combination: pair every singleton/non-multi-cluster node with one random
#                  usage from each multi-cluster it has not yet been compared to.
#   - Exploration: random walk on 30% of edges from non-assignable nodes
#                  (nodes already compared to every multi-cluster but still
#                  unassigned).
# The LLM scores are merged into the GLM similarity matrix and a final CC pass
# produces the output clustering.
# ---------------------------------------------------------------------------

def _dwug_combination_edges(labels, already_scored, rng):
    """Return combination edges for one DWUG round.

    For each node that is *not* yet a member of a multi-cluster (cluster with
    ≥ 2 members), pick one random representative from every multi-cluster the
    node has not yet been compared to.

    Parameters
    ----------
    labels : np.ndarray of int, shape (n,)
        Current cluster assignment per node.
    already_scored : set of (int, int)
        Pairs (i < j) that have already been annotated.
    rng : np.random.Generator

    Returns
    -------
    set of (int, int)
    """
    n = len(labels)
    cluster_sizes = Counter(labels.tolist())
    multi_clusters = {c for c, sz in cluster_sizes.items() if sz >= 2}

    # index: cluster_id -> list of member indices
    cluster_members = defaultdict(list)
    for idx, c in enumerate(labels):
        cluster_members[c].append(idx)

    edges = set()
    for node in range(n):
        node_cluster = labels[node]
        if node_cluster in multi_clusters:
            continue  # already in a multi-cluster, skip
        # compare this singleton to each multi-cluster it hasn't been compared to
        for mc in multi_clusters:
            members = [m for m in cluster_members[mc] if m != node]
            if not members:
                continue
            # check if any edge to this cluster already exists
            already_compared = any(
                (min(node, m), max(node, m)) in already_scored
                for m in cluster_members[mc]
            )
            if already_compared:
                continue
            partner = int(rng.choice(members))
            edges.add((min(node, partner), max(node, partner)))
    return edges


def _dwug_exploration_edges(labels, already_scored, rng, walk_coverage=0.30):
    """Return exploration edges (random walk) for non-assignable nodes.

    Non-assignable nodes: already compared to every multi-cluster but not
    assigned to any of them.

    Parameters
    ----------
    labels : np.ndarray of int, shape (n,)
    already_scored : set of (int, int)
    rng : np.random.Generator
    walk_coverage : float
        Target fraction of all possible edges from non-assignable nodes.

    Returns
    -------
    set of (int, int)
    """
    n = len(labels)
    cluster_sizes = Counter(labels.tolist())
    multi_clusters = {c for c, sz in cluster_sizes.items() if sz >= 2}

    cluster_members = defaultdict(list)
    for idx, c in enumerate(labels):
        cluster_members[c].append(idx)

    # find non-assignable nodes: singletons compared to every multi-cluster
    non_assignable = []
    for node in range(n):
        if labels[node] in multi_clusters:
            continue
        compared_clusters = set()
        for mc in multi_clusters:
            if any(
                (min(node, m), max(node, m)) in already_scored
                for m in cluster_members[mc]
            ):
                compared_clusters.add(mc)
        if compared_clusters == multi_clusters:
            non_assignable.append(node)

    if not non_assignable or len(non_assignable) < 2:
        return set()

    # budget: 30% of edges within the non-assignable subgraph
    k = len(non_assignable)
    budget = max(k - 1, int(walk_coverage * k * (k - 1) / 2))

    edges = set()
    order = rng.permutation(len(non_assignable)).tolist()
    current = non_assignable[order[0]]
    for _ in range(budget * 2):  # overshoot to fill budget
        if len(edges) >= budget:
            break
        others = [v for v in non_assignable if v != current]
        if not others:
            break
        partner = int(rng.choice(others))
        edges.add((min(current, partner), max(current, partner)))
        current = partner

    return edges


async def _call_llm_async(prompt, config, session, max_retries=5,
                          usage_sink=None):
    """Call the LLM API asynchronously and return the raw text response.

    ``usage_sink`` (a list) receives the completion token count of the
    answer (reasoning + answer tokens), for the cost accounting.
    """
    api_base = config['apiBase']
    model_id = config['model']
    disable_reasoning = config.get('disable_reasoning', True)
    api_key = os.environ.get(config.get('apiKey', ''), '')

    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }
    data = {
        'model': model_id,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': config.get('max_tokens', 8192),
    }
    # vendor_params=False strips vLLM/Qwen-specific fields (chat_template_kwargs,
    # top_k, min_p, repetition_penalty) that OpenAI-compatible providers reject;
    # OpenRouter gets its native reasoning switch instead (as in the CoMeDi impl)
    vendor = config.get('vendor_params', True)
    openrouter = 'openrouter' in api_base
    if disable_reasoning:
        data |= {'temperature': 0.0}
        if vendor:
            data |= {'chat_template_kwargs': {'enable_thinking': False}}
        elif openrouter:
            data |= {'reasoning': {'enabled': False}}
    else:
        data |= {'temperature': 1.0, 'top_p': 0.95, 'presence_penalty': 1.5}
        if vendor:
            data |= {
                'chat_template_kwargs': {'enable_thinking': True},
                'top_k': 20, 'min_p': 0.0, 'repetition_penalty': 1.0,
            }
        elif openrouter:
            data |= {'reasoning': {'enabled': True}}

    extra_body = config.get('extra_body') or {}
    if extra_body:
        data |= extra_body

    # request timeout: with reasoning answers of 3-4k tokens and >64
    # requests in flight a single answer can take 5-10 min, so the old
    # 128 s default produced spurious timeouts + retries (wasted work)
    wait = int(config.get('timeout') or 2**7)
    for attempt in range(max_retries):
        try:
            async with session.post(
                f'{api_base}/chat/completions',
                headers=headers,
                json=data,
                timeout=aiohttp.ClientTimeout(total=wait),
            ) as response:
                response.raise_for_status()
                result = await response.json()
                if 'choices' not in result:
                    # OpenRouter can return HTTP 200 with an error body
                    # (provider hiccup / rate limit) — retryable
                    print(f"LLM API 200-error body: "
                          f"{str(result.get('error', result))[:200]}")
                    raise aiohttp.ClientError('missing choices')
                content = result['choices'][0]['message']['content']
                if content:
                    if usage_sink is not None:
                        usage = result.get('usage') or {}
                        usage_sink.append(usage.get('completion_tokens'))
                    return content.strip()
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            if attempt < max_retries - 1:
                wait = int(config.get('timeout') or 2**7) * 2 ** attempt
                print(f'LLM API error: {e}. Retrying in {wait}s...')
                await asyncio.sleep(wait)
        except Exception:
            import traceback
            traceback.print_exc()
            raise
    return None


def _parse_llm_score(response, default=5):
    """Extract an integer 0-10 score from an LLM response string."""
    if response is None:
        return default
    match = re.search(r'\b(10|[0-9])\b', response)
    if match:
        return int(match.group(1))
    return default


class WiCLLMAdapter:
    """Two-stage DWUG-style WSI adapter.

    Round 1 — GLM + CC (cheap, no LLM calls):
        The GLM vectorizer scores all n*(n-1)/2 pairs and
        ``CorrelationClustering`` (glm2 threshold) produces a reference
        clustering.

    Round 2 — LLM refinement (sparse):
        DWUG combination + exploration edges are selected from the round-1
        clustering and scored by the LLM (0-10 scale).  LLM scores override
        the corresponding GLM similarities in the weight matrix, and a final
        CC pass with ``cc_threshold`` produces the output.

    Optional phases within round 2:
      * ``max_llm_calls_per_word`` — budgeted active selection (uncertainty-
        ranked candidate edges).
      * ``threshold_search`` — per-word CC threshold theta_w estimated from
        oracle answers (Robbins-Monro batches + shrunk logistic refit)
        before the remaining budget is spent on edge refinement.

    All parameters are configured via a hydra YAML (see
    src/conf/wic_llm/q3.5_9b_0shot_0-10_reason.yaml).
    """

    def __init__(
        self,
        # LLM parameters
        prompt,
        model,
        api_base,
        api_key="",
        disable_reasoning=False,
        max_tokens=8192,
        extra_body=None,
        batch_size=50,
        timeout=900,
        # round-1 GLM+CC parameters
        vectorizer_cfg_path="src/conf/vectorizer/glm.yaml",
        clusterer_cfg_path="src/conf/clusterer/correlation_clustering_glm2.yaml",
        glm_metric="vectorizer.glm_vectorizer.norm_l1",
        # round-2 CC parameters
        cc_threshold=5.5,
        exploration_coverage=0.30,
        max_llm_calls_per_word=None,
        threshold_search=None,
        within_cluster_probe=None,
        edge_votes=None,
        cache_tag=None,
        vendor_params=True,
        score_scale=10.0,
        # ablation / baseline switches (see below)
        phase_b=True,
        inject_search_answers=True,
        pair_policy='boundary',
        cc_seed=0,
        # shared
        benchmark=None,
    ):
        self.benchmark = benchmark
        self.cc_threshold = cc_threshold
        # oracle scale: 10 for 0-10 prompts, 4 for DURel 1-4 prompts (yadavP);
        # cc_threshold is expressed on this scale (5.5 resp. 2.5)
        self.score_scale = score_scale
        self.exploration_coverage = exploration_coverage
        self.max_llm_calls_per_word = max_llm_calls_per_word
        # Within-cluster diversity probe: reserve part of the Phase-B budget
        # for the weakest internal links of large round-1 clusters, which the
        # boundary (|sim-theta|) ranking never surfaces (a confidently-fused
        # cluster has high GLM sim throughout, so its cross-sense pairs sit far
        # from theta). Config: {frac, min_size, sample_size}. None disables.
        if isinstance(within_cluster_probe, omegaconf.DictConfig):
            within_cluster_probe = omegaconf.OmegaConf.to_container(
                within_cluster_probe, resolve=True
            )
        self.within_cluster_probe = within_cluster_probe
        # Ensemble voting on pivotal edges (budget-neutral): hold back
        # reserve_frac of the Phase-B budget and spend it re-voting answers
        # that (a) flip the sign of the CC weight vs GLM — the only answers
        # that can change the partition, most dangerous where GLM was
        # confident — or (b) sit in the oracle-uncertain band around the
        # binarization threshold. Injected value = mean of votes, so
        # disagreeing votes average toward neutral and the edge abstains.
        # Config: {reserve_frac, uncertain_band}. None disables.
        if isinstance(edge_votes, omegaconf.DictConfig):
            edge_votes = omegaconf.OmegaConf.to_container(
                edge_votes, resolve=True
            )
        self.edge_votes = edge_votes
        # Ablation / baseline switches (paper, component ablation):
        #   phase_b=False               -> theta-only arm: no edge queries
        #   inject_search_answers=False -> Phase-A answers are NOT substituted
        #                                  into the matrix (pure GLM matrix
        #                                  clustered at theta_w)
        #   pair_policy='random'        -> Phase-B pairs drawn uniformly at
        #                                  random instead of boundary-ranked
        #                                  DWUG candidates (budget baseline)
        #   cc_seed                     -> seed of every CC pass of this
        #                                  adapter; pair with CC_SEED_OFFSET
        #                                  (env) for the annealing streams
        self.phase_b = bool(phase_b)
        self.inject_search_answers = bool(inject_search_answers)
        if pair_policy not in ('boundary', 'random'):
            raise ValueError(
                f'pair_policy must be boundary|random, got {pair_policy!r}'
            )
        self.pair_policy = pair_policy
        self.cc_seed = int(cc_seed)
        # Per-word CC threshold estimation from oracle answers:
        #   {batches, batch_size, step, pseudo_count, pseudo_offset, max_shift}
        # Robbins-Monro batches sample pairs nearest the current theta; a final
        # logistic refit (with pseudo-points shrinking toward the global theta)
        # gives theta_w. None disables (global theta, previous behaviour).
        if isinstance(threshold_search, omegaconf.DictConfig):
            threshold_search = omegaconf.OmegaConf.to_container(
                threshold_search, resolve=True
            )
        self.threshold_search = threshold_search
        self.batch_size = batch_size
        # Resumable per-pair LLM score cache (raw 0-10 scores, keyed by
        # lemma + normalised identifier pair). NOTE: the cache is not keyed by
        # prompt/model, so delete it when the LLM config changes.
        self._llm_cache = None
        # cache_tag isolates score caches of different oracle models
        # (the cache is NOT keyed by model/prompt otherwise)
        _tag = f'_{cache_tag}' if cache_tag else ''
        self._llm_cache_path = (
            Path(f'scores/{benchmark}/wic_llm_active_cache{_tag}.jsonl')
            if benchmark else None
        )
        self.llm_config = {
            'prompt': prompt,
            'model': model,
            'apiBase': api_base,
            'apiKey': api_key,
            'disable_reasoning': disable_reasoning,
            'vendor_params': vendor_params,
            'max_tokens': max_tokens,
            'timeout': int(timeout),
            'extra_body': (
                omegaconf.OmegaConf.to_container(extra_body, resolve=True)
                if extra_body
                else {}
            ),
        }
        self._rng = np.random.default_rng(42)
        # completion tokens of the answers returned by the last
        # _score_pairs_async call (aligned with its scores; None = failure)
        self._last_tokens = []

        # Round-1: instantiate GLM vectorizer and CC clusterer
        vectorizer_cfg = omegaconf.OmegaConf.load(vectorizer_cfg_path)
        self._vectorizer = hydra.utils.instantiate(vectorizer_cfg)
        metric_fn = load_obj(glm_metric)
        self._glm_distance = lambda vecs: self._build_distance_matrix(vecs, metric_fn)

        clusterers_cfg = omegaconf.OmegaConf.load(clusterer_cfg_path)
        clusterers_cfg = omegaconf.OmegaConf.to_container(clusterers_cfg, resolve=True)
        # wrap scalars in lists for ParameterGrid
        for k, v in clusterers_cfg['clusterer'].items():
            if type(v) in {int, float, str}:
                clusterers_cfg['clusterer'][k] = [v]
        self._round1_clusterers = [
            hydra.utils.instantiate(cfg)
            for cfg in ParameterGrid(clusterers_cfg['clusterer'])
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_distance_matrix(vectors, metric_fn):
        n = len(vectors)
        m = np.ones((n, n))
        for i in range(n):
            for j in range(n):
                m[i][j] = metric_fn(vectors[i], vectors[j])
        np.fill_diagonal(m, 0.0)
        return m

    @staticmethod
    def _bold_target(context, indices):
        if not indices or ':' not in str(indices):
            return context
        try:
            start, end = map(int, str(indices).strip().split(':'))
            if start < 0 or end > len(context) or start >= end:
                return context
            return context[:start] + '**' + context[start:end] + '**' + context[end:]
        except (ValueError, IndexError):
            return context

    @staticmethod
    def _extract_target(lemma):
        for suffix in ('_nn', '_vb', '_rb', '_jj'):
            if lemma.endswith(suffix):
                return lemma[: -len(suffix)]
        parts = lemma.rsplit('_', 1)
        return parts[0] if len(parts) > 1 else lemma

    def _build_prompt(self, target, sent1, sent2):
        return self.llm_config['prompt'].format(
            target=target, sent1=sent1, sent2=sent2
        )

    # ------------------------------------------------------------------
    # Round 1: GLM similarity matrix + CC clustering
    # ------------------------------------------------------------------

    def _round1(self, df):
        """Return (labels, glm_sim_matrix) from the GLM+CC round."""
        samples = samples_from_df(df, self.benchmark)
        self._vectorizer.fit(samples)
        vectors = self._vectorizer.predict(samples)
        dist_matrix = self._glm_distance(vectors)

        # CorrelationClustering.fit_predict expects a distance matrix
        # (diagonal ≈ 0) and internally flips to similarity.
        best_labels = None
        best_sil = -np.inf
        for clusterer in self._round1_clusterers:
            labels = clusterer.fit_predict(dist_matrix)
            if len(set(labels)) < 2 or len(set(labels)) == len(labels):
                continue
            sil = silhouette_score(dist_matrix, labels, metric='precomputed')
            if sil > best_sil:
                best_sil = sil
                best_labels = labels

        if best_labels is None:
            best_labels = np.zeros(len(df), dtype=int)

        # Convert distance to similarity for the weight matrix used in round 2.
        # dist_matrix has diagonal=0 (after GLM), so sim = 1 - dist.
        glm_sim_matrix = 1.0 - np.array(dist_matrix, dtype=float)
        np.fill_diagonal(glm_sim_matrix, 1.0)
        return best_labels.astype(int), glm_sim_matrix

    # ------------------------------------------------------------------
    # Round 2: LLM scoring of DWUG-sampled edges
    # ------------------------------------------------------------------

    def _select_llm_edges(self, labels, glm_sim_matrix=None, glm_threshold=None,
                          already=None, budget=None):
        """Select combination + exploration edges from a round-1 clustering.

        When a budget is set (``budget`` arg or ``max_llm_calls_per_word``),
        selection becomes budget-constrained active sampling: DWUG candidate
        edges are ranked by GLM uncertainty (|sim - threshold|, i.e. proximity
        to the CC decision boundary) and only the most uncertain ones are
        kept; any remaining budget is spent on the globally most uncertain
        pairs.  ``already`` (pairs scored in an earlier phase) are excluded
        from the returned set and from the budget.
        """
        already = set(already) if already else set()
        combo = _dwug_combination_edges(labels, already, self._rng)
        explr = _dwug_exploration_edges(
            labels, already | combo, self._rng, self.exploration_coverage
        )
        edges = (combo | explr) - already
        if budget is None:
            budget = self.max_llm_calls_per_word
        if budget is None or glm_sim_matrix is None or glm_threshold is None:
            return edges
        if budget <= 0:
            return set()

        def uncertainty(edge):
            return abs(glm_sim_matrix[edge[0], edge[1]] - glm_threshold)

        if len(edges) >= budget:
            return set(sorted(edges, key=uncertainty)[:budget])
        # fill the remaining budget with the globally most uncertain pairs
        n = len(labels)
        rest = sorted(
            (
                (i, j)
                for i in range(n)
                for j in range(i + 1, n)
                if (i, j) not in edges and (i, j) not in already
            ),
            key=uncertainty,
        )
        return edges | set(rest[: budget - len(edges)])

    @staticmethod
    def _bimodal_margin(sim_sub):
        """Two-block separation of a cluster's internal similarity structure.

        Seeds a 2-way partition with the least-similar member pair, assigns
        every member to the nearer seed, and returns
        (mean within-block sim - mean cross-block sim) / std(all internal
        sims). ~0 for homogeneous clusters; >=1 when the cluster splits into
        two blocks separated by more than one SD of its internal variation.
        """
        m = sim_sub.shape[0]
        if m < 4:
            return 0.0
        off = ~np.eye(m, dtype=bool)
        sd = sim_sub[off].std()
        if sd < 1e-9:
            return 0.0
        masked = sim_sub + np.eye(m) * 10.0
        i, j = np.unravel_index(np.argmin(masked), masked.shape)
        a = sim_sub[:, i] >= sim_sub[:, j]
        if a.sum() < 2 or (~a).sum() < 2:
            return 0.0
        wa = sim_sub[np.ix_(a, a)]
        wb = sim_sub[np.ix_(~a, ~a)]
        within = np.concatenate([
            wa[~np.eye(wa.shape[0], dtype=bool)],
            wb[~np.eye(wb.shape[0], dtype=bool)],
        ]).mean()
        cross = sim_sub[np.ix_(a, ~a)].mean()
        return float((within - cross) / sd)

    def _within_cluster_edges(self, labels, glm_sim_matrix, budget, already,
                              min_size, sample_size, gate_margin=None,
                              lemma=''):
        """Weakest internal links of large clusters (potential fault lines).

        For each cluster with >= ``min_size`` members: farthest-point sample
        ``sample_size`` diverse representatives (distance = 1 - GLM sim), then
        take the lowest-sim pairs among them. These are within-cluster pairs
        GLM is confident about (all above theta) but that are the least similar
        internally -- exactly where a fused cluster would split if the oracle
        says 'different'. Pairs are pooled across clusters and the globally
        lowest-sim ``budget`` are returned.

        ``gate_margin``: if set, probe only clusters whose internal similarity
        shows two-block structure (_bimodal_margin >= gate_margin) — protects
        homogeneous clusters from noise-driven over-splitting.
        """
        already = set(already) if already else set()
        members = defaultdict(list)
        for idx, lab in enumerate(labels):
            members[int(lab)].append(idx)

        candidates = []  # (sim, i, j)
        for lab, mem in sorted(members.items(), key=lambda x: -len(x[1])):
            if len(mem) < min_size:
                continue
            if gate_margin is not None:
                margin = self._bimodal_margin(
                    glm_sim_matrix[np.ix_(mem, mem)]
                )
                probe = margin >= gate_margin
                print(
                    f'[WiCLLM] {lemma}: wcp gate — C{lab} (n={len(mem)}) '
                    f'margin={margin:.2f} {"PROBE" if probe else "skip"}'
                )
                if not probe:
                    continue
            sub = self._fps_sample_idx(mem, glm_sim_matrix, sample_size)
            for a in range(len(sub)):
                for b in range(a + 1, len(sub)):
                    i, j = sub[a], sub[b]
                    e = (min(i, j), max(i, j))
                    if e in already:
                        continue
                    candidates.append((glm_sim_matrix[i, j], e[0], e[1]))
        candidates.sort(key=lambda x: x[0])  # weakest (lowest sim) first
        picked, seen = [], set()
        for _, i, j in candidates:
            if (i, j) in seen:
                continue
            seen.add((i, j))
            picked.append((i, j))
            if len(picked) >= budget:
                break
        return set(picked)

    @staticmethod
    def _fps_sample_idx(members, glm_sim_matrix, m):
        """Farthest-point sample up to m diverse members (distance=1-sim)."""
        members = list(members)
        if len(members) <= m:
            return members
        sub = 1.0 - glm_sim_matrix[np.ix_(members, members)]
        chosen = [int(np.argmin(sub.sum(axis=1)))]  # medoid seed
        while len(chosen) < m:
            d = sub[:, chosen].min(axis=1)
            d[chosen] = -1.0
            chosen.append(int(np.argmax(d)))
        return [members[i] for i in chosen]

    def _cc_labels(self, sim_matrix, threshold):
        """One correlation-clustering pass on ``sim_matrix - threshold``."""
        weight_matrix = sim_matrix - threshold
        graph = nx.from_numpy_array(weight_matrix)
        # seeded: makes configs comparable (annealing noise otherwise swamps
        # small parameter effects, e.g. graft ARI moved .499->.735 run-to-run);
        # src/correlation_clustering.py draws from the global np.random state
        np.random.seed(self.cc_seed)
        classes, _ = cluster_correlation_search(graph)
        labels = np.zeros(sim_matrix.shape[0], dtype=int)
        for k, cluster in enumerate(classes):
            for idx in cluster:
                labels[idx] = k
        return labels

    def _random_pairs(self, n, budget, already):
        """``budget`` unqueried pairs drawn uniformly at random.

        Budget baseline for the paper: same number of strong judgments,
        no boundary ranking. Uses the per-word rng (crc32(lemma)).
        """
        if not budget or budget <= 0:
            return []
        already = set(already)
        iu, ju = np.triu_indices(n, k=1)
        out = []
        for idx in self._rng.permutation(len(iu)):
            e = (int(iu[idx]), int(ju[idx]))
            if e not in already:
                out.append(e)
                if len(out) == budget:
                    break
        return sorted(out)

    def _nearest_pairs(self, sim_matrix, theta, count, queried):
        """The ``count`` unscored pairs with GLM sim nearest ``theta``."""
        n = sim_matrix.shape[0]
        iu, ju = np.triu_indices(n, k=1)
        sims = sim_matrix[iu, ju]
        order = np.argsort(np.abs(sims - theta))
        batch = []
        for idx in order:
            edge = (int(iu[idx]), int(ju[idx]))
            if edge not in queried:
                batch.append(edge)
                if len(batch) == count:
                    break
        return batch

    def _threshold_search_bayes(self, lemma, sim_matrix, theta0,
                                oracle_scores, queried):
        """Sequential Bayesian (QUEST-style) per-word threshold estimation.

        Grid posterior over theta with a Gaussian prior at theta0; the grid
        support [grid_lo, grid_hi] spans the glm1..glm3 thresholds (the
        AnnotRI@1.5/2.5/3.5-optimal granularities), which structurally
        prevents out-of-granularity collapses. Likelihood of a binarized
        answer y at glm sim s: sigma((s - theta)/tau)^y (1-sigma)^(1-y),
        with tau the psychometric slope fitted offline from cached answers.

        Loop: gate batch at theta0 (validated binomial fast path) -> if
        fired, repeatedly (a) update the posterior with ALL answers so far
        (every LLM call is reused at every iteration), (b) query the next
        batch at the posterior median, until the credible interval is
        narrow, the budget or batch cap is hit. theta_w = posterior median.
        Guard: if the word's answers anti-correlate with GLM sim (inverted
        proxy, e.g. tip), fall back to theta0.
        """
        cfg = self.threshold_search
        batch_size = cfg.get('batch_size', 20)
        gate_min_diff = cfg.get('gate_min_diff', 4)
        max_batches = cfg.get('max_batches', 3)
        # tau (psychometric slope) is a nuisance parameter inferred per word:
        # 2-D posterior over (theta, tau), theta read from the marginal.
        # Per-word slopes span 1.2-11.9 on en12 and are unknown for other
        # languages, so no fixed tau is right (a scalar `tau` in the config
        # still forces the old 1-D behaviour if set).
        taus = np.asarray(
            [cfg['tau']] if cfg.get('tau')
            else cfg.get('tau_grid', [0.05, 0.10, 0.15, 0.25, 0.50])
        )
        grid = np.linspace(cfg.get('grid_lo', 0.15), cfg.get('grid_hi', 0.43),
                           cfg.get('grid_n', 57))
        prior_sigma = cfg.get('prior_sigma', 0.06)
        ci_mass = cfg.get('ci_mass', 0.9)
        ci_stop_width = cfg.get('ci_stop_width', 0.05)
        total_budget = self.max_llm_calls_per_word

        answers = []  # (sim, y) accumulated across batches

        def posterior():
            # log-posterior over (theta, tau); flat prior over tau
            logp = np.tile(-0.5 * ((grid - theta0) / prior_sigma) ** 2,
                           (len(taus), 1))
            for s, y in answers:
                ps = 1.0 / (1.0 + np.exp(-(s - grid[None, :])
                                         / taus[:, None]))
                logp += np.log(np.clip(ps if y else 1.0 - ps, 1e-12, None))
            w = np.exp(logp - logp.max())
            return w.sum(axis=0) / w.sum()  # marginal over tau

        def median_and_ci(w):
            c = np.cumsum(w)
            med = grid[np.searchsorted(c, 0.5)]
            lo = grid[np.searchsorted(c, (1 - ci_mass) / 2)]
            hi = grid[min(np.searchsorted(c, 1 - (1 - ci_mass) / 2),
                          len(grid) - 1)]
            return float(med), float(lo), float(hi)

        def run_batch(theta):
            b = batch_size
            if total_budget is not None:
                b = min(b, total_budget - len(queried))
            if b <= 0:
                return None
            batch = self._nearest_pairs(sim_matrix, theta, b, queried)
            if not batch:
                return None
            scores = oracle_scores(batch)
            queried.update(scores)
            for (i, j), raw in scores.items():
                answers.append((float(sim_matrix[i, j]),
                                int(raw >= self.cc_threshold)))
            return scores

        # --- gate batch at theta0 (same test as the v3 gate) ---
        scores = run_batch(theta0)
        if scores is None:
            return float(theta0)
        n_same = sum(1 for _, y in answers if y)
        if abs(n_same - len(answers) / 2) < gate_min_diff:
            print(
                f'[WiCLLM] {lemma}: θ gate not fired ({n_same}/{len(answers)} '
                f'same) — θ_w=θ0={theta0:.3f}, remaining budget → edges'
            )
            return float(theta0)
        print(
            f'[WiCLLM] {lemma}: θ gate FIRED ({n_same}/{len(answers)} same) '
            f'— Bayesian search'
        )

        # --- sequential posterior updates ---
        trail = []
        for t in range(2, max_batches + 1):
            med, lo, hi = median_and_ci(posterior())
            trail.append(f'{med:.3f}[{lo:.3f},{hi:.3f}]')
            if hi - lo < ci_stop_width:
                break
            if run_batch(med) is None:
                break

        # inverted-proxy guard: answers must correlate positively with sim
        sims_a = np.array([s for s, _ in answers])
        ys_a = np.array([y for _, y in answers], dtype=float)
        if ys_a.std() > 0 and sims_a.std() > 0:
            corr = float(np.corrcoef(sims_a, ys_a)[0, 1])
            if corr < 0:
                print(
                    f'[WiCLLM] {lemma}: inverted proxy (corr={corr:.2f}) — '
                    f'θ_w=θ0={theta0:.3f}'
                )
                return float(theta0)

        theta_w, lo, hi = median_and_ci(posterior())
        # tau marginal mode, for diagnostics
        logp = np.tile(-0.5 * ((grid - theta0) / prior_sigma) ** 2,
                       (len(taus), 1))
        for s, y in answers:
            ps = 1.0 / (1.0 + np.exp(-(s - grid[None, :]) / taus[:, None]))
            logp += np.log(np.clip(ps if y else 1.0 - ps, 1e-12, None))
        w2 = np.exp(logp - logp.max())
        tau_mode = float(taus[int(np.argmax(w2.sum(axis=1)))])
        print(
            f'[WiCLLM] {lemma}: bayes θ trail {" → ".join(trail)}; '
            f'final θ_w={theta_w:.3f} [{lo:.3f},{hi:.3f}] '
            f'(n={len(answers)}, τ̂={tau_mode:g})'
        )
        return float(theta_w)

    def _threshold_search(self, lemma, sim_matrix, theta0, oracle_scores, queried):
        """Per-word CC threshold from oracle answers.

        Robbins-Monro root finding on p(same-sense | glm_sim = theta) - 0.5:
        each batch queries the unscored pairs whose GLM similarity is nearest
        the current theta and moves theta against the excess of "same sense"
        answers (oracle score >= cc_threshold).  A final logistic refit over
        all answers, with ``pseudo_count`` pseudo-points per side anchoring
        the crossing at the global theta0 (shrinkage), gives theta_w.

        ``mode: bayes`` dispatches to the sequential Bayesian variant.
        """
        cfg = self.threshold_search
        if cfg.get('mode') == 'bayes':
            return self._threshold_search_bayes(
                lemma, sim_matrix, theta0, oracle_scores, queried
            )
        batches = cfg.get('batches', 3)
        batch_size = cfg.get('batch_size', 10)
        step = cfg.get('step', 0.1)
        pseudo_count = cfg.get('pseudo_count', 5)
        pseudo_offset = cfg.get('pseudo_offset', 0.05)
        max_shift = cfg.get('max_shift', 0.15)
        # v3 gate: after batch 1, continue the search only if the answers
        # reject H0 "theta0 is correct" (boundary pairs split 50/50).
        # gate_min_diff=3 with batch_size=10 is the |#same-5|>=3 binomial
        # test (p~=0.11 under H0); 0/absent disables the gate (v2 behavior).
        gate_min_diff = cfg.get('gate_min_diff', 0)
        total_budget = self.max_llm_calls_per_word

        n = sim_matrix.shape[0]
        iu, ju = np.triu_indices(n, k=1)
        sims = sim_matrix[iu, ju]

        theta = float(theta0)
        traj = [theta]
        for t in range(1, batches + 1):
            b = batch_size
            if total_budget is not None:
                b = min(b, total_budget - len(queried))
            if b <= 0:
                break
            order = np.argsort(np.abs(sims - theta))
            batch = []
            for idx in order:
                edge = (int(iu[idx]), int(ju[idx]))
                if edge not in queried:
                    batch.append(edge)
                    if len(batch) == b:
                        break
            if not batch:
                break
            scores = oracle_scores(batch)
            queried.update(scores)
            y = np.array(
                [s >= self.cc_threshold for s in scores.values()], dtype=float
            )
            if t == 1 and gate_min_diff:
                n_same = int(y.sum())
                if abs(n_same - len(y) / 2) < gate_min_diff:
                    print(
                        f'[WiCLLM] {lemma}: θ gate not fired ({n_same}/{len(y)} '
                        f'same) — θ_w=θ0={theta0:.3f}, remaining budget → edges'
                    )
                    return float(theta0)
                print(
                    f'[WiCLLM] {lemma}: θ gate FIRED ({n_same}/{len(y)} same) '
                    f'— continuing search'
                )
            # p(same|s) increases in s: excess "same" at theta => crossing is lower
            theta -= (step / t) * (y.mean() - 0.5)
            theta = float(np.clip(theta, theta0 - max_shift, theta0 + max_shift))
            traj.append(theta)

        # logistic refit on everything answered so far (+ shrinkage pseudo-points)
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score

        x = np.array([sim_matrix[i, j] for (i, j) in queried])
        y = np.array(
            [queried[e] >= self.cc_threshold for e in queried], dtype=int
        )
        x_fit = np.concatenate([
            x,
            np.full(pseudo_count, theta0 + pseudo_offset),
            np.full(pseudo_count, theta0 - pseudo_offset),
        ])
        y_fit = np.concatenate([y, np.ones(pseudo_count), np.zeros(pseudo_count)])
        lr = LogisticRegression(C=1000.0).fit(x_fit.reshape(-1, 1), y_fit)
        coef = float(lr.coef_[0][0])
        theta_fit = float(-lr.intercept_[0] / coef) if coef > 0 else theta
        theta_w = float(np.clip(theta_fit, theta0 - max_shift, theta0 + max_shift))
        auc = roc_auc_score(y, x) if 0 < y.mean() < 1 else float('nan')
        print(
            f'[WiCLLM] {lemma}: θ search {" → ".join(f"{v:.3f}" for v in traj)}; '
            f'logistic θ_w={theta_w:.3f} (raw {theta_fit:.3f}, '
            f'proxy AUC={auc:.2f}, n={len(queried)})'
        )
        return theta_w

    def _load_llm_cache(self):
        """Cache maps (lemma, id1, id2) -> LIST of scores (one per vote).

        Historical single-vote records load as one-element lists; re-votes
        append in file order, so cache[key][k] is the k-th vote for the pair.
        """
        if self._llm_cache is None:
            self._llm_cache = {}
            if self._llm_cache_path and self._llm_cache_path.exists():
                with open(self._llm_cache_path, encoding='utf-8') as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            key = (rec['lemma'], rec['identifier1'], rec['identifier2'])
                            self._llm_cache.setdefault(key, []).append(
                                float(rec['score'])
                            )
                        except (json.JSONDecodeError, KeyError, ValueError):
                            continue
        return self._llm_cache

    def _append_llm_cache(self, records):
        if not self._llm_cache_path:
            return
        self._llm_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._llm_cache_path, 'a', encoding='utf-8') as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    async def _score_pairs_async(self, pairs):
        prompts = [self._build_prompt(t, s1, s2) for t, s1, s2 in pairs]
        scores = []
        self._last_tokens = []
        async with aiohttp.ClientSession() as session:
            for start in range(0, len(prompts), self.batch_size):
                batch = prompts[start: start + self.batch_size]
                sinks = [[] for _ in batch]
                tasks = [
                    _call_llm_async(p, self.llm_config, session, usage_sink=sk)
                    for p, sk in zip(batch, sinks)
                ]
                responses = await asyncio.gather(*tasks, return_exceptions=True)
                for sk in sinks:
                    self._last_tokens.append(sk[0] if sk else None)
                for resp in responses:
                    # transient failures -> None (caller must NOT cache);
                    # unparseable-but-real responses -> neutral (cacheable,
                    # the response is deterministic anyway)
                    if isinstance(resp, Exception) or resp is None:
                        scores.append(None)
                    else:
                        scores.append(float(_parse_llm_score(
                            resp, default=self.cc_threshold)))
        return scores

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def clusterize(self, df: pd.DataFrame):
        contexts = df['context'].tolist()
        indices = df['indexes_target_token'].tolist()
        lemma = str(df['lemma'].iloc[0])
        target = self._extract_target(lemma)
        n = len(df)

        # Per-word rng: without this, DWUG edge sampling for word k depends on
        # how much rng upstream words consumed (budget-dependent), so the same
        # word gets different exploration edges across configs even when its
        # own parameters are identical — a cross-word contamination that broke
        # per-word A/B comparisons.
        self._rng = np.random.default_rng(zlib.crc32(lemma.encode()))

        # --- Round 1: GLM + CC ---
        print(f'[WiCLLM] {lemma}: round 1 (GLM+CC) on {n} usages')
        r1_labels, glm_sim_matrix = self._round1(df)

        # The GLM clusterer threshold is the decision boundary used in round 1.
        # The final CC pass must use this same threshold so GLM and LLM edges
        # are comparable.  LLM scores (0-10) are rescaled by a shift so that
        # cc_threshold/10 maps exactly onto glm_threshold:
        #   llm_sim_rescaled = (raw/10 - cc_threshold/10) + glm_threshold
        # This preserves the sign of each LLM edge relative to the boundary
        # while placing both GLM and LLM values on the same scale.
        glm_threshold = self._round1_clusterers[0].threshold

        # --- Round 2: oracle plumbing (cache-aware scoring) ---
        ids = df['identifier'].astype(str).tolist()
        cache = self._load_llm_cache()

        def cache_key(i, j):
            a, b = sorted((ids[i], ids[j]))
            return (lemma, a, b)

        votes = {}     # (i, j) -> list of raw scores used this run
        glm_orig = {}  # (i, j) -> pre-injection GLM sim (for flip detection)

        def oracle_scores(pairs_idx, vote=0):
            """Score pairs via cache, querying the LLM only for missing votes.

            Returns {pair: mean of votes 0..vote} — with vote=0 this is the
            plain single-score behaviour.
            """
            to_query = [
                e for e in pairs_idx
                if len(cache.get(cache_key(*e), [])) <= vote
            ]
            if to_query:
                pairs = [
                    (target,
                     self._bold_target(contexts[i], indices[i]),
                     self._bold_target(contexts[j], indices[j]))
                    for i, j in to_query
                ]
                new_scores = asyncio.run(self._score_pairs_async(pairs))
                new_records = []
                n_failed = 0
                toks = self._last_tokens
                for k, ((i, j), raw) in enumerate(zip(to_query, new_scores)):
                    if raw is None:
                        n_failed += 1  # transient API failure: never cached
                        continue
                    key = cache_key(i, j)
                    cache.setdefault(key, []).append(float(raw))
                    new_records.append(dict(
                        lemma=key[0], identifier1=key[1],
                        identifier2=key[2], score=float(raw), vote=vote,
                        tokens=(toks[k] if k < len(toks) else None),
                    ))
                self._append_llm_cache(new_records)
                if n_failed:
                    print(f'[WiCLLM] {lemma}: {n_failed} API failures — '
                          f'neutral for this run, not cached')
            print(
                f'[WiCLLM] {lemma}: {len(pairs_idx) - len(to_query)} cached, '
                f'{len(to_query)} queried'
            )
            out = {}
            for e in pairs_idx:
                if e not in glm_orig:
                    glm_orig[e] = float(glm_sim_matrix[e[0], e[1]])
                got = cache.get(cache_key(*e), [])[:vote + 1]
                votes[e] = got if got else [float(self.cc_threshold)]
                out[e] = float(np.mean(votes[e]))
            return out

        def budget_used():
            return sum(len(v) for v in votes.values())

        queried = {}  # (i, j) -> current aggregated oracle score, all phases

        # --- Phase A (optional): per-word threshold search ---
        theta_w = glm_threshold
        if self.threshold_search and self.max_llm_calls_per_word:
            theta_w = self._threshold_search(
                lemma, glm_sim_matrix, glm_threshold, oracle_scores, queried
            )

        # 0.55 for cc_threshold=5.5/scale 10; 0.625 for 2.5/scale 4
        llm_neutral = self.cc_threshold / self.score_scale

        def inject(pairs_scores):
            """Override GLM sims with rescaled oracle scores (theta_w-aligned)."""
            for (i, j), raw in pairs_scores.items():
                sim = (raw / self.score_scale - llm_neutral) + theta_w
                glm_sim_matrix[i, j] = sim
                glm_sim_matrix[j, i] = sim

        labels_sel = r1_labels
        if queried and not self.inject_search_answers:
            print(
                f'[WiCLLM] {lemma}: {len(queried)} search answers NOT injected '
                f'(inject_search_answers=False)'
            )
        elif queried:
            inject(queried)
            labels_sel = self._cc_labels(glm_sim_matrix, theta_w)
            print(
                f'[WiCLLM] {lemma}: reclustered at θ_w={theta_w:.3f} → '
                f'{len(set(labels_sel.tolist()))} clusters'
            )

        # --- Phase B: budgeted active edge selection ---
        budget_left = None
        if self.max_llm_calls_per_word is not None:
            budget_left = max(0, self.max_llm_calls_per_word - budget_used())
        if not self.phase_b:
            budget_left = 0
            print(f'[WiCLLM] {lemma}: phase B disabled (theta-only arm)')
        # ensemble-vote reserve comes out of the Phase-B budget
        vote_reserve = 0
        if self.edge_votes and budget_left:
            vote_reserve = int(round(
                self.edge_votes.get('reserve_frac', 0.33) * budget_left
            ))
            budget_left = budget_left - vote_reserve

        # Phase B0 (optional): within-cluster diversity probe of large clusters
        if self.within_cluster_probe and budget_left:
            wcp = self.within_cluster_probe
            probe_budget = min(
                budget_left,
                int(round(wcp.get('frac', 0.5) * budget_left)),
            )
            probe_edges = sorted(self._within_cluster_edges(
                labels_sel, glm_sim_matrix, probe_budget,
                already=queried.keys(),
                min_size=wcp.get('min_size', 15),
                sample_size=wcp.get('sample_size', 12),
                gate_margin=wcp.get('gate_margin'),
                lemma=lemma,
            ))
            print(
                f'[WiCLLM] {lemma}: within-cluster probe — {len(probe_edges)} '
                f'weakest-link pairs (budget {probe_budget})'
            )
            if probe_edges:
                pscores = oracle_scores(probe_edges)
                inject(pscores)
                queried.update(pscores)
                labels_sel = self._cc_labels(glm_sim_matrix, theta_w)
                print(
                    f'[WiCLLM] {lemma}: after probe → '
                    f'{len(set(labels_sel.tolist()))} clusters'
                )
            budget_left = max(0, self.max_llm_calls_per_word - len(queried))

        if self.pair_policy == 'random':
            llm_edges = self._random_pairs(n, budget_left, queried.keys())
        else:
            llm_edges = sorted(self._select_llm_edges(
                labels_sel, glm_sim_matrix, theta_w,
                already=queried.keys(), budget=budget_left,
            ))
        budget_note = (
            f' (budget {self.max_llm_calls_per_word})'
            if self.max_llm_calls_per_word else ''
        )
        print(
            f'[WiCLLM] {lemma}: round 2 — {len(llm_edges)} / {n*(n-1)//2} pairs sent to LLM'
            + budget_note
        )

        if llm_edges:
            scores = oracle_scores(llm_edges)
            inject(scores)
            queried.update(scores)

        # --- Phase B2 (optional): verification re-votes on pivotal answers ---
        if self.edge_votes and vote_reserve:
            band = self.edge_votes.get('uncertain_band', 1.5)
            singles = [e for e in votes if len(votes[e]) == 1]

            def is_flip(e):
                oracle_side = votes[e][0] / 10.0 - llm_neutral
                glm_side = glm_orig[e] - theta_w
                return oracle_side * glm_side < 0

            flips = sorted(
                (e for e in singles if is_flip(e)),
                key=lambda e: -abs(glm_orig[e] - theta_w),
            )
            mids = sorted(
                (e for e in singles
                 if not is_flip(e)
                 and abs(votes[e][0] - float(self.cc_threshold)) <= band),
                key=lambda e: abs(votes[e][0] - float(self.cc_threshold)),
            )
            verify = (flips + mids)[:vote_reserve]
            if verify:
                rescores = oracle_scores(verify, vote=1)
                # pairs may have <2 votes if a re-vote failed transiently
                # (fallback scores are not cached and not appended to votes)
                neutral = float(self.cc_threshold)
                reversed_n = sum(
                    1 for e in verify
                    if len(votes[e]) >= 2
                    and (votes[e][0] - neutral) * (votes[e][1] - neutral) < 0
                )
                inject(rescores)
                queried.update(rescores)
                print(
                    f'[WiCLLM] {lemma}: verified {len(verify)} pivotal answers '
                    f'({min(len(flips), vote_reserve)} sign-flips, rest mid-scale); '
                    f'{reversed_n} second votes disagreed with the first'
                )

        print(f'[WiCLLM] {lemma}: total oracle answers used: {budget_used()}')

        # --- Final CC pass on the merged similarity matrix ---
        weight_matrix = glm_sim_matrix - theta_w
        graph = nx.from_numpy_array(weight_matrix)
        # seeded for run-to-run comparability (see _cc_labels)
        np.random.seed(self.cc_seed)
        classes, _ = cluster_correlation_search(graph)

        labels = np.zeros(n, dtype=int)
        print('Distribution of classes:')
        for k, cluster in enumerate(classes):
            print(k, len(cluster))
            for idx in cluster:
                labels[idx] = k

        # Distance matrix: 1 - similarity
        dist_matrix = 1.0 - glm_sim_matrix
        np.fill_diagonal(dist_matrix, 0.0)
        return labels, dist_matrix


class ClusterWiCLLMMergeAdapter(WiCLLMAdapter):
    """GLM overclustering followed by cluster-level LLM WiC merges.

    GLM is used only to make small initial clusters and representative choices.
    The final merge decisions are made by LLM WiC probes between clusters, so
    GLM and LLM scores never need to share a calibrated scale.
    """

    def __init__(
        self,
        prompt,
        model,
        api_base,
        api_key="",
        disable_reasoning=False,
        max_tokens=8192,
        extra_body=None,
        batch_size=50,
        vectorizer_cfg_path="src/conf/vectorizer/glm.yaml",
        clusterer_cfg_path="src/conf/clusterer/correlation_clustering_glm1.yaml",
        glm_metric="vectorizer.glm_vectorizer.norm_l1",
        llm_threshold=5.5,
        candidate_cluster_limit=10,
        max_source_cluster_size=9,
        benchmark=None,
    ):
        super().__init__(
            prompt=prompt,
            model=model,
            api_base=api_base,
            api_key=api_key,
            disable_reasoning=disable_reasoning,
            max_tokens=max_tokens,
            extra_body=extra_body,
            batch_size=batch_size,
            vectorizer_cfg_path=vectorizer_cfg_path,
            clusterer_cfg_path=clusterer_cfg_path,
            glm_metric=glm_metric,
            cc_threshold=llm_threshold,
            exploration_coverage=0.0,
            benchmark=benchmark,
        )
        self.llm_threshold = llm_threshold
        self.candidate_cluster_limit = candidate_cluster_limit
        self.max_source_cluster_size = max_source_cluster_size

    @staticmethod
    def _cluster_members(labels):
        members = defaultdict(list)
        for idx, label in enumerate(labels):
            members[int(label)].append(idx)
        return members

    def _candidate_clusters(self, c_label, current_members):
        c_size = len(current_members[c_label])
        candidates = [
            (label, len(members))
            for label, members in current_members.items()
            if label != c_label and len(members) >= c_size
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        return [label for label, _ in candidates[: self.candidate_cluster_limit]]

    @staticmethod
    def _closest_glm_pair(c_members, t_members, dist_matrix):
        c_members = list(c_members)
        t_members = list(t_members)
        submatrix = dist_matrix[np.ix_(c_members, t_members)]
        c_pos, t_pos = np.unravel_index(int(np.argmin(submatrix)), submatrix.shape)
        return c_members[c_pos], t_members[t_pos], float(submatrix[c_pos, t_pos])

    @staticmethod
    def _compact_labels(labels):
        remap = {}
        compact = np.zeros(len(labels), dtype=int)
        for idx, label in enumerate(labels):
            label = int(label)
            if label not in remap:
                remap[label] = len(remap)
            compact[idx] = remap[label]
        return compact

    def clusterize(self, df: pd.DataFrame):
        contexts = df["context"].tolist()
        indices = df["indexes_target_token"].tolist()
        lemma = str(df["lemma"].iloc[0])
        target = self._extract_target(lemma)
        n = len(df)
        if n <= 1:
            labels = np.zeros(n, dtype=int)
            return labels, np.zeros((n, n), dtype=float)

        print(f"[ClusterWiCLLM] {lemma}: round 1 (GLM1+CC) on {n} usages")
        r1_labels, glm_sim_matrix = self._round1(df)
        glm_dist_matrix = 1.0 - glm_sim_matrix
        np.fill_diagonal(glm_dist_matrix, 0.0)

        current_labels = r1_labels.astype(int).copy()
        initial_members = self._cluster_members(current_labels)
        worklist = sorted(
            initial_members,
            key=lambda label: (len(initial_members[label]), label),
        )
        print(
            f"[ClusterWiCLLM] {lemma}: round 2 cluster WiC merge "
            f"from {len(initial_members)} initial clusters"
        )

        merges = 0
        llm_calls = 0
        for c_label in worklist:
            current_members = self._cluster_members(current_labels)
            if c_label not in current_members:
                continue
            if len(current_members[c_label]) > self.max_source_cluster_size:
                continue

            candidates = self._candidate_clusters(c_label, current_members)
            if not candidates:
                continue

            for t_label in candidates:
                current_members = self._cluster_members(current_labels)
                if c_label not in current_members or t_label not in current_members:
                    continue

                i, j, glm_distance = self._closest_glm_pair(
                    current_members[c_label],
                    current_members[t_label],
                    glm_dist_matrix,
                )
                pairs = [
                    (
                        target,
                        self._bold_target(contexts[i], indices[i]),
                        self._bold_target(contexts[j], indices[j]),
                    )
                ]
                scores = self._score_pairs_async(pairs)
                scores = asyncio.run(scores)
                llm_calls += len(scores)

                if not scores:
                    continue

                score_text = ", ".join(f"{score:g}" for score in scores)
                print(
                    f"[ClusterWiCLLM] {lemma}: C{c_label}({len(current_members[c_label])}) "
                    f"-> C{t_label}({len(current_members[t_label])}) "
                    f"closest_pair=({i},{j}) glm_dist={glm_distance:.4f} "
                    f"scores=[{score_text}]"
                )
                if scores[0] > self.llm_threshold:
                    current_labels[current_labels == c_label] = t_label
                    merges += 1
                    print(
                        f"[ClusterWiCLLM] {lemma}: merged C{c_label} into C{t_label}"
                    )
                    break

        labels = self._compact_labels(current_labels)
        dist_matrix = (labels[:, None] != labels[None, :]).astype(float)
        print(
            f"[ClusterWiCLLM] {lemma}: {merges} merges, {llm_calls} LLM calls, "
            f"{len(set(labels.tolist()))} final clusters"
        )
        return labels, dist_matrix


class SetQueryWiCLLMAdapter(WiCLLMAdapter):
    """GLM round-1 clustering refined by set-level LLM queries.

    Two query types over the round-1 structure (both amortize one reasoning
    session over many usages, unlike pairwise WiC):

    * Purity: a diverse (farthest-point) sample of a cluster is sent to the
      LLM, which groups the usages by sense. A multi-group answer yields
      (a) a threshold constraint  theta > theta_split(cluster)  — the MST
      bottleneck similarity above which the cluster's positive-edge graph
      disconnects — and (b) negative edges across the returned groups plus
      positive edges within them.
    * Merge: samples from the two clusters of a close pair are sent; a
      'same' verdict yields  theta < theta_merge(c1,c2)  (mean cross-cluster
      similarity, where net cross attraction turns positive) and positive
      cross edges; 'different' yields negative cross edges.

    theta_w minimizes constraint violations (1-D scan, tie-break nearest the
    global theta0); the final CC pass runs on the edge-injected matrix at
    theta_w. Set verdicts never hard-merge/split: edges are injected and CC
    arbitrates globally, bounding the blast radius of a bad verdict.
    """

    PURITY_TEMPLATE = (
        "You are given {m} usages of the word '{target}', numbered 1 to {m}. "
        "The word is marked with **asterisks**.\n\n{usages}\n\n"
        "Group the usages by the meaning of '{target}': usages where "
        "'{target}' has the same meaning belong to the same group.\n"
        "Answer with ONLY a JSON list of groups, where each group is a list "
        "of usage numbers, e.g. [[1, 2, 5], [3, 4]]. Every usage number must "
        "appear in exactly one group. Do not write any explanation or "
        "analysis — output just the JSON array."
    )
    MERGE_TEMPLATE = (
        "Group A contains usages of the word '{target}' "
        "(marked with **asterisks**):\n{usages_a}\n\n"
        "Group B contains usages of the word '{target}':\n{usages_b}\n\n"
        "Within each group, '{target}' is used in one meaning. "
        "Do Group A and Group B use '{target}' in the same meaning?\n"
        "Answer with a single word: 'same' or 'different'."
    )

    def __init__(
        self,
        model,
        api_base,
        api_key="",
        disable_reasoning=False,
        max_tokens=6144,
        extra_body=None,
        batch_size=16,
        vectorizer_cfg_path="src/conf/vectorizer/glm.yaml",
        clusterer_cfg_path="src/conf/clusterer/correlation_clustering_glm2.yaml",
        glm_metric="vectorizer.glm_vectorizer.norm_l1",
        cc_threshold=5.5,
        # set-query parameters
        purity_sample_size=16,
        merge_sample_size=8,
        min_cluster_size=5,
        max_purity_queries=8,
        max_merge_queries=7,
        set_pos_score=8.0,
        set_neg_score=2.0,
        snippet_window=150,
        benchmark=None,
    ):
        super().__init__(
            prompt="",  # pairwise template unused
            model=model,
            api_base=api_base,
            api_key=api_key,
            disable_reasoning=disable_reasoning,
            max_tokens=max_tokens,
            extra_body=extra_body,
            batch_size=batch_size,
            vectorizer_cfg_path=vectorizer_cfg_path,
            clusterer_cfg_path=clusterer_cfg_path,
            glm_metric=glm_metric,
            cc_threshold=cc_threshold,
            exploration_coverage=0.0,
            benchmark=benchmark,
        )
        self.purity_sample_size = purity_sample_size
        self.merge_sample_size = merge_sample_size
        self.min_cluster_size = min_cluster_size
        self.max_purity_queries = max_purity_queries
        self.max_merge_queries = max_merge_queries
        self.set_pos_score = set_pos_score
        self.set_neg_score = set_neg_score
        self.snippet_window = snippet_window
        self._set_cache = None
        self._set_cache_path = (
            Path(f'scores/{benchmark}/set_query_cache.jsonl') if benchmark else None
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _snippet(self, context, indices):
        """Bold the target and truncate to ±snippet_window chars around it."""
        bolded = self._bold_target(context, indices)
        pos = bolded.find('**')
        if pos == -1:
            return bolded[: 2 * self.snippet_window]
        end = bolded.find('**', pos + 2) + 2
        lo = max(0, pos - self.snippet_window)
        hi = min(len(bolded), end + self.snippet_window)
        return (('…' if lo > 0 else '') + bolded[lo:hi]
                + ('…' if hi < len(bolded) else ''))

    @staticmethod
    def _fps_sample(members, dist_matrix, m, rng):
        """Farthest-point sample of up to m members (diverse representatives)."""
        members = list(members)
        if len(members) <= m:
            return members
        sub = dist_matrix[np.ix_(members, members)]
        chosen = [int(np.argmin(sub.sum(axis=1)))]  # medoid seed
        while len(chosen) < m:
            d = sub[:, chosen].min(axis=1)
            d[chosen] = -1.0
            chosen.append(int(np.argmax(d)))
        return [members[i] for i in chosen]

    @staticmethod
    def _theta_split(sim_matrix, members):
        """Similarity of the weakest MST link: above it the cluster's
        positive-edge graph disconnects, so CC can split it."""
        from scipy.sparse.csgraph import minimum_spanning_tree
        sub = 1.0 - sim_matrix[np.ix_(members, members)]
        sub = sub - sub.min() + 1e-6  # keep zero-distance edges in the graph
        np.fill_diagonal(sub, 0.0)
        mst = minimum_spanning_tree(sub).toarray()
        bottleneck_dist = mst.max() + sub.min() - 1e-6
        return float(1.0 - bottleneck_dist)

    @staticmethod
    def _theta_merge(sim_matrix, m1, m2):
        """Mean cross similarity: below it net cross attraction is positive."""
        return float(np.mean(sim_matrix[np.ix_(m1, m2)]))

    @staticmethod
    def _solve_theta(constraints, theta0):
        """1-D scan minimizing violated constraints, tie-break nearest theta0.

        constraints: list of ('gt'|'lt', bound).
        """
        if not constraints:
            return float(theta0), 0
        eps = 1e-4
        cands = [float(theta0)]
        for kind, bound in constraints:
            cands.append(bound + eps if kind == 'gt' else bound - eps)

        def violations(t):
            return sum(
                (t <= b) if k == 'gt' else (t >= b) for k, b in constraints
            )

        best = min(cands, key=lambda t: (violations(t), abs(t - theta0)))
        return float(best), int(violations(best))

    def _parse_purity(self, response, m):
        """Extract a grouping (list of lists of 1-based ints) or None."""
        if not response:
            return None
        matches = re.findall(r'\[\s*\[[\s\S]*?\]\s*\]', response)
        for cand in reversed(matches):
            try:
                groups = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if not isinstance(groups, list) or not groups:
                continue
            flat = [x for g in groups if isinstance(g, list) for x in g]
            if (flat and all(isinstance(x, int) and 1 <= x <= m for x in flat)
                    and len(set(flat)) == len(flat)):
                return [[x - 1 for x in g] for g in groups if g]
        return None

    @staticmethod
    def _parse_merge(response):
        if not response:
            return None
        text = response.strip().lower()
        has_same = re.search(r'\bsame\b', text) is not None
        has_diff = re.search(r'\bdifferent\b', text) is not None
        if has_same == has_diff:
            return None
        return 'same' if has_same else 'different'

    # ------------------------------------------------------------------
    # cached set-query LLM calls
    # ------------------------------------------------------------------

    def _load_set_cache(self):
        if self._set_cache is None:
            self._set_cache = {}
            if self._set_cache_path and self._set_cache_path.exists():
                with open(self._set_cache_path, encoding='utf-8') as f:
                    for line in f:
                        try:
                            rec = json.loads(line)
                            self._set_cache[rec['key']] = rec['response']
                        except (json.JSONDecodeError, KeyError):
                            continue
        return self._set_cache

    def _complete(self, keyed_prompts):
        """keyed_prompts: list of (cache_key, prompt). Returns responses list."""
        cache = self._load_set_cache()
        todo = [(k, p) for k, p in keyed_prompts if k not in cache]

        async def run(prompts):
            results = []
            async with aiohttp.ClientSession() as session:
                for start in range(0, len(prompts), self.batch_size):
                    batch = prompts[start:start + self.batch_size]
                    tasks = [
                        _call_llm_async(p, self.llm_config, session)
                        for p in batch
                    ]
                    responses = await asyncio.gather(*tasks, return_exceptions=True)
                    for r in responses:
                        results.append(None if isinstance(r, Exception) else r)
            return results

        if todo:
            responses = asyncio.run(run([p for _, p in todo]))
            records = []
            for (key, _), resp in zip(todo, responses):
                if resp is not None:
                    cache[key] = resp
                    records.append({'key': key, 'response': resp})
            if records and self._set_cache_path:
                self._set_cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self._set_cache_path, 'a', encoding='utf-8') as f:
                    for rec in records:
                        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return [cache.get(k) for k, _ in keyed_prompts]

    # ------------------------------------------------------------------
    # main entry point
    # ------------------------------------------------------------------

    def clusterize(self, df: pd.DataFrame):
        contexts = df['context'].tolist()
        indices = df['indexes_target_token'].tolist()
        ids = df['identifier'].astype(str).tolist()
        lemma = str(df['lemma'].iloc[0])
        target = self._extract_target(lemma)
        n = len(df)
        if n <= 1:
            return np.zeros(n, dtype=int), np.zeros((n, n), dtype=float)

        print(f'[SetQuery] {lemma}: round 1 (GLM+CC) on {n} usages')
        r1_labels, glm_sim_matrix = self._round1(df)
        glm_dist_matrix = 1.0 - glm_sim_matrix
        theta0 = self._round1_clusterers[0].threshold

        members = defaultdict(list)
        for idx, lab in enumerate(r1_labels):
            members[int(lab)].append(idx)
        big = sorted(
            (c for c in members if len(members[c]) >= self.min_cluster_size),
            key=lambda c: -len(members[c]),
        )

        def snip(i):
            return self._snippet(contexts[i], indices[i])

        def key_for(qtype, sample):
            return f'{lemma}|{qtype}|' + ','.join(sorted(ids[i] for i in sample))

        constraints = []  # ('gt'|'lt', bound)
        edge_scores = {}  # (i,j) -> raw 0-10 score

        def add_edge(i, j, raw):
            edge_scores[(min(i, j), max(i, j))] = raw

        # --- purity pass -------------------------------------------------
        purity_clusters = big[: self.max_purity_queries]
        purity_samples = {
            c: self._fps_sample(
                members[c], glm_dist_matrix, self.purity_sample_size, self._rng
            )
            for c in purity_clusters
        }
        keyed = []
        for c in purity_clusters:
            sample = purity_samples[c]
            usages = '\n'.join(
                f'{k + 1}. {snip(i)}' for k, i in enumerate(sample)
            )
            prompt = self.PURITY_TEMPLATE.format(
                m=len(sample), target=target, usages=usages
            )
            keyed.append((key_for('purity', sample), prompt))
        responses = self._complete(keyed)

        impure = 0
        for c, resp in zip(purity_clusters, responses):
            sample = purity_samples[c]
            groups = self._parse_purity(resp, len(sample))
            if groups is None:
                print(f'[SetQuery] {lemma}: C{c} purity answer unparsable, skipped')
                continue
            if len(groups) == 1:
                continue
            impure += 1
            sizes = "+".join(str(len(g)) for g in groups)
            # A threshold constraint is only warranted when the cluster splits
            # into substantial parts: an outlier split (e.g. 15+1) is an
            # edge-level fact and raising theta for it would shatter the rest
            # of the word's structure.
            second_largest = sorted((len(g) for g in groups), reverse=True)[1]
            substantial = second_largest >= max(2, round(0.25 * len(sample)))
            if substantial:
                bound = self._theta_split(glm_sim_matrix, members[c])
                constraints.append(('gt', bound))
                print(
                    f'[SetQuery] {lemma}: C{c} (|{len(members[c])}|) impure '
                    f'({sizes}) → θ > {bound:.3f}'
                )
            else:
                print(
                    f'[SetQuery] {lemma}: C{c} (|{len(members[c])}|) outlier '
                    f'split ({sizes}) → edges only, no θ constraint'
                )
            for gi, g1 in enumerate(groups):
                for gj in range(gi + 1, len(groups)):
                    for a in g1:
                        for b in groups[gj]:
                            add_edge(sample[a], sample[b], self.set_neg_score)
                for a_pos in range(len(g1)):
                    for b_pos in range(a_pos + 1, len(g1)):
                        add_edge(sample[g1[a_pos]], sample[g1[b_pos]],
                                 self.set_pos_score)

        # --- merge pass ---------------------------------------------------
        pair_cands = sorted(
            (
                (self._theta_merge(glm_sim_matrix, members[c1], members[c2]), c1, c2)
                for pi, c1 in enumerate(big)
                for c2 in big[pi + 1:]
            ),
            reverse=True,
        )[: self.max_merge_queries]

        merge_samples, keyed = [], []
        for _, c1, c2 in pair_cands:
            s1 = self._fps_sample(
                members[c1], glm_dist_matrix, self.merge_sample_size, self._rng
            )
            s2 = self._fps_sample(
                members[c2], glm_dist_matrix, self.merge_sample_size, self._rng
            )
            usages_a = '\n'.join(f'A{k + 1}. {snip(i)}' for k, i in enumerate(s1))
            usages_b = '\n'.join(f'B{k + 1}. {snip(i)}' for k, i in enumerate(s2))
            prompt = self.MERGE_TEMPLATE.format(
                target=target, usages_a=usages_a, usages_b=usages_b
            )
            merge_samples.append((c1, c2, s1, s2))
            keyed.append((key_for('merge', s1 + s2), prompt))
        responses = self._complete(keyed)

        merges = 0
        for (c1, c2, s1, s2), resp in zip(merge_samples, responses):
            verdict = self._parse_merge(resp)
            if verdict is None:
                print(f'[SetQuery] {lemma}: C{c1}-C{c2} merge answer unparsable, skipped')
                continue
            raw = self.set_pos_score if verdict == 'same' else self.set_neg_score
            for a in s1:
                for b in s2:
                    add_edge(a, b, raw)
            if verdict == 'same':
                merges += 1
                bound = self._theta_merge(glm_sim_matrix, members[c1], members[c2])
                constraints.append(('lt', bound))
                print(
                    f'[SetQuery] {lemma}: C{c1}+C{c2} same sense → θ < {bound:.3f}'
                )

        # --- solve theta and final CC --------------------------------------
        theta_w, violated = self._solve_theta(constraints, theta0)
        print(
            f'[SetQuery] {lemma}: {len(purity_clusters)} purity + '
            f'{len(pair_cands)} merge queries; {impure} impure, {merges} same-sense; '
            f'{len(constraints)} constraints → θ_w={theta_w:.3f} '
            f'({violated} violated{"; conflict: not a scale error" if violated else ""})'
        )

        llm_neutral = self.cc_threshold / 10.0
        for (i, j), raw in edge_scores.items():
            sim = (raw / 10.0 - llm_neutral) + theta_w
            glm_sim_matrix[i, j] = sim
            glm_sim_matrix[j, i] = sim

        weight_matrix = glm_sim_matrix - theta_w
        graph = nx.from_numpy_array(weight_matrix)
        classes, _ = cluster_correlation_search(graph)
        labels = np.zeros(n, dtype=int)
        print('Distribution of classes:')
        for k, cluster in enumerate(classes):
            print(k, len(cluster))
            for idx in cluster:
                labels[idx] = k

        dist_matrix = 1.0 - glm_sim_matrix
        np.fill_diagonal(dist_matrix, 0.0)
        return labels, dist_matrix


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Model evaluation',
        description='Evaluate model on WiC - WSI - LSC')
    parser.add_argument('-o', '--output_file', type=str, default="sw-models-evaluation.tsv")
    parser.add_argument('-b', '--benchmark', type=str)
    parser.add_argument(
        "--adapter",
        choices=[
            "WSI",
            "WSD",
            "AUTO_JSD",
            "WIC_LLM",
            "CLUSTER_WIC_LLM",
            "SET_QUERY_WIC_LLM",
            "DEFINITION_HDBSCAN",
        ],
        default="WSI",
    )
    parser.add_argument("-vc", "--vectorizer_cfg", type=str)
    parser.add_argument("-cc", "--clusterer_cfg", type=str)
    parser.add_argument("--sense_inventory_cfg", type=str)
    parser.add_argument("--wsd_cfg", type=str)
    parser.add_argument("--wsd_distance_mode", choices=["hard", "soft"], default="hard")
    parser.add_argument("--auto_jsd_distance_power", type=float, default=3.0)
    parser.add_argument("--auto_jsd_distance_threshold", type=float, default=0.579)
    parser.add_argument("--auto_jsd_linkage", type=str, default="average")
    parser.add_argument("--auto_jsd_smoothing", type=float, default=0.0)
    parser.add_argument("--definition_min_token_length", type=int, default=1)
    parser.add_argument("--definition_hdbscan_min_cluster_size", type=int, default=2)
    parser.add_argument(
        "--definition_hdbscan_cluster_selection_method",
        type=str,
        default="leaf",
    )
    parser.add_argument("-m", "--metric", type=str, default='from_cfg')
    parser.add_argument("-by", "--best_by", type=str, default='silhouette')
    parser.add_argument(
        "--words",
        type=str,
        default=None,
        help=(
            "comma-separated target names (data/ dir names) to evaluate on a "
            "subset of the benchmark; output layer gets a _w<K> suffix"
        ),
    )
    parser.add_argument("--wsi_lsc", action='store_true')
    parser.add_argument("--comp_annot", action='store_true')
    parser.add_argument(
        "--wic_llm_cfg",
        type=str,
        help=(
            "Path to WiC-LLM adapter hydra config "
            "(for --adapter WIC_LLM or CLUSTER_WIC_LLM)"
        ),
    )
    parser.add_argument(
        "--wic_llm_set", action='append', default=None, metavar='KEY=VALUE',
        help=(
            "dotlist override merged into --wic_llm_cfg (repeatable), e.g. "
            "cc_threshold=7.5, cache_tag=shard1, threshold_search=null"
        ),
    )
    parser.add_argument(
        "--layer_suffix", type=str, default=None,
        help="extra suffix appended to the output layer name (shards, seeds)",
    )
    args = parser.parse_args()

    # parameters
    output_file = args.output_file
    benchmark = args.benchmark
    wsi_lsc = args.wsi_lsc

    # file header
    header = 'benchmark\tmodel\tlayer\ttask\tscore\trows'

    # file output
    lines = []

    if args.adapter == "WSI":
        if args.vectorizer_cfg is None or args.clusterer_cfg is None:
            raise ValueError("--vectorizer_cfg and --clusterer_cfg are required for --adapter WSI")
        adapter = SummerWSIAdapter(args.vectorizer_cfg, args.clusterer_cfg, args.metric, args.best_by, benchmark)
        model = Path(args.vectorizer_cfg).stem
        layer = args.metric.split('.')[-1] + '@' + Path(args.clusterer_cfg).stem
    elif args.adapter == "WSD":
        if args.sense_inventory_cfg is None or args.wsd_cfg is None:
            raise ValueError("--sense_inventory_cfg and --wsd_cfg are required for --adapter WSD")
        adapter = WSDAdapter(
            args.sense_inventory_cfg,
            args.wsd_cfg,
            benchmark,
            distance_mode=args.wsd_distance_mode,
        )
        model = Path(args.sense_inventory_cfg).stem
        layer = Path(args.wsd_cfg).stem
        if args.wsd_distance_mode != "hard":
            layer += f"_{args.wsd_distance_mode}"
    elif args.adapter == "DEFINITION_HDBSCAN":
        if args.sense_inventory_cfg is None:
            raise ValueError(
                "--sense_inventory_cfg is required for --adapter DEFINITION_HDBSCAN"
            )
        adapter = DefinitionHDBSCANAdapter(
            args.sense_inventory_cfg,
            benchmark,
            min_definition_token_length=args.definition_min_token_length,
            hdbscan_min_cluster_size=args.definition_hdbscan_min_cluster_size,
            hdbscan_cluster_selection_method=(
                args.definition_hdbscan_cluster_selection_method
            ),
        )
        model = Path(args.sense_inventory_cfg).stem
        layer = (
            "all-distilroberta-v1@hdbscan"
            f"_mcs{args.definition_hdbscan_min_cluster_size:g}"
            f"_{args.definition_hdbscan_cluster_selection_method}"
            f"_len{args.definition_min_token_length:g}"
        )
    elif args.adapter == "WIC_LLM":
        if args.wic_llm_cfg is None:
            raise ValueError("--wic_llm_cfg is required for --adapter WIC_LLM")
        wic_llm_cfg = omegaconf.OmegaConf.load(args.wic_llm_cfg)
        if args.wic_llm_set:
            wic_llm_cfg = omegaconf.OmegaConf.merge(
                wic_llm_cfg, omegaconf.OmegaConf.from_dotlist(args.wic_llm_set)
            )
            print(f'--wic_llm_set overrides: {args.wic_llm_set}')
        adapter = hydra.utils.instantiate(wic_llm_cfg, benchmark=benchmark)
        model = Path(args.wic_llm_cfg).stem
        layer = f"wic_llm_cc{adapter.cc_threshold:g}_cov{adapter.exploration_coverage:g}"
        if adapter.max_llm_calls_per_word:
            layer += f"_b{adapter.max_llm_calls_per_word:g}"
        if adapter.threshold_search:
            ts = adapter.threshold_search
            if ts.get('mode') == 'bayes':
                layer += (f"_tsbayes{ts.get('max_batches', 4)}"
                          f"x{ts.get('batch_size', 20)}")
            else:
                layer += f"_ts{ts.get('batches', 3)}x{ts.get('batch_size', 10)}"
            if ts.get('gate_min_diff'):
                layer += f"_g{ts['gate_min_diff']:g}"
        if adapter.within_cluster_probe:
            wcp = adapter.within_cluster_probe
            layer += (f"_wcp{wcp.get('frac', 0.5):g}"
                      f"m{wcp.get('min_size', 15):g}"
                      f"s{wcp.get('sample_size', 12):g}")
            if wcp.get('gate_margin') is not None:
                layer += f"gm{wcp['gate_margin']:g}"
        if adapter.edge_votes:
            ev = adapter.edge_votes
            layer += (f"_rv{100 * ev.get('reserve_frac', 0.33):g}"
                      f"b{ev.get('uncertain_band', 1.5):g}")
        if not adapter.phase_b:
            layer += "_thetaonly"
        if not adapter.inject_search_answers:
            layer += "_noinj"
        if adapter.pair_policy == 'random':
            layer += "_rand"
        if adapter.cc_seed:
            layer += f"_s{adapter.cc_seed}"
    elif args.adapter == "CLUSTER_WIC_LLM":
        if args.wic_llm_cfg is None:
            raise ValueError(
                "--wic_llm_cfg is required for --adapter CLUSTER_WIC_LLM"
            )
        wic_llm_cfg = omegaconf.OmegaConf.load(args.wic_llm_cfg)
        adapter = hydra.utils.instantiate(wic_llm_cfg, benchmark=benchmark)
        model = Path(args.wic_llm_cfg).stem
        layer = (
            f"cluster_wic_merge_t{adapter.llm_threshold:g}"
            f"_top{adapter.candidate_cluster_limit:g}"
        )
    elif args.adapter == "SET_QUERY_WIC_LLM":
        if args.wic_llm_cfg is None:
            raise ValueError(
                "--wic_llm_cfg is required for --adapter SET_QUERY_WIC_LLM"
            )
        wic_llm_cfg = omegaconf.OmegaConf.load(args.wic_llm_cfg)
        adapter = hydra.utils.instantiate(wic_llm_cfg, benchmark=benchmark)
        model = Path(args.wic_llm_cfg).stem
        layer = (
            f"set_query_pur{adapter.max_purity_queries:g}x{adapter.purity_sample_size:g}"
            f"_mrg{adapter.max_merge_queries:g}x{adapter.merge_sample_size:g}"
        )
    else:
        if args.vectorizer_cfg is None:
            raise ValueError("--vectorizer_cfg is required for --adapter AUTO_JSD")
        adapter = AutoSenseJSDAdapter(
            args.vectorizer_cfg,
            args.metric,
            benchmark,
            distance_power=args.auto_jsd_distance_power,
            distance_threshold=args.auto_jsd_distance_threshold,
            linkage=args.auto_jsd_linkage,
            smoothing=args.auto_jsd_smoothing,
        )
        model = f"{Path(args.vectorizer_cfg).stem}_auto_sense_jsd"
        metric_name = args.metric.split(".")[-1]
        layer = (
            f"{metric_name}@agglo_{args.auto_jsd_linkage}"
            f"_p{args.auto_jsd_distance_power:g}"
            f"_t{args.auto_jsd_distance_threshold:g}"
        )

    Path(f'probs/{benchmark}/{not args.comp_annot}/{model}').mkdir(exist_ok=True, parents=True)
    Path(f'classes/{benchmark}/{not args.comp_annot}/{model}').mkdir(exist_ok=True, parents=True)

    gold_wic_dfs, gold_wsi_dfs, gold_lsc_df, gold_lsc_df_compare = read_data(benchmark)
    if args.words:
        words = {w.strip() for w in args.words.split(',') if w.strip()}
        # mirror read_data's iteration order to filter by position
        targets_all = sorted(os.listdir(f'{benchmark}/data/'))
        keep = [i for i, t in enumerate(targets_all) if t in words]
        missing = words - {targets_all[i] for i in keep}
        if missing:
            raise ValueError(f'--words not found in {benchmark}: {sorted(missing)}')
        gold_wic_dfs = [gold_wic_dfs[i] for i in keep]
        gold_wsi_dfs = [gold_wsi_dfs[i] for i in keep]
        kept_targets = {targets_all[i] for i in keep}
        gold_lsc_df = gold_lsc_df[gold_lsc_df['lemma'].isin(kept_targets)].sort_values('lemma')
        gold_lsc_df_compare = load_gold_lsc_compare(pd.concat(gold_wic_dfs))
        layer += f'_w{len(keep)}'
        print(f'--words: evaluating {len(keep)} targets: {sorted(kept_targets)}')
    if args.layer_suffix:
        layer += f'_{args.layer_suffix}'
    dfs = []
    dfs_full = []
    wsi_preds = []
    for gold_wic_df, gold_wsi_df in tqdm(zip(gold_wic_dfs, gold_wsi_dfs), total=len(gold_wic_dfs)):
        clusters, dists = adapter.clusterize(gold_wsi_df)
        df_wic_temp = []
        for i,(_, row1) in enumerate(gold_wsi_df.iterrows()):
            for j,(_, row2) in enumerate(gold_wsi_df.iterrows()):
                df_wic_temp.append({
                    'identifier1': row1['identifier'],
                    'identifier2': row2['identifier'],
                    'judgment': 1 - dists[i][j]
                })
        df_wic_temp = pd.DataFrame(df_wic_temp)
        dfs_full.append(df_wic_temp.copy())
        df_wic_temp = df_wic_temp.merge(gold_wic_df[['identifier1', 'identifier2', 'grouping1', 'grouping2']], on=['identifier1', 'identifier2'])
        dfs.append(df_wic_temp)
        wsi_preds.append(clusters)

    Path(f'distances/{benchmark}/{not args.comp_annot}/{model}').mkdir(exist_ok=True, parents=True)
    with open(f'distances/{benchmark}/{not args.comp_annot}/{model}/{layer}.dill', mode='+wb') as f:
        dill.dump(dfs_full, f)

    wic_spearman = WiC(dfs, gold_wic_dfs)
    print(wic_spearman)
    record = "\t".join([str(i) for i in [benchmark, model, layer, 'wic', wic_spearman[0].round(3), pd.concat(dfs).shape[0]]]) + '\n'
    lines.append(record)
    print(record)


    wic_ap = WiC_AP(dfs, gold_wic_dfs)
    for k, v in wic_ap.items():
        record = "\t".join([str(i) for i in [benchmark, model, layer, k, v.round(3), pd.concat(dfs).shape[0]]]) + '\n'
        lines.append(record)
        print(record)

    wic_ap2 = WiC_AP([t for t in dfs], gold_wic_dfs, count_annotators=True)
    for k, v in wic_ap2.items():
        record = "\t".join([str(i) for i in [benchmark, model, layer, k, v.round(3), pd.concat(dfs).shape[0]]]) + '\n'
        lines.append(record)
        print(record)

    if wsi_lsc:
        if not args.comp_annot:
            clusters_metrics, clusters_labels, clusters_dists = WSI(wsi_preds, gold_wsi_dfs, gold_wic_dfs, filter_fix=True)
        else:
            from model_evaluation import WSI
            clusters_metrics, clusters_labels, clusters_dists = WSI(dfs, gold_wsi_dfs, gold_wic_dfs, filter_fix=True)


        with open(f'probs/{benchmark}/{not args.comp_annot}/{model}/{layer}.dill', mode='+wb') as f:
            dill.dump(clusters_dists, f)

        with open(f'classes/{benchmark}/{not args.comp_annot}/{model}/{layer}.dill', mode='+wb') as f:
            dill.dump(clusters_labels, f)


        for metric in clusters_metrics:
            record = "\t".join([str(i) for i in [benchmark, model, layer, f'wsi-{metric}', clusters_metrics[metric].round(3), pd.concat(dfs).shape[0]]]) + '\n'
            lines.append(record)
            print(record)

        paper_lsc_pred = {}
        for name, gold_lsc in zip(['gc', 'cmp'], [gold_lsc_df, gold_lsc_df_compare]):
            lsc_pred_apd = apd(dfs if args.comp_annot else dfs_full)
            lsc_spearman = LSC_spearman(lsc_pred_apd, gold_lsc)
            record = "\t".join([str(i) for i in [benchmark, model, layer, f'lsc_{name}_apd', lsc_spearman[0].round(3), pd.concat(dfs).shape[0]]]) + '\n'
            lines.append(record)
            print(record)

            lsc_jsd = jsd(clusters_dists)
            lsc_spearman = LSC_spearman(lsc_jsd, gold_lsc)
            record = "\t".join([str(i) for i in [benchmark, model, layer, f'lsc_{name}_jsd', lsc_spearman[0].round(3), pd.concat(dfs).shape[0]]]) + '\n'
            lines.append(record)
            print(record)

            if hasattr(adapter, "change_scores"):
                for score_name, task_name in [
                    ("apd", "paper_apd"),
                    ("apdp", "apdp"),
                ]:
                    lsc_pred_paper = adapter.change_scores(score_name, gold_lsc)
                    if name == "gc":
                        paper_lsc_pred[score_name] = lsc_pred_paper
                    lsc_spearman = LSC_spearman(lsc_pred_paper, gold_lsc)
                    record = "\t".join(
                        [
                            str(i)
                            for i in [
                                benchmark,
                                model,
                                layer,
                                f"lsc_{name}_{task_name}",
                                lsc_spearman[0].round(3),
                                pd.concat(dfs).shape[0],
                            ]
                        ]
                    ) + "\n"
                    lines.append(record)
                    print(record)
        Path(f'change_pred/{benchmark}/apd/{model}').mkdir(exist_ok=True, parents=True)
        Path(f'change_pred/{benchmark}/jsd/{model}').mkdir(exist_ok=True, parents=True)
        with open(f'change_pred/{benchmark}/apd/{model}/{layer}.dill', mode='+wb') as f:
            dill.dump(lsc_pred_apd, f)
        with open(f'change_pred/{benchmark}/jsd/{model}/{layer}.dill', mode='+wb') as f:
            dill.dump(lsc_jsd, f)
        for score_name, values in paper_lsc_pred.items():
            score_dir = "paper_apd" if score_name == "apd" else score_name
            Path(f'change_pred/{benchmark}/{score_dir}/{model}').mkdir(
                exist_ok=True,
                parents=True,
            )
            with open(
                f'change_pred/{benchmark}/{score_dir}/{model}/{layer}.dill',
                mode='+wb',
            ) as f:
                dill.dump(values, f)

    else:
        if model == 'npairs':
            y = []
            for df in gold_wic_dfs:
                y.append(df.shape[0])
            gold = gold_lsc_df.change_graded.values
            lsc_spearman = spearmanr(y, gold)
        else:
            lsc_spearman = LSC_APD(dfs, gold_lsc_df)
        record = "\t".join([str(i) for i in [benchmark, model, layer, 'lsc', lsc_spearman[0].round(3), pd.concat(dfs).shape[0]]]) + '\n'
        lines.append(record)
        print(record)

    if not Path(output_file).is_file():
        lines = [header+ '\n'] + lines

    with open(output_file, mode='a', encoding='utf-8') as f:
        f.writelines(lines)
