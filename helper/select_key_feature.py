from collections.abc import Iterable
from typing_extensions import Self
import numpy as np
from sklearn.feature_selection import SelectFromModel, RFECV
from sklearn.linear_model import LinearRegression
import pandas as pd
from time import perf_counter
from abc import ABC, abstractmethod
import importlib  # MINE does not support newer Python/numpy versions, which is why minepy is not imported here but dynamically instead.


class MINESelector(ABC):
    """
    Base class for MINE-based feature selectors
    """

    def __init__(self):
        self.support = None

    @abstractmethod
    def fit(
        self, X: pd.DataFrame, y: pd.Series, ignore_vector_features: bool
    ) -> object:
        """
        Fits the feature selector to the data.

        :param X: Feature matrix
        :param y: Labels
        :param ignore_vector_features: Whether to ignore vector features
        :return: Fitted feature selector object
        :rtype: object
        """
        pass

    def get_support(self) -> list[str]:
        """
        Returns the selected features.

        :return: List of selected feature names
        :rtype: list[str]
        """
        return self.support

    def _get_mine(self) -> object:
        """
        Dynamically imports and returns the MINE class from minepy (as minepy is not compatible with newer Python/numpy versions)

        :return: MINE class
        :rtype: object
        """
        try:
            return importlib.import_module("minepy").MINE
        except ImportError as e:
            raise ImportError(
                f"This class {self.__class__.__name__} requires the 'minepy' package!"
            ) from e

    def get_scores(
        self, X: pd.DataFrame, y: pd.Series, ignore_vector_features: bool
    ) -> dict[str, float]:
        """
        Computes the MIC scores for each feature in X with respect to y.

        :param X: Feature matrix
        :param y: Labels
        :param ignore_vector_features: Whether to ignore vector features
        :return: Dictionary of feature names and their MIC scores
        :rtype: dict[str, float]
        """
        m = self._get_mine()()
        scores = {}
        for col in X.columns:
            if ignore_vector_features and (
                "node_executors" in col
                or "node_executors_ratio" in col
                or "node_edges_ratio" in col
            ):
                continue

            m.compute_score(X[col], y)
            scores[col] = m.mic()
        return scores


class MIFSSelector(MINESelector):
    def fit(self, X: pd.DataFrame, y: pd.Series, ignore_vector_features: bool) -> Self:
        """
        Fits the MIFS feature selector to the data.

        :param X: Feature matrix
        :param y: Labels
        :param ignore_vector_features: Whether to ignore vector features
        :return: Fitted MIFSSelector object
        :rtype: MIFSSelector
        """
        scores = self.get_scores(X, y, ignore_vector_features)
        scores_mean = sum(scores.values()) / len(scores)
        self.support = [col for col, score in scores.items() if (score > scores_mean)]
        return self


class MIVIFSelector(MINESelector):
    def fit(self, X: pd.DataFrame, y: pd.Series, ignore_vector_features: bool) -> Self:
        """
        Fits the MI-VIF feature selector to the data.

        :param X: Feature matrix
        :param y: Labels
        :param ignore_vector_features: Whether to ignore vector features
        :return: Fitted MIVIFSelector object
        :rtype: MIVIFSelector
        """
        selected_features = []

        for feature, _ in sorted(
            self.get_scores(X, y, ignore_vector_features).items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            new_features = selected_features + [feature]

            if len(new_features) == 1:
                selected_features.append(feature)
                continue

            X_selected = X[new_features]
            vif_values = []
            for i in range(X_selected.shape[1]):
                X_other = X_selected.drop(columns=[X_selected.columns[i]])
                if X_other.shape[1] == 0:
                    raise RuntimeError("No other features to calculate VIF.")

                model = LinearRegression().fit(X_other, X_selected.iloc[:, i])
                r_squared = model.score(X_other, X_selected.iloc[:, i])
                vif = 1 / (1 - r_squared) if r_squared < 1 else float("inf")
                vif_values.append(vif)
            if not any(vif > 10 for vif in vif_values):
                selected_features.append(feature)

        self.support = selected_features
        return self


class NoSelector:
    """
    No feature selection is done (i.e., keep all features.)
    """

    def __init__(self):
        self.support = None

    def fit(self, X: pd.DataFrame, _: pd.Series, ignore_vector_features: bool) -> Self:
        """
        Saves features used to self.support

        :param X: Feature matrix
        :param _: Labels (unused)
        :param ignore_vector_features: Whether to ignore vector features
        :return: Fitted NoSelector object
        :rtype: NoSelector
        """
        self.support = [
            col
            for col in X.columns
            if not (
                ignore_vector_features
                and (
                    "node_executors" in col
                    or "node_executors_ratio" in col
                    or "node_edges_ratio" in col
                )
            )
        ]
        return self

    def get_support(self) -> list[str]:
        """
        Returns the selected features.

        :return: List of selected feature names
        :rtype: list[str]
        """
        return self.support


class SelectKeyFeature:
    MODEL_FEATURES = {
        "ernest": [
            "size_per_executor",
            "log_executors",
            "executors",
        ],
        "silhouette": [
            "size_per_executor",
            "sqrt_size_per_executor",
            "executors",
            "log_executors",
            "executors_squared",
        ],
    }

    def __init__(
        self,
        training_data: pd.DataFrame,
        feature_type: str,
        feature_selector_class_str: str | None = None,
        ignore_vector_features: bool | None = None,
        features_to_prune: Iterable[str] = (),
    ):
        self.training_data = training_data
        self.max_nodes = max(training_data["configuration_arr"].apply(len))
        self.feature_type = feature_type
        self.select_model = None
        self.features_to_prune = set(features_to_prune)

        if ignore_vector_features is None:
            raise ValueError("ignore_vector_features must be specified!")
        start_time = perf_counter()
        self.select_model = self._init_model(
            feature_selector_class_str, ignore_vector_features
        )
        self.init_time = (
            perf_counter() - start_time
            if feature_selector_class_str is not None
            else 0.0
        )
        self.missing_columns = None

    def to_baseline_features(
        self, points: pd.DataFrame, executor_type: str
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Converts the points to baseline features for CPU or GPU.

        :param points: DataFrame containing the points
        :param executor_type: Type of executor ('cpu' or 'gpu')
        :return: Tuple of features DataFrame and labels Series
        :rtype: tuple[pd.DataFrame, pd.Series]
        """
        if executor_type not in {"cpu", "gpu"}:
            raise ValueError(f"Unknown executor type: {executor_type}")
        unit = "machines" if executor_type == "cpu" else "n_gpus"

        invalid = (points["avg_n_cores"] <= 0) | (points[unit] <= 0)
        if invalid.any():
            raise ValueError(f"avg_n_cores and {unit} must be > 0.")

        features = points.assign(
            size_per_executor=lambda df: df["input_fraction_round"] / df[unit],
            sqrt_size_per_executor=lambda df: np.sqrt(df["input_fraction_round"])
            / df[unit],
            executors=lambda df: df[unit],
            log_executors=lambda df: np.log(df[unit]),
            executors_squared=lambda df: df[unit] ** 2,
        )

        return (
            features[self.MODEL_FEATURES[f"{self.feature_type.split('-')[0]}"]],
            features["benchmark_time"],
        )

    def _to_gca_features(self, points: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """
        Converts the points to GCA features.

        :param points: DataFrame containing the points
        :return: Tuple of features DataFrame and labels Series
        :rtype: tuple[pd.DataFrame, pd.Series]
        """
        features = {}
        total_executors = points["n_gpus"].to_numpy(dtype=float)
        sizes = points["size"].to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            # Scalar features
            def add_scalar_feature(name, data):
                if name in self.features_to_prune:
                    return
                features[name] = data

            add_scalar_feature(
                "size_per_executor",
                np.where(total_executors > 0, sizes / total_executors, 0.0),
            )
            add_scalar_feature("size", sizes)
            add_scalar_feature(
                "log_executors",
                np.where(total_executors > 0, np.log(total_executors), 0.0),
            )

            unpadded_node_executors = points["configuration_arr"].apply(
                lambda config: np.asarray(config, dtype=float)
            )

            node_executors = np.stack(
                [
                    np.pad(
                        n_executors[: self.max_nodes],
                        (0, max(0, self.max_nodes - len(n_executors))),
                        constant_values=0.0,
                    )
                    for n_executors in unpadded_node_executors.values
                ]
            )

            if not np.all(np.isclose(node_executors.sum(axis=1), total_executors)):
                raise ValueError("Sums do not match for one of the rows!")

            all_edges = total_executors * (total_executors - 1) / 2.0
            node_edges = node_executors * (node_executors - 1) / 2.0

            add_scalar_feature(
                "outer_edges_ratio",
                np.where(
                    all_edges > 0, (all_edges - node_edges.sum(axis=1)) / all_edges, 0.0
                ),
            )

            add_scalar_feature(
                "sqrt_size_per_executor",
                np.where(total_executors > 0, np.sqrt(sizes) / total_executors, 0.0),
            )

            add_scalar_feature(
                "scale_squared_per_executor",
                np.where(total_executors > 0, (sizes**2) / total_executors, 0.0),
            )

            # Vector features
            def add_vector_feature(name, data):
                if name in self.features_to_prune:
                    return

                for i in range(self.max_nodes):
                    node_feature_name = f"{name}_{i}"
                    if node_feature_name in self.features_to_prune:
                        continue
                    features[node_feature_name] = data[:, i]

            add_vector_feature(
                "node_edges_ratio",
                np.where(all_edges[:, None] > 0, node_edges / all_edges[:, None], 0.0),
            )
            add_vector_feature("node_executors", node_executors)

        return pd.DataFrame(features, index=points.index), points["benchmark_time"]

    def _to_features(self, points: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """
        Converts the points to features based on feature_type.

        :param points: DataFrame containing the points
        :return: Tuple of features DataFrame and labels Series
        :rtype: tuple[pd.DataFrame, pd.Series]
        """

        match self.feature_type:
            case str() as ft if "cpu" in ft:
                return self.to_baseline_features(points, "cpu")
            case str() as ft if "gpu" in ft:
                return self.to_baseline_features(points, "gpu")
            case "gca":
                return self._to_gca_features(points)
            case _:
                raise ValueError(f"Unknown feature type: {self.feature_type}")

    def _select_features(self, points: pd.DataFrame) -> pd.DataFrame:
        """Select features from points based on select_key_features_only.

        :param points: DataFrame containing the points
        :return: DataFrame with selected features
        :rtype: pd.DataFrame
        """
        if self.select_model is None:
            raise RuntimeError("Feature selector model is not initialized.")
        X, y = self._to_features(points)
        kept = X.loc[:, self.select_model.get_support()]
        pruned_columns = set(X.columns) - set(kept.columns)

        self.missing_columns = list(
            pruned_columns
            if self.missing_columns is None
            else set(self.missing_columns) & pruned_columns
        )

        if kept.shape[1] == 0:
            raise RuntimeError(
                "Feature selector removed everything; lower the threshold."
            )

        selected_df = pd.DataFrame(
            kept.to_numpy(),
            index=points.index,
            columns=kept.columns,
        )

        return selected_df.assign(benchmark_time=y, bias=1.0)[
            ["benchmark_time", *selected_df.columns]
        ]

    def _init_model(
        self, feature_selector_class_str: str, ignore_vector_features: bool
    ) -> object:
        """
        Build a SelectFromModel features selector (LinearRegression)

        :param feature_selector_class_str: Feature selector class as string
        :param ignore_vector_features: Whether to ignore vector features
        :return: Fitted feature selector object
        :rtype: object
        """
        X, y = self._to_features(self.training_data)
        if hasattr(X, "columns"):
            X = X.copy()
            X.columns = X.columns.map(str)

        match feature_selector_class_str:
            case "SelectFromModel":
                return SelectFromModel(
                    LinearRegression().fit(X, y), threshold="0.1*mean", prefit=True
                )
            case "RFECV":
                return RFECV(LinearRegression(), step=1, cv=5, n_jobs=8).fit(X, y)
            case "MIFS":
                return MIFSSelector().fit(X, y, ignore_vector_features)
            case "MI-VIF":
                return MIVIFSelector().fit(X, y, ignore_vector_features)
            case None:
                return NoSelector().fit(X, y, ignore_vector_features)
            case _:
                raise ValueError(
                    f"Unknown feature selector class: {feature_selector_class_str}"
                )
