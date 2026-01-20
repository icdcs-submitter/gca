from helper.configuration_selector import ConfigurationSelector
from helper.design_of_experiment import DesignOfExperiment
from helper.select_key_feature import SelectKeyFeature
from helper.results import Result, Results
from IPython.display import Markdown
from time import perf_counter
from IPython.display import display, Markdown
import pandas as pd
import numpy as np
import copy

UVM_FUNCTIONS = {
    "linear_regression": lambda workload_df: workload_df.loc[
        workload_df.groupby(["configuration_arr", "size_gib"])[
            "benchmark_time"
        ].idxmin()
    ].reset_index(drop=True),
    "random_forest_regressor": lambda workload_df: workload_df,
    "logistic_regression": lambda workload_df: workload_df,
    "random_forest_classifier": lambda workload_df: workload_df,
    "kmeans": lambda workload_df: workload_df[
        ~((workload_df["n_gpus"] == 6) & (workload_df["size_gib"] > 75))
    ],
}


def get_uvm_lt(df: pd.DataFrame, workload: str) -> pd.DataFrame:
    """
    Filters the dataframe to get non-UVM enabled data points for the given workload

    :param df: Dataframe containing the data points
    :param workload: Workload to filter for
    :return: Filtered dataframe
    :rtype: pd.DataFrame
    """
    new_df = df.loc[
        (df["uvm_enabled"] == False) & ~((df["n_gpus"] == 3) & (df["size_gib"] > 45))
    ]

    if new_df.empty:
        raise ValueError(
            f"No non-UVM enabled data points available in the dataframe at all..."
        )

    workload_df = new_df[new_df["workload"] == workload]

    if workload_df.empty:
        raise ValueError(
            f"No non-UVM enabled data points available for workload: {workload}"
        )

    uvm_workload_df = UVM_FUNCTIONS[workload](workload_df)

    if uvm_workload_df.empty:
        raise ValueError(
            f"No data points available after UVM filtering for workload: {workload}"
        )

    return uvm_workload_df


class DoERunner:
    """
    Runs the design of experiments and model training/testing
    """

    def __init__(
        self, all_df: pd.DataFrame, all_dfs_test: dict, doe_getter: DesignOfExperiment
    ):
        self.all_df = all_df
        self.all_dfs_test = all_dfs_test
        self.doe_getter = doe_getter
        self.times = {}

    def get_homogeneous_n_cores(self) -> np.ndarray:
        """
        Returns the unique number of cores for homogeneous configurations

        :return: Unique number of cores
        :rtype: np.ndarray
        """
        return self.all_df[self.all_df["is_homogeneous"] == True][
            "avg_n_cores"
        ].unique()

    def select_ernest_experiments(
        self, experiments: pd.DataFrame, workload: str, n_experiments: int
    ) -> pd.DataFrame:
        """
        Selects the experiments for Ernest's DOE design

        :param experiments: Dataframe containing the selected configurations and their weights
        :param workload: Workload to select experiments for
        :param n_experiments: Number of experiments to select per core count
        :return: Dataframe containing the selected experiments
        :rtype: pd.DataFrame
        """
        self.all_df = self.all_df.sort_values(by="avg_n_cores")
        train_dfs = []

        for n_cores in self.get_homogeneous_n_cores():
            df_n_cores = self.all_df[
                (self.all_df["is_homogeneous"] == True)
                & (self.all_df["avg_n_cores"] == n_cores)
                & (self.all_df["experiment_type"] == "train")
                & (self.all_df["workload"] == workload)
            ]

            experiments = experiments.sort_values(by="weight", ascending=False)

            display(experiments.columns)

            chosen_df = experiments.merge(
                df_n_cores, on=["input_fraction_round", "machines"], how="inner"
            ).sort_values(by="weight", ascending=False)

            chosen_df = chosen_df.loc[
                chosen_df.groupby(["input_fraction_round", "machines"])[
                    "benchmark_time"
                ].idxmin()
            ].reset_index(drop=True)

            train_dfs.append(chosen_df.head(n_experiments))

        return pd.concat(train_dfs, ignore_index=True)

    def select_unified_experiments(
        self, experiments: pd.DataFrame, workload: str, n_experiments: int
    ) -> pd.DataFrame:
        """
        Selects the experiments for the unified DOE design

        :param experiments: Dataframe containing the selected configurations and their weights
        :param workload: Workload to select experiments for
        :param n_experiments: Number of experiments to select
        :return: Dataframe containing the selected experiments
        :rtype: pd.DataFrame
        """
        self.all_df = self.all_df.sort_values(by="avg_n_cores")

        workload_df = self.all_df[
            (self.all_df["experiment_type"] == "train")
            & (self.all_df["workload"] == workload)
        ]

        experiments = experiments.sort_values(by="weight", ascending=False)
        experiments["n_gpus"] = experiments["machines"]

        display(experiments.columns)

        chosen_df = experiments.merge(
            workload_df, on=["input_fraction_round", "n_gpus"], how="inner"
        ).sort_values(by="weight", ascending=False)

        return (
            chosen_df.loc[
                chosen_df.groupby(["input_fraction_round", "configuration_arr"])[
                    "benchmark_time"
                ].idxmin()
            ]
            .reset_index(drop=True)
            .head(n_experiments)
        )

    def select_silhouette_experiments(
        self, experiments: pd.DataFrame, workload: str, n_experiments: int
    ) -> pd.DataFrame:
        """
        Selects the experiments for Silhouette's DOE design

        :param experiments: Dataframe containing the selected configurations and their weights
        :param workload: Workload to select experiments for
        :param n_experiments: Number of experiments to select per core count
        :return: Dataframe containing the selected experiments
        :rtype: pd.DataFrame
        """
        self.all_df = self.all_df.sort_values(by="avg_n_cores")
        train_dfs = []
        all_n_cores = self.get_homogeneous_n_cores()
        base_n_cores = min(all_n_cores)

        for n_cores in self.get_homogeneous_n_cores():
            df_n_cores = self.all_df[
                (self.all_df["is_homogeneous"] == True)
                & (self.all_df["avg_n_cores"] == n_cores)
                & (self.all_df["experiment_type"] == "train")
                & (self.all_df["workload"] == workload)
            ]

            experiments = experiments.sort_values(by="weight", ascending=False)

            chosen_df = experiments.merge(
                df_n_cores, on=["input_fraction_round", "machines"], how="inner"
            ).sort_values(by="weight", ascending=False)

            chosen_df = chosen_df.loc[
                chosen_df.groupby(["input_fraction_round", "machines"])[
                    "benchmark_time"
                ].idxmin()
            ].reset_index(drop=True)

            train_dfs.append(
                chosen_df.head(n_experiments if n_cores == base_n_cores else 3)
            )

        return pd.concat(train_dfs, ignore_index=True)

    def select_gca_experiments(
        self, experiments: pd.DataFrame, workload: str, n_experiments: int
    ) -> pd.DataFrame:
        """
        Selects the experiments for GCA's DOE design

        :param experiments: Dataframe containing the selected configurations and their weights
        :param workload: Workload to select experiments for
        :param n_experiments: Number of experiments to select
        :return: Dataframe containing the selected experiments
        :rtype: pd.DataFrame
        """
        workload_df = get_uvm_lt(
            self.all_df[
                (self.all_df["experiment_type"] == "train")
                & (self.all_df["workload"] == workload)
            ],
            workload,
        )

        chosen_df = workload_df.merge(
            experiments, on=["configuration_arr", "input_fraction_round"], how="inner"
        )

        chosen_df = chosen_df.loc[
            chosen_df.groupby(["input_fraction_round", "configuration_arr"])[
                "benchmark_time"
            ].idxmin()
        ].reset_index(drop=True)

        return chosen_df.sort_values(by="weight", ascending=False).head(n_experiments)

    def select_experiments(
        self,
        experiments: pd.DataFrame,
        doe_type: str,
        workload: str,
        n_experiments: int,
    ) -> pd.DataFrame:
        """
        Selects the experiments based on the DOE type

        :param experiments: Dataframe containing the selected configurations and their weights
        :param doe_type: DOE type to select experiments for
        :param workload: Workload to select experiments for
        :param n_experiments: Number of experiments to select
        :return: Dataframe containing the selected experiments
        :rtype: pd.DataFrame
        """
        match doe_type:
            case "ernest":
                return self.select_ernest_experiments(
                    experiments, workload, n_experiments
                )
            case "unified":
                return self.select_unified_experiments(
                    experiments, workload, n_experiments
                )
            case "silhouette":
                return self.select_silhouette_experiments(
                    experiments, workload, n_experiments
                )
            case "gca":
                return self.select_gca_experiments(experiments, workload, n_experiments)
            case _:
                raise ValueError(f"Unknown doe type: {doe_type}")

    def get_test_dfs(self, workload: str) -> dict:
        """
        Returns the test dataframes for the given workload

        :param workload: Workload to get test dataframes for
        :return: Dictionary containing the test dataframes
        """
        dfs = {
            "homogeneous": get_uvm_lt(
                self.all_dfs_test["homogeneous"][workload], workload
            ),
            "heterogeneous": get_uvm_lt(
                self.all_dfs_test["heterogeneous"][workload], workload
            ),
        }
        dfs = {
            k: v.loc[(v["experiment_type"] == "test") & (v["workload"] == workload)]
            for k, v in dfs.items()
        }

        return dfs

    def train(
        self, selected_points: pd.DataFrame, model_class: type, positive: bool
    ) -> ConfigurationSelector:
        """
        Trains the model using the selected points

        :param selected_points: Dataframe containing the selected configurations and their benchmark times
        :param model_class: Model class to use for training
        :param positive: Whether to use positive weights
        :return: Trained configuration selector
        """
        selector = ConfigurationSelector(model_class=model_class, positive=positive)
        selector.fit(selected_points)
        x, y = selector._get_features(selected_points)
        return selector

    def test(
        self,
        feature_selector: SelectKeyFeature,
        selector: ConfigurationSelector,
        test_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Tests the model using the test dataframe

        :param feature_selector: Feature selector used for selecting features
        :param selector: Trained configuration selector
        :param test_df: Dataframe containing the test configurations and their benchmark times
        :return: Dataframe containing the test results with predictions and errors
        """
        if test_df is None or test_df.empty:
            raise ValueError("Test dataframe is empty or None.")

        test_points = feature_selector._select_features(test_df)

        if test_points.empty:
            raise ValueError("No test points after feature selection.")

        test_df["predicted_y"] = pd.Series(
            selector.predict(test_points), index=test_points.index
        )

        test_df["error"] = (
            abs(
                (test_df["benchmark_time"] - test_df["predicted_y"])
                / test_df["benchmark_time"]
            )
            * 100.0
        )

        test_df["size_gib"] = test_df["size"] / (1024**3)
        display(test_df.columns)

        if "size_per_gpu" in test_df:
            test_df["reconstructed_n_gpus"] = test_df["size"] / test_df["size_per_gpu"]

        return test_df

    def run_case(
        self,
        train_df: pd.DataFrame,
        test_dfs: dict[str, pd.DataFrame],
        model_class: type,
        positive: bool,
        feature_type: str,
        feature_selector_class_str: str,
        features_to_prune: list[str],
        remove_vector_features: bool,
        workload: str,
        n_cores: int,
    ) -> Result:
        """
        Runs a single case of training and testing

        :param train_df: Dataframe containing the training configurations and their benchmark times
        :param test_dfs: Dictionary containing the test dataframes
        :param model_class: Model class to use for training
        :param positive: Whether to use positive weights
        :param feature_type: Type of features to use
        :param feature_selector_class_str: Feature selector class to use
        :param features_to_prune: List of features to prune
        :param remove_vector_features: Whether to remove vector features
        :param workload: Workload name
        :param n_cores: Number of cores used
        :return: Result object containing the test results and metadata

        """
        times = {}
        feature_selector = SelectKeyFeature(
            train_df,
            feature_type=feature_type,
            feature_selector_class_str=feature_selector_class_str,
            ignore_vector_features=remove_vector_features,
            features_to_prune=features_to_prune,
        )
        times["feature_selector_training_time"] = feature_selector.init_time

        feature_engineered_train_df = feature_selector._select_features(
            feature_selector.training_data
        )

        feature_names = [
            feature_name
            for feature_name in feature_engineered_train_df.columns
            if feature_name != "benchmark_time"
        ]

        train_start_time = perf_counter()
        selector = self.train(
            feature_engineered_train_df, model_class=model_class, positive=positive
        )
        times["training"] = perf_counter() - train_start_time

        homogeneous_start_time = perf_counter()
        homogeneous_results = self.test(
            feature_selector,
            selector,
            test_dfs["homogeneous"],
        )
        times["homogeneous_testing"] = perf_counter() - homogeneous_start_time

        if "heterogeneous" in test_dfs and not test_dfs["heterogeneous"].empty:
            heterogeneous_start_time = perf_counter()
            heterogeneous_results = self.test(
                feature_selector,
                selector,
                test_dfs["heterogeneous"],
            )
            times["heterogeneous_testing"] = perf_counter() - heterogeneous_start_time
        else:
            heterogeneous_results = None
            times["heterogeneous_testing"] = None

        return Result(
            test_df={
                "homogeneous": homogeneous_results,
                "heterogeneous": heterogeneous_results,
            },  # test df
            features=feature_names,  # features
            missing_columns=feature_selector.missing_columns,  # missing columns
            n_training_points=len(feature_engineered_train_df),  # n_training_points
            training_time=feature_engineered_train_df[
                "benchmark_time"
            ].sum(),  # training_time
            times=times,  # times
            feature_selector=feature_selector,  # feature_selector
            model=selector,  # model
            workload=workload,
            n_cores=n_cores,
        )

    def get_γ(self, base_df: pd.DataFrame, target_df: pd.DataFrame) -> float:
        """
        Returns the average γ between the base and target dataframes

        :param base_df: Dataframe containing the base configurations and their benchmark times
        :param target_df: Dataframe containing the target configurations and their benchmark times
        :return: Average γ
        :rtype: float
        """
        merged_df = base_df.merge(
            target_df,
            on=["input_fraction_round", "machines"],
            suffixes=("_base", "_target"),
        )
        if merged_df.empty:
            raise ValueError(
                "No matching rows found between base and target dataframes."
            )
        return (
            merged_df["benchmark_time_target"] / merged_df["benchmark_time_base"]
        ).mean()

    def perform_feature(self, feature_name, old_weight, γ_avg) -> float:
        """
        Transforms the old feature weight based on the average γ with the function specified with the feature name

        :param feature_name: Name of the feature
        :param old_weight: Old feature weight
        :param γ_avg: Average γ
        :return: Transformed feature weight

        """
        match feature_name:
            case "size_per_executor":
                return old_weight * γ_avg
            case "sqrt_size_per_executor":
                return old_weight * γ_avg
            case "executors":
                return old_weight / γ_avg
            case "log_executors":
                return old_weight / np.log(γ_avg + 1)
            case "executors_squared":
                return old_weight / (γ_avg**2)
            case _:
                raise ValueError(f"Unknown feature name: {feature_name}")

    def run_model_transformer(
        self,
        workload: str,
        train_df: pd.DataFrame,
        test_dfs: dict[str, pd.DataFrame],
        model_class: type,
        positive: bool,
        feature_type: str,
        feature_selector_class_str: str,
        features_to_prune: list[str],
        remove_vector_features: bool,
    ) -> list[Result]:
        """
        Runs the model transformer approach for handling different instance types.

        :param workload: Workload name
        :param train_df: Dataframe containing the training configurations and their benchmark times
        :param test_dfs: Dictionary containing the test dataframes
        :param model_class: Model class to use for training
        :param positive: Whether to use positive weights
        :param feature_type: Type of features to use
        :param feature_selector_class_str: Feature selector class to use
        :param features_to_prune: List of features to prune
        :param remove_vector_features: Whether to remove vector features
        :return: List of Result objects containing the test results and other metadata needed for evaluation
        """
        display(self.get_homogeneous_n_cores())
        print("train cores:", sorted(train_df["avg_n_cores"].unique()))
        print("test cores:", sorted(test_dfs["homogeneous"]["avg_n_cores"].unique()))

        all_n_cores = set(self.get_homogeneous_n_cores())
        base_n_cores = min(all_n_cores)
        all_results = [
            self.run_case(
                train_df.loc[train_df["avg_n_cores"] == base_n_cores],
                {
                    "homogeneous": test_dfs["homogeneous"].loc[
                        test_dfs["homogeneous"]["avg_n_cores"] == base_n_cores
                    ]
                },
                # {
                #     k: v.loc[v["avg_n_cores"] == base_n_cores]
                #     for k, v in test_dfs.items()
                # },
                model_class,
                positive,
                feature_type,
                feature_selector_class_str,
                features_to_prune,
                remove_vector_features,
                workload,
                base_n_cores,
            )
        ]

        for n_cores in all_n_cores - {base_n_cores}:
            print(f"Running for n_cores: {n_cores}")
            times = {}
            feature_selector = all_results[0].feature_selector
            feature_selected_train_df = feature_selector._select_features(
                train_df.loc[train_df["avg_n_cores"] == n_cores]
            )

            feature_names = [
                feature_name
                for feature_name in feature_selected_train_df.columns
                if feature_name != "benchmark_time"
            ]

            train_start_time = perf_counter()
            selector = copy.deepcopy(all_results[0].model)

            γ_avg = self.get_γ(
                train_df.loc[train_df["avg_n_cores"] == base_n_cores],
                train_df.loc[train_df["avg_n_cores"] == n_cores],
            )

            selector.model.coef_ = np.array(
                [
                    self.perform_feature(feature_name, old_coef, γ_avg)
                    for feature_name, old_coef in zip(
                        all_results[0].features, selector.model.coef_
                    )
                ]
            )

            times["training"] = perf_counter() - train_start_time

            homogeneous_start_time = perf_counter()
            homogeneous_results = self.test(
                feature_selector,
                selector,
                test_dfs["homogeneous"].loc[
                    test_dfs["homogeneous"]["avg_n_cores"] == n_cores
                ],
            )
            times["homogeneous_testing"] = perf_counter() - homogeneous_start_time

            all_results.append(
                Result(
                    test_df={
                        "homogeneous": homogeneous_results,
                        "heterogeneous": None,
                    },
                    features=feature_names,
                    missing_columns=feature_selector.missing_columns,
                    n_training_points=len(feature_selected_train_df),
                    training_time=feature_selected_train_df["benchmark_time"].sum(),
                    times=times,
                    feature_selector=feature_selector,
                    model=selector,
                    workload=workload,
                    n_cores=n_cores,
                )
            )
        return all_results

    def run_dedicated(
        self,
        workload: str,
        train_df: pd.DataFrame,
        test_dfs: dict[str, pd.DataFrame],
        model_class: type,
        positive: bool,
        feature_type: str,
        feature_selector_class_str: str,
        features_to_prune: list[str],
        remove_vector_features: bool,
    ) -> list[Result]:
        """
        Runs the dedicated model approach for handling different instance types.

        :param workload: Workload name
        :param train_df: Dataframe containing the training configurations and their benchmark times
        :param test_dfs: Dictionary containing the test dataframes
        :param model_class: Model class to use for training
        :param positive: Whether to use positive weights
        :param feature_type: Type of features to use
        :param feature_selector_class_str: Feature selector class to use
        :param features_to_prune: List of features to prune
        :param remove_vector_features: Whether to remove vector features
        :return: List of Result objects containing the test results and other metadata needed for evaluation
        """
        display(self.get_homogeneous_n_cores())

        return [
            self.run_case(
                train_df.loc[train_df["avg_n_cores"] == n_cores],
                {
                    "homogeneous": test_dfs["homogeneous"].loc[
                        test_dfs["homogeneous"]["avg_n_cores"] == n_cores
                    ]
                },
                model_class,
                positive,
                feature_type,
                feature_selector_class_str,
                features_to_prune,
                remove_vector_features,
                workload,
                n_cores,
            )
            for n_cores in self.get_homogeneous_n_cores()
        ]

    def run_unified(
        self,
        workload: str,
        train_df: pd.DataFrame,
        test_dfs: dict[str, pd.DataFrame],
        model_class: type,
        positive: bool,
        feature_type: str,
        feature_selector_class_str: str,
        features_to_prune: list[str],
        remove_vector_features: bool,
    ) -> list[Result]:
        """
        Runs the unified model approach for handling different instance types.

        :param workload: Workload name
        :param train_df: Dataframe containing the training configurations and their benchmark times
        :param test_dfs: Dictionary containing the test dataframes
        :param model_class: Model class to use for training
        :param positive: Whether to use positive weights
        :param feature_type: Type of features to use
        :param feature_selector_class_str: Feature selector class to use
        :param features_to_prune: List of features to prune
        :param remove_vector_features: Whether to remove vector features
        """
        return [
            self.run_case(
                train_df,
                test_dfs,
                model_class,
                positive,
                feature_type,
                feature_selector_class_str,
                features_to_prune,
                remove_vector_features,
                workload,
                None,
            )
        ]

    def run(
        self,
        model_class: type,
        positive: bool,
        feature_type: str,
        doe_type: str,
        feature_selector_class_str: str,
        het_case_handler: str,
        features_to_prune: list[str],
        remove_vector_features: bool,
        n_experiments: int,
    ) -> Results:
        """
        Runs the DOE experiments for all workloads

        :param model_class: Model class to use for training
        :param positive: Whether to use positive weights
        :param feature_type: Type of features to use
        :param doe_type: DOE type to use for selecting experiments
        :param feature_selector_class_str: Feature selector class to use
        :param het_case_handler: Heterogeneous case handler to use
        :param features_to_prune: List of features to prune
        :param remove_vector_features: Whether to remove vector features
        :param n_experiments: Number of experiments to select
        :return: Results object containing all the test results and other metadata needed for evaluation
        """
        all_results = Results()

        for workload in self.all_df["workload"].unique():
            display(Markdown(f"## Workload: {workload}"))

            workload_train_df = self.select_experiments(
                self.doe_getter(workload).run(), doe_type, workload, n_experiments
            )

            # Print size of training dataframe
            print(
                f"Selected {len(workload_train_df)} training points for workload: {workload}"
            )

            workload_test_dfs = self.get_test_dfs(workload)

            match het_case_handler:
                case "dedicated":
                    func = self.run_dedicated
                case "unified":
                    func = self.run_unified
                case "model_transformer":
                    func = self.run_model_transformer
                case _:
                    raise ValueError(f"Unknown het_case_handler: {het_case_handler}")

            for result in func(
                workload=workload,
                train_df=workload_train_df,
                test_dfs=workload_test_dfs,
                model_class=model_class,
                positive=positive,
                feature_type=feature_type,
                feature_selector_class_str=feature_selector_class_str,
                features_to_prune=features_to_prune,
                remove_vector_features=remove_vector_features,
            ):
                all_results.add(result)
        return all_results


def run_experiments(all_settings: dict[str, dict[str, object]]) -> dict[str, Results]:
    """
    Runs the experiments for all settings

    :param all_settings: Dictionary containing the settings for all experiments
    :return: Dictionary containing the results for all experiments
    :rtype: dict[str, Results]
    """
    all_results = {}

    for experiment_name, settings in all_settings.items():
        print(f"Running experiment: {experiment_name}")
        all_results[experiment_name] = settings["doe_runner"].run(
            model_class=settings["model_class"],
            positive=settings["positive"],
            feature_type=settings["feature_type"],
            doe_type=settings["doe_type"],
            feature_selector_class_str=settings["feature_selector_class_str"],
            het_case_handler=settings["het_case_handler"],
            features_to_prune=settings["features_to_prune"],
            remove_vector_features=settings["remove_vector_features"],
            n_experiments=settings["n_experiments"],
        )
    return all_results
