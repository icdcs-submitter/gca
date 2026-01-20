from collections.abc import Iterable
import numpy as np
import pandas as pd
from helper.design_of_experiment import (
    ErnestDesignOfExperiment,
    GCADesignOfExperiment,
    SilhouetteDesignOfExperiment,
)
from helper.doe_runner import DoERunner
from helper.constants import DS_TYPES, N_NODES, GPUS_PER_NODE


def _to_config_tuple(x) -> tuple | None:
    """
    Converts the input to a tuple of integers representing the configuration.

    :param x: Input configuration in various formats (list, tuple, ndarray, or string)
    :return: Tuple of integers if conversion is successful, otherwise None
    :rtype: tuple | None
    """
    if isinstance(x, (list, tuple, np.ndarray)):
        return tuple(np.asarray(x, dtype=int))
    if isinstance(x, str):
        parts = x.split("-")
        try:
            return tuple(np.array(parts, dtype=int))
        except ValueError:
            return None
    return None


def get_point_type(configuration: Iterable[int]) -> str:
    """
    Determines if the configuration is 'homogeneous' or 'heterogeneous'.

    :param configuration: Iterable of integers representing the configuration
    :return: 'homogeneous' if all non-zero elements are the same, otherwise 'heterogeneous'
    :rtype: str
    """
    cfg = tuple(configuration)
    cfg_no_zero = {c for c in cfg if c != 0}
    return "heterogeneous" if len(cfg_no_zero) > 1 else "homogeneous"


def get_experiments(workload_df: pd.DataFrame) -> pd.DataFrame:
    """
    Gets the fastest experiments for each configuration and size.

    :param workload_df: DataFrame containing the workload data
    :return: DataFrame with the best experiments
    :rtype: pd.DataFrame
    """
    wdf = workload_df.copy()
    wdf["configuration_tuple"] = wdf.get(
        "configuration_arr", wdf["configuration"]
    ).apply(_to_config_tuple)
    wdf = wdf.dropna(subset=["configuration_tuple"])
    wdf = wdf[~wdf["configuration_tuple"].apply(lambda cfg: 3 in cfg)]
    wdf["config_sum"] = wdf["configuration_tuple"].apply(np.sum)

    best = (
        wdf[wdf["experiment_type"] == "test"]
        .sort_values("benchmark_time")
        .groupby(["configuration_tuple", "size_gib"], observed=True)
        .first()
        .reset_index()
    )
    best = best.loc[(best["size_gib"] - best["config_sum"] * 16) < -0.1]

    return best[["n_rows", "configuration_tuple", "benchmark_time"]].rename(
        columns={"configuration_tuple": "configuration"}
    )


def get_found_rows(
    whole_df: pd.DataFrame,
    configs: pd.DataFrame,
    n_nodes: int,
    is_homogeneous: bool,
    workload: str,
) -> pd.DataFrame:
    """
    Gets rows that match the given configurations from the whole dataframe.

    :param whole_df: DataFrame containing all the data
    :param configs: DataFrame containing the configurations to match
    :param n_nodes: Number of nodes in the configuration
    :param is_homogeneous: If rows have to be homogeneous
    :param workload: Workload type
    :return: DataFrame with the matching rows
    :rtype: pd.DataFrame
    """
    test_df = whole_df.loc[
        (whole_df["experiment_type"] == "test")
        & (whole_df["is_homogeneous"] == is_homogeneous)
        & (whole_df["workload"] == workload)
    ].copy()

    test_df["configuration"] = test_df.get(
        "configuration_arr", test_df["configuration"]
    ).apply(_to_config_tuple)
    test_df = test_df.dropna(subset=["configuration"])

    valid_pairs = set(zip(configs["configuration"], configs["n_rows"]))
    mask = test_df.apply(
        lambda r: (r["configuration"], r["n_rows"]) in valid_pairs, axis=1
    )
    test_df = test_df.loc[mask]

    test_df = test_df.loc[
        test_df.groupby(["configuration", "size_gib"])["benchmark_time"].idxmin()
    ].reset_index(drop=True)

    print(
        f"Debug: Found {len(test_df)} matching pairs out of {len(valid_pairs)} valid pairs in test_df"
    )
    return test_df


def get_test_dfs(df: pd.DataFrame, n_nodes: int) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Gets the test dataframes for homogeneous and heterogeneous configurations.

    :param df: DataFrame containing all the data
    :param n_nodes: Number of nodes in the configuration
    :return: Dictionary with test dataframes for 'homogeneous' and 'heterogeneous'
    :rtype: dict
    """
    all_test_dfs = {"heterogeneous": {}, "homogeneous": {}}
    for workload in df["workload"].unique():
        print(f"Workload type: {workload}")
        workload_df = df[df["workload"] == workload]
        workload_experiments = get_experiments(workload_df)
        for point_type in ["homogeneous", "heterogeneous"]:
            point_experiments = workload_experiments[
                workload_experiments["configuration"].apply(get_point_type)
                == point_type
            ]
            all_test_dfs[point_type][workload] = get_found_rows(
                df,
                point_experiments,
                n_nodes,
                is_homogeneous=(point_type == "homogeneous"),
                workload=workload,
            )
    return all_test_dfs


def get_doe_getters(full_sizes_df, n_partitions) -> dict[str, callable]:
    return {
        "ernest": (
            lambda workload: ErnestDesignOfExperiment(
                scale_min=0.01,
                scale_max=0.1,
                total_parts=n_partitions[DS_TYPES[workload]],
                n_exectors_min=1,
                n_exectors_max=4,
                cores_per_executor=4,
                budget=10.0,
                scale_interpolate=0.01,
            )
        ),
        "silhouette": (
            lambda workload: SilhouetteDesignOfExperiment(
                scale_min=0.01,
                scale_max=0.1,
                total_parts=n_partitions[DS_TYPES[workload]],
                n_exectors_min=1,
                n_exectors_max=4,
                cores_per_executor=4,
                budget=10.0,
                scale_interpolate=0.01,
            )
        ),
        "gca": (
            lambda workload: GCADesignOfExperiment(
                scale_min=0.01,
                scale_max=0.1,
                total_parts=n_partitions[DS_TYPES[workload]],
                total_size=full_sizes_df[
                    full_sizes_df["ds_type"] == DS_TYPES[workload]
                ]["size"].values[0],
                cluster_configuration=tuple([GPUS_PER_NODE] * N_NODES),
                cores_per_executor=4,
                budget=10.0,
                scale_interpolate=0.01,
            )
        ),
        "gca-100": (
            lambda workload: GCADesignOfExperiment(
                scale_min=0.01,
                scale_max=0.1,
                total_parts=n_partitions[DS_TYPES[workload]],
                total_size=full_sizes_df[
                    full_sizes_df["ds_type"] == DS_TYPES[workload]
                ]["size"].values[0],
                cluster_configuration=tuple([GPUS_PER_NODE] * N_NODES),
                cores_per_executor=4,
                budget=100.0,
                scale_interpolate=0.01,
            )
        ),
        "unified": (
            lambda workload: ErnestDesignOfExperiment(
                scale_min=0.01,
                scale_max=0.1,
                total_parts=n_partitions[DS_TYPES[workload]],
                n_exectors_min=1,
                n_exectors_max=16,
                cores_per_executor=4,
                budget=10.0,
                scale_interpolate=0.01,
            )
        ),
    }


def get_n_partitions(full_sizes_df: pd.DataFrame) -> dict[str, int]:
    """
    Get the number of partitions for each dataset type.

    @param full_sizes_df: DataFrame containing full sizes information.
    @return: Dictionary mapping dataset types to their number of partitions.
    @rtype: dict[str, int]
    """
    return {
        ds_type: full_sizes_df[full_sizes_df["ds_type"] == ds_type][
            "n_partitions"
        ].values[0]
        for ds_type in full_sizes_df["ds_type"].unique()
    }


def get_doe_runners(
    full_sizes_df: pd.DataFrame,
    benchmark_results_df: pd.DataFrame,
    all_test_dfs: dict[str, pd.DataFrame],
) -> dict[str, DoERunner]:
    """
    Get DoE runners for different DoE types.

    @param full_sizes_df: DataFrame containing full sizes information.
    @param benchmark_results_df: DataFrame containing benchmark results.
    @param all_test_dfs: Dictionary of test DataFrames for different workloads.
    @return: Dictionary mapping DoE types to their corresponding DoERunner instances.
    """
    n_partitions = get_n_partitions(full_sizes_df)
    doe_getters = get_doe_getters(full_sizes_df, n_partitions)

    return {
        model_name: DoERunner(
            benchmark_results_df, all_test_dfs, doe_getter=doe_getters[model_name]
        )
        for model_name in doe_getters.keys()
    }
