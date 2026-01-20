from sqlalchemy import create_engine
from pathlib import Path
import pandas as pd
import subprocess

import sqlalchemy

NODES = ["testbed0", "testbed1", "testbed2", "testbed4", "testbed5"]
CURRENT_NODES = ["testbed0", "testbed1", "testbed4", "testbed5"]


def to_configuration_arr(configuration_hash: dict[str, int]) -> list[int]:
    """
    Converts the configuration hash to a configuration array.

    :param configuration_hash: Dictionary mapping node names to their values
    :return: List of configuration values for the current nodes
    :rtype: list[int]
    """
    return [v for k, v in configuration_hash.items() if k in CURRENT_NODES]


def get_number_of_partitions(ds_type: str, n_rows: int) -> int:
    """
    Gets the number of partitions for the given dataset type and number of rows.
    :param ds_type: Type of dataset
    :param n_rows: Number of rows in the dataset
    :return: Number of partitions
    :rtype: int
    """
    try:
        find_cmd = f"fd -t d --glob '*{n_rows}*' ~/datasets/{ds_type}/ /backup_pool/datasets/{ds_type}/"
        find_result = subprocess.run(
            find_cmd, shell=True, check=True, stdout=subprocess.PIPE, text=True
        )
        matching_dirs = [d for d in find_result.stdout.strip().split("\n") if d]
        if not matching_dirs:
            raise FileNotFoundError(
                f"No directories found for {ds_type} with {n_rows} rows."
            )

        target_dir = matching_dirs[0]

        count_cmd = f"eza {target_dir} | grep '^part-' | wc -l"
        count_result = subprocess.run(
            count_cmd, shell=True, check=True, stdout=subprocess.PIPE, text=True
        )

        # Return the count as an integer
        return int(count_result.stdout.strip())
    except subprocess.CalledProcessError as e:
        # Hard-coded for artifact
        return {
            "classification": 1146,
            "default": 1146,
            "low_rank_matrix": 2100,
            "regression": 1146
        }[ds_type]


def setup_full_sizes(engine: sqlalchemy.engine.Engine) -> pd.DataFrame:
    """
    Sets up the full sizes dataframe

    :param engine: SQLAlchemy engine connected to the database
    :return: DataFrame containing full sizes with number of partitions
    :rtype: pd.DataFrame
    """
    full_sizes_df = pd.read_sql_table(table_name="full_sizes", con=engine)
    for ds_type in full_sizes_df["ds_type"].unique():
        full_sizes_df.loc[full_sizes_df["ds_type"] == ds_type, "n_partitions"] = (
            get_number_of_partitions(
                ds_type,
                full_sizes_df[full_sizes_df["ds_type"] == ds_type]["n_rows"].max(),
            )
        )
    return full_sizes_df


def setup_benchmark_results(engine: sqlalchemy.engine.Engine, full_sizes_df: pd.DataFrame, sizes_df: pd.DataFrame, workloads_df: pd.DataFrame) -> pd.DataFrame:
    """
    Sets up the benchmark results dataframe

    :param engine: SQLAlchemy engine connected to the database
    :param full_sizes_df: DataFrame containing full sizes
    :param sizes_df: DataFrame containing sizes
    :param workloads_df: DataFrame containing workloads
    :return: DataFrame containing benchmark results with additional computed columns
    :rtype: pd.DataFrame
    """
    benchmark_results_df = pd.read_sql_table(table_name="benchmark_results", con=engine)
    benchmark_results_df["ds_type"] = benchmark_results_df["workload"].apply(
        lambda workload: workloads_df.loc[workloads_df["workload"] == workload][
            "ds_type"
        ].values[0]
    )
    benchmark_results_df["time"] = benchmark_results_df["benchmark_time"]
    benchmark_results_df["input_fraction"] = benchmark_results_df[
        "n_rows"
    ] / benchmark_results_df["ds_type"].apply(
        lambda ds_type: full_sizes_df.loc[full_sizes_df["ds_type"] == ds_type][
            "n_rows"
        ].values[0]
    )
    benchmark_results_df["input_fraction_round"] = benchmark_results_df[
        "input_fraction"
    ].round(3)

    def to_size(n_rows):
        size_row = sizes_df.loc[sizes_df["n_rows"] == n_rows]
        return None if size_row.empty else size_row["size"].values[0]

    benchmark_results_df["size"] = benchmark_results_df["n_rows"].apply(to_size)
    benchmark_results_df["size_gib"] = benchmark_results_df["size"] / (
        1024 * 1024 * 1024
    )

    benchmark_results_df["uvm_ratio"] = benchmark_results_df["size"] / (
        benchmark_results_df["n_gpus"] * (16 * 1024 * 1024 * 1024)
    )

    benchmark_results_df["uvm_enabled"] = benchmark_results_df["uvm_ratio"] > 1

    benchmark_results_df["cost"] = (
        (0.05 / 60)
        * benchmark_results_df["n_gpus"]
        * benchmark_results_df["benchmark_time"]
    )

    benchmark_results_df["time/n_iterations"] = (
        benchmark_results_df["benchmark_time"] / benchmark_results_df["n_iterations"]
    )

    benchmark_results_df["total_n_cores"] = benchmark_results_df["n_gpus"] * 6
    benchmark_results_df["memory_size"] = benchmark_results_df["n_gpus"] * 112

    power_draw_of_cpu_core = 125 / 20  # 125W / 20 cores
    cpu_usage_factor = 1

    power_draw_of_memory = 0.3725  # empirical value mentioned in paper
    pue = 1.67  # 1.125

    carbon_footprint_to_produce_1kWh = 415.6

    benchmark_results_df["cpu_energy_consumption"] = (
        benchmark_results_df["benchmark_time"] / 3600
    ) * benchmark_results_df[
        "total_n_cores"
    ] * power_draw_of_cpu_core * cpu_usage_factor + benchmark_results_df[
        "memory_size"
    ] * power_draw_of_memory * pue * 0.001

    benchmark_results_df["gpu_energy_consumption"] = (
        benchmark_results_df["benchmark_time"] / 3600
    ) * benchmark_results_df[
        "total_n_cores"
    ] * power_draw_of_cpu_core * cpu_usage_factor + benchmark_results_df[
        "memory_size"
    ] * power_draw_of_memory * pue * 0.001

    # benchmark_results_df['energy_consumption'] = benchmark_results_df['energy_consumption'] * carbon_footprint_to_produce_1kWh
    benchmark_results_df.loc[:, "configuration_hash"] = benchmark_results_df.apply(
        lambda row: {node: row[node] for node in NODES}, axis=1
    )

    benchmark_results_df.loc[:, "is_homogeneous"] = benchmark_results_df[NODES].apply(
        lambda testbeds: len(set([x for x in testbeds if x != 0])) == 1, axis=1
    )

    def get_avg_n_cores(testbeds):
        non_x_testbeds = [x for x in testbeds if x != 0]
        return round(4.0 * sum(non_x_testbeds) / len(non_x_testbeds))

    benchmark_results_df.loc[:, "avg_n_cores"] = benchmark_results_df[NODES].apply(
        get_avg_n_cores, axis=1
    )
    benchmark_results_df.loc[:, "machines"] = (
        benchmark_results_df[NODES].astype(bool).sum(axis=1)
    )

    benchmark_results_df["datetime"] = pd.to_datetime(benchmark_results_df["datetime"])
    benchmark_results_df["configuration_arr"] = benchmark_results_df[
        "configuration"
    ].apply(lambda x: tuple([int(part.split("_")[1]) for part in x.split("-")]))

    return benchmark_results_df


def setup_dfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sets up the benchmark results and full sizes dataframes

    :return: Tuple of benchmark results dataframe and full sizes dataframe
    :rtype: tuple[pd.DataFrame, pd.DataFrame]
    """
    db_path = Path("benchmark.db").absolute()
    assert db_path.exists(), f"Database file not found at {db_path}"
    engine = create_engine(f"sqlite:///{db_path}")

    full_sizes_df = setup_full_sizes(engine)
    sizes_df = pd.read_sql_table(table_name="sizes", con=engine)
    workloads_df = pd.read_sql_table(table_name="workloads", con=engine)
    benchmark_results_df = setup_benchmark_results(
        engine, full_sizes_df, sizes_df, workloads_df
    )
    return benchmark_results_df, full_sizes_df
