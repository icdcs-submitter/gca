from collections import defaultdict
from dataclasses import dataclass
from sklearn.metrics import mean_absolute_percentage_error
import numpy as np
import pandas as pd


@dataclass
class Result:
    test_df: pd.DataFrame
    features: list
    missing_columns: list
    n_training_points: int
    training_time: float
    times: dict
    feature_selector: pd.DataFrame
    model: object
    workload: str
    n_cores: int | None = None


class Results:
    def __init__(self):
        self.test_df = defaultdict(dict)
        self.features = defaultdict(dict)
        self.missing_columns = defaultdict(dict)
        self.n_training_points = defaultdict(dict)
        self.training_time = defaultdict(dict)
        self.times = defaultdict(dict)
        self.feature_selectors = defaultdict(dict)
        self.models = defaultdict(dict)

    def add(self, result: Result) -> None:
        """
        Adds a Result instance to the Results collection.

        :param result: Result instance to add
        :return: None
        """
        self.test_df[result.workload][result.n_cores] = result.test_df
        self.features[result.workload][result.n_cores] = result.features
        self.missing_columns[result.workload][result.n_cores] = result.missing_columns
        self.n_training_points[result.workload][
            result.n_cores
        ] = result.n_training_points
        self.training_time[result.workload][result.n_cores] = result.training_time
        self.times[result.workload][result.n_cores] = result.times
        self.feature_selectors[result.workload][
            result.n_cores
        ] = result.feature_selector
        self.models[result.workload][result.n_cores] = result.model

    def generate_table_row(
        self,
        df: pd.DataFrame,
        workload: str,
        n_training_points: int,
        training_time: float,
    ) -> dict[str, list[object]]:
        """
        Generates a summary table row for the given workload.

        :param df: DataFrame containing the test results
        :param workload: Workload type
        :param n_training_points: Number of training points used
        :param training_time: Time taken for training
        :return: Dictionary representing a row in the summary table
        :rtype: dict[str, list[object]]
        """
        mape_error = (
            mean_absolute_percentage_error(
                self.test_df["benchmark_time"], self.test_df["predicted_y"]
            )
            * 100.0
        )

        return {
            "Workload": [workload],
            "MAPE (%)": [f"{mape_error:.2f}%"],
            "Min Error (%)": [f"{df['error'].min():.2f}%"],
            "Max Error (%)": [f"{df['error'].max():.2f}%"],
            "Std Dev (%)": [f"{np.std(df['error']):.2f}%"],
            "Training points": [f"{n_training_points}"],
            "Training time (s)": [f"{training_time}"],
            "Test points": [f"{len(df['test_points'])}"],
        }
