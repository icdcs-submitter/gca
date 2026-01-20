import numpy as np
import pandas as pd


class ConfigurationSelector:
    """
    Selects the configurations using the trained model
    """

    def __init__(self, model_class: object, positive: bool = True):
        self.model = model_class(positive=positive)

    def _get_features(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the features and labels from the dataframe

        :param df: Dataframe containing the features and labels
        :return: Tuple of labels and features
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        return (
            df["benchmark_time"].to_numpy(),
            df[df.columns.drop("benchmark_time")].to_numpy(),
        )

    def fit(self, train_df: pd.DataFrame) -> object:
        labels, features = self._get_features(train_df)
        return self.model.fit(features, labels)

    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        """
        Predicts the benchmark time for the given configurations

        :param test_df: Dataframe containing the configurations to predict
        :return: Predicted benchmark times
        :rtype: np.ndarray
        """
        _, features = self._get_features(test_df)
        return self.model.predict(features)
