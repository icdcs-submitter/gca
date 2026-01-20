from collections import OrderedDict, defaultdict
from collections.abc import Iterator
import cvxpy as cvx
import numpy as np
import pandas as pd
import itertools
from cvxpy.atoms.tr_inv import tr_inv
from abc import ABC, abstractmethod


class DesignOfExperiment(ABC):
    """
    Abstract base class for Design of Experiment.
    """

    @abstractmethod
    def optimize(self, value: cvx.Expression) -> cvx.Problem:
        """
        Define the optimization function (e.g., maximization or minimization).

                :param value: The value to optimize.
        :return: The CVXPY objective function.
        :rtype: cvxpy.Expression
        """
        pass

    @abstractmethod
    def build_experiments_dictionary(self, experiments):
        """
        Builds a dictionary containing the experiments

        :param experiments: List of selected configurations and their weights.
        :return: A dictionary of experiments that can be turned into a dataframe.
        :rtype: dict
        """
        pass

    @abstractmethod
    def _construct_objective(self, covariance_matrices, weights):
        """
        Construct the CVX objective function.

        :param covariance_matrices: List of covariance matrices for each sample.
        :param weights: CVXPY variable representing weights for each sample.
        :return: The CVXPY objective function.
        :rtype: cvxpy.Expression
        """
        pass

    def _get_covariance_matrices(self, features_arr: np.ndarray) -> Iterator[np.ndarray]:
        """Returns a list of covariance matrices given experiment design features

        :param features_arr: Array of features for each sample.
        :return: Generator of covariance matrices.
        :rtype: Iterator[np.ndarray]        
        """
        col_means = np.mean(features_arr, axis=0)
        eps = 1e-12
        safe_col_means = np.where(np.abs(col_means) < eps, eps, col_means)
        means_inv = 1.0 / safe_col_means
        num_row = features_arr.shape[0]
        for i in range(0, num_row):
            feature_row = features_arr[i,]
            ftf = np.outer(feature_row.transpose(), feature_row)
            yield np.diag(means_inv).transpose().dot(ftf.dot(np.diag(means_inv)))

    def _do_a_criterion(
        self, covariance_matrices: list, weights: cvx.Variable
    ) -> cvx.Expression:
        """
            Constructs the A-criterion CVX objective function.
            :param covariance_matrices: List of covariance matrices for each sample.
            :param weights: CVXPY variable representing weights for each sample.
            :return: The CVXPY A-criterion objective function.
            :rtype: cvxpy.Expression
        """
        num_samples = len(covariance_matrices)
        num_dim = int(covariance_matrices[0].shape[0])
        info_matrix = sum(
            weights[j] * covariance_matrices[j] for j in range(num_samples)
        )
        ridge = 1e-6 * np.eye(num_dim)
        return tr_inv(info_matrix + ridge)

    def _do_d_criterion(
        self, covariance_matrices: list, weights: cvx.Variable
    ) -> cvx.Expression:
        """
            Constructs the D-criterion CVX objective function.
            :param covariance_matrices: List of covariance matrices for each sample.
            :param weights: CVXPY variable representing weights for each sample.
            :return: The CVXPY D-criterion objective function.
            :rtype: cvxpy.Expression
        """
        num_samples = len(covariance_matrices)
        num_dim = int(covariance_matrices[0].shape[0])
        matrix_part = np.zeros([num_dim, num_dim])

        for j in range(0, num_samples):
            matrix_part = matrix_part + covariance_matrices[j] * weights[j]

        return cvx.log_det(matrix_part)

    def _construct_constraints(self, weights: cvx.Variable, samples: list) -> list:
        """Construct non-negative weights and budget constraints

        :param weights: CVXPY variable representing weights for each sample.
        :param samples: List of samples.
        :return: List of CVXPY constraints.
        :rtype: list        
        """
        return [
            0 <= weights,
            weights <= 1,
            self._get_cost(weights, samples) <= self.budget,
        ]

    def _convert_to_parts(self, fraction: float) -> int:
        """Convert input fraction into number of partitions

        :param fraction: Input fraction.
        :return: Number of partitions.
        :rtype: int        
        """
        return int(np.ceil(fraction * self.total_parts))

    def _get_cost(self, weights: cvx.Variable, samples: list) -> cvx.Expression:
        """Estimate the cost of an experiment. Right now this is input_frac/machines
        
        :param weights: CVXPY variable representing weights for each sample.
        :param samples: List of samples.
        :return: CVXPY expression representing the cost.
        :rtype: cvxpy.Expression
        """
        cost = 0
        num_samples = len(samples)
        for i in range(0, num_samples):
            scale = samples[i][0]
            try:
                config = iter(samples[i][1])
            except TypeError:
                config = [samples[i][1]]

            cost = cost + (
                float(scale) / self.scale_min * 1.0 / float(sum(config)) * weights[i]
            )
        return cost

    def run(self) -> pd.DataFrame:
        """
        Run the design of experiment algorithm.

        :return: A DataFrame containing the selected configurations and their weights.
        :rtype: pd.DataFrame
        """
        all_samples = list(self._get_all_samples())
        num_samples = len(all_samples)

        all_sample_features = np.array(
            [self._get_features(sample) for sample in all_samples]
        )
        covariance_matrices = list(self._get_covariance_matrices(all_sample_features))

        weights = cvx.Variable(num_samples)
        objective = self.optimize(
            self._construct_objective(covariance_matrices, weights)
        )

        constraints = self._construct_constraints(weights, all_samples)
        problem = cvx.Problem(objective, constraints)
        opt_val = problem.solve(solver=cvx.MOSEK)

        filtered_weights_idxs = []
        for i in range(0, num_samples):
            if weights[i].value > self.MIN_WEIGHT_FOR_SELECTION:
                filtered_weights_idxs.append((weights[i].value, i))

        sorted_by_weight = sorted(
            filtered_weights_idxs, key=lambda t: t[0], reverse=True
        )

        experiments = [
            (
                self._convert_to_parts(all_samples[idx][0]),
                all_samples[idx][0],
                all_samples[idx][1],
                l,
            )
            for (l, idx) in sorted_by_weight
        ]

        return pd.DataFrame(self.build_experiments_dictionary(experiments))


class ErnestDesignOfExperiment(DesignOfExperiment):
    MIN_WEIGHT_FOR_SELECTION = 0.1

    """
    A Design of Experiment.
    """

    def __init__(
        self,
        scale_min: float,
        scale_max: float,
        total_parts: int,
        n_exectors_min: int = 1,
        n_exectors_max: int = 16,
        cores_per_executor: int = 4,
        budget: float = 10.0,
        scale_interpolate: float = 0.1,
    ):
        """
        Create an sample design instance.

        :param self: The object being created
        :type self: ExperimentDesign
        :param scale_min: Minimum scale to use in experiments
        :type scale_min: float
        :param scale_max: Maximum scale to use in experiments
        :type scale_max: float
        :param total_parts: Total number of partitions in the dataset
        :type total_parts: int
        :param n_exectors_min: Minimum number of executors to use in experiments
        :type n_exectors_min: int
        :param n_exectors_max: Maximum number of executors to use in experiments
        :type n_exectors_max: int
        :param cores_per_executor: Cores or slots available per machine
        :type cores_per_executor: int
        :param budget: Budget for the experiment design problem
        :type budget: float
        :param num_parts_interpolate: Number of samples to interpolate between parts_min and parts_max
        :type budget: float
        """
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.total_parts = total_parts
        self.n_exectors_min = n_exectors_min
        self.n_exectors_max = n_exectors_max
        self.cores_per_executor = cores_per_executor
        self.budget = budget
        self.scale_interpolate = scale_interpolate

    def _get_all_samples(self) -> Iterator[list]:
        """Enumerate all the training samples given the params for experiment design
        
        :return: Generator of all possible samples.
        :rtype: Iterator[list]        
        """
        n_executors_range = range(self.n_exectors_min, self.n_exectors_max + 1)
        scale_range = np.arange(self.scale_min, self.scale_max, self.scale_interpolate)

        for scale in scale_range:
            for n_executors in n_executors_range:
                if (
                    np.round(scale * self.total_parts)
                    >= self.cores_per_executor * n_executors
                ):
                    yield [scale, n_executors]

    def _get_features(self, training_sample: list) -> list:
        """Compute the features for a given sample. Sample is expected to be [input_frac, machines]
        
        :param training_sample: A list representing a training sample.
        :return: A list of features for the given sample.
        :rtype: list
        """
        scale = training_sample[0]  # y, scale
        n_executors = training_sample[1]  # x, n instances
        return [
            1,
            float(scale) / float(n_executors),
            float(n_executors),
            np.log(n_executors),
        ]

    def _construct_objective(
        self, covariance_matrices: list, weights: cvx.Variable
    ) -> cvx.Expression:
        """Constructs A-criterion CVX objective function. 

        :param covariance_matrices: List of covariance matrices for each sample.
        :param weights: CVXPY variable representing weights for each sample.
        :return: The CVXPY objective function.
        :rtype: cvxpy.Expression
        """
        return self._do_a_criterion(covariance_matrices, weights)

    def optimize(self, value: cvx.Expression) -> cvx.Problem:
        """
        Minimizes the given value.

        :param value: The value to minimize.
        :return: The CVXPY objective function.
        """
        return cvx.Minimize(value)

    def build_experiments_dictionary(self, experiments):
        """
        Builds a dictionary containing the experiments

        :param experiments: List of selected configurations and their weights.
        :return: A dictionary of experiments that can be turned into a dataframe.
        :rtype: dict
        """
        return {
            "n_partitions": [experiment[0] for experiment in experiments],
            "input_fraction": [experiment[1] for experiment in experiments],
            "input_fraction_round": [
                experiment[1].round(3) for experiment in experiments
            ],
            "machines": [experiment[2] for experiment in experiments],
            "weight": [experiment[3] for experiment in experiments],
        }


class SilhouetteDesignOfExperiment(DesignOfExperiment):
    MIN_WEIGHT_FOR_SELECTION = 0.1

    """
    A Design of Experiment.
    """

    def __init__(
        self,
        scale_min: float,
        scale_max: float,
        total_parts: int,
        n_exectors_min: int = 1,
        n_exectors_max: int = 16,
        cores_per_executor: int = 4,
        budget: float = 10.0,
        scale_interpolate: float = 0.1,
    ):
        """
        Create an sample design instance.

        :param self: The object being created
        :type self: ExperimentDesign
        :param scale_min: Minimum scale to use in experiments
        :type scale_min: float
        :param scale_max: Maximum scale to use in experiments
        :type scale_max: float
        :param total_parts: Total number of partitions in the dataset
        :type total_parts: int
        :param n_exectors_min: Minimum number of executors to use in experiments
        :type n_exectors_min: int
        :param n_exectors_max: Maximum number of executors to use in experiments
        :type n_exectors_max: int
        :param cores_per_executor: Cores or slots available per machine
        :type cores_per_executor: int
        :param budget: Budget for the experiment design problem
        :type budget: float
        :param num_parts_interpolate: Number of samples to interpolate between parts_min and parts_max
        :type budget: float
        """
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.total_parts = total_parts
        self.n_exectors_min = n_exectors_min
        self.n_exectors_max = n_exectors_max
        self.cores_per_executor = cores_per_executor
        self.budget = budget
        self.scale_interpolate = scale_interpolate

    def _get_all_samples(self) -> Iterator[list]:
        """Enumerate all the training samples given the params for experiment design
        
        :return: Generator of all possible samples.
        :rtype: Iterator[list]
        """
        n_executors_range = range(self.n_exectors_min, self.n_exectors_max + 1)
        scale_range = np.arange(self.scale_min, self.scale_max, self.scale_interpolate)

        for scale in scale_range:
            for n_executors in n_executors_range:
                if (
                    np.round(scale * self.total_parts)
                    >= self.cores_per_executor * n_executors
                ):
                    yield [scale, n_executors]

    def _get_features(self, training_sample: list) -> list:
        """Compute the features for a given sample. Sample is expected to be [input_frac, machines]

        :param training_sample: A list representing a training sample.
        :return: A list of features for the given sample.
        :rtype: list
        """
        scale = training_sample[0]  # y, scale
        n_executors = training_sample[1]  # x, n instances
        return [
            1,
            float(scale) / float(n_executors),
            np.sqrt(scale) / float(n_executors),
            float(n_executors),
            np.log(n_executors),
            np.square(n_executors),
        ]

    def _construct_objective(self, covariance_matrices: list, weights: list):
        """Constructs D-criterion CVX objective function.

        :param covariance_matrices: List of covariance matrices for each sample.
        :param weights: CVXPY variable representing weights for each sample.
        :return: The CVXPY objective function.
        :rtype: cvxpy.Expression
        """
        return self._do_d_criterion(covariance_matrices, weights)

    def optimize(self, value: cvx.Expression) -> cvx.Problem:
        """
        Maximizes the given value.
        :param value: The value to maximize.
        :return: The CVXPY objective function.
        """
        return cvx.Maximize(value)

    def build_experiments_dictionary(self, experiments: list) -> dict:
        """
        Builds a dictionary containing the experiments

        :param experiments: List of selected configurations and their weights.
        :return: A dictionary of experiments that can be turned into a dataframe.
        :rtype: dict        
        """
        return {
            "n_partitions": [experiment[0] for experiment in experiments],
            "input_fraction": [experiment[1] for experiment in experiments],
            "input_fraction_round": [
                experiment[1].round(3) for experiment in experiments
            ],
            "machines": [experiment[2] for experiment in experiments],
            "weight": [experiment[3] for experiment in experiments],
        }


class GCADesignOfExperiment(DesignOfExperiment):
    MIN_WEIGHT_FOR_SELECTION = 0.1

    """
    A Design of Experiment.
    """

    def __init__(
        self,
        scale_min: float,
        scale_max: float,
        total_parts: int,
        total_size: int,
        cluster_configuration: list,
        cores_per_executor: int = 4,
        budget: float = 10.0,
        scale_interpolate: float = 0.1,
    ):
        """
        Create an sample design instance.

        :param self: The object being created
        :type self: ExperimentDesign
        :param scale_min: Minimum scale to use in experiments
        :type scale_min: float
        :param scale_max: Maximum scale to use in experiments
        :type scale_max: float
        :param total_parts: Total number of partitions in the dataset
        :type total_parts: int
        :param total_size: Total size of the dataset
        :type total_size: int
        :param cluster_configuration: A list of number of GPUs per machine in the cluster
        :type cluster_configuration: List[int]
        :param cores_per_executor: Cores or slots available per machine
        :type cores_per_executor: int
        :param budget: Budget for the experiment design problem
        :type budget: float
        :param scale_interpolate: Step size for scale interpolation
        :type scale_interpolate: float
        """
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.total_parts = total_parts
        self.total_size = total_size
        self.cluster_configuration = cluster_configuration
        self.cores_per_executor = cores_per_executor
        self.budget = budget
        self.scale_interpolate = scale_interpolate

    def _get_all_samples(self) -> Iterator[list]:
        """
        Enumerate all the training samples given the params for experiment design

        :return: Generator of all possible samples.
        :rtype: Iterator[list]
        """
        n_capacities = defaultdict(list)
        for i, cap in enumerate(self.cluster_configuration):
            n_capacities[cap].append(i)

        allowed_n_gpus = [0, 1, 2, 4, 8]

        group_options = [
            (
                indices,
                list(
                    itertools.combinations_with_replacement(
                        [n_gpus for n_gpus in allowed_n_gpus if n_gpus <= node_n_gpus],
                        r=len(indices),
                    )
                ),
            )
            for node_n_gpus, indices in OrderedDict(
                sorted(n_capacities.items())
            ).items()
        ]

        configs = [
            tuple(
                val
                for _, val in sorted(
                    (
                        (indices[pos], assigned[pos])
                        for (indices, _), assigned in zip(group_options, grouped)
                        for pos in range(len(indices))
                    ),
                    key=lambda x: x[0],
                )
            )
            for grouped in itertools.product(*[opts for _, opts in group_options])
        ]

        scale_range = np.arange(self.scale_min, self.scale_max, self.scale_interpolate)
        n_valid_configs = 0
        for scale in scale_range:
            for config in configs:
                total_gpus = sum(config)
                if total_gpus == 0:
                    continue
                if (
                    np.round(scale * self.total_parts)
                    >= self.cores_per_executor * total_gpus
                ):
                    if (
                        np.round(scale * self.total_size)
                        < total_gpus * 16 * 1024 * 1024 * 1024
                    ):
                        n_valid_configs += 1
                        yield [scale, config]
        if n_valid_configs == 0:
            raise ValueError("No valid configurations found.")

    def _get_features(self, training_sample):
        """Compute the features for a given sample. Sample is expected to be [input_frac, machines]

        :param training_sample: A list representing a training sample.
        :return: A list of features for the given sample.
        :rtype: list
        """
        scale = training_sample[0]  # y, scale
        config = training_sample[1]  # x, n instances
        n_gpus = sum(config)

        all_edges = n_gpus * (n_gpus - 1) / 2
        node_gpus = np.array(config, dtype=float)

        node_edges = node_gpus * (node_gpus - 1) / 2
        node_edges_ratios = np.divide(
            node_edges, all_edges, out=np.zeros_like(node_edges), where=all_edges > 0
        )
        outer_edges = all_edges - np.sum(node_edges)
        outer_edges_ratio = outer_edges / all_edges if all_edges > 0 else 0

        return [
            1,
            float(scale) / float(n_gpus),
            scale,
            np.log(n_gpus),
            outer_edges_ratio,
            np.sqrt(scale) / float(n_gpus),
            (scale**2) / float(n_gpus),
            # *node_edges_ratios,
            # *node_gpus,
        ]

    def _construct_objective(
        self, covariance_matrices: list, weights: cvx.Variable
    ) -> cvx.Expression:
        """
        Constructs A-criterion CVX objective function.

        :param covariance_matrices: List of covariance matrices for each sample.
        :param weights: CVXPY variable representing weights for each sample.
        :return: The CVXPY objective function.
        :rtype: cvxpy.Expression
        """
        return self._do_a_criterion(covariance_matrices, weights)

    def optimize(self, value: cvx.Expression) -> cvx.Problem:
        """
        Minimizes the given value.

        :param value: The value to minimize.
        :return: The CVXPY objective function.
        """
        return cvx.Minimize(value)

    def build_experiments_dictionary(self, experiments: list) -> dict:
        """
        Builds a dictionary containing the experiments

        :param experiments: List of selected configurations and their weights.
        :return: A dictionary of experiments that can be turned into a dataframe.
        :rtype: dict
        """
        return {
            "n_partitions": [experiment[0] for experiment in experiments],
            "input_fraction": [experiment[1] for experiment in experiments],
            "input_fraction_round": [
                experiment[1].round(3) for experiment in experiments
            ],
            "configuration_arr": [experiment[2] for experiment in experiments],
            "weight": [experiment[3] for experiment in experiments],
        }
