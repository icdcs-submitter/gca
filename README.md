# Graph-aware Configuration Assistant (GCA)

This repository contains the artifact for the ICDCS submission.
- [graph-dataset.ipynb](graph-dataset.ipynb) is the notebook that is used to generates [the first figure](fig-i-relative_benchmark_50gb.pdf), which shows the relationship between the cluster configuration and cost/time as the number of GPUs increases.
- [gca-standard-baseline.ipynb](gca-standard-baseline.ipynb) is the notebook that generates [the third figure](fig-iv-comparison_prediction_accuracy.pdf), which shows the prediction accuracy of GCA and other two baselines.
- [gca-ablation.ipynb](gca-ablation.ipynb) is the notebook that generates the fourth figures [a)](fig-v-a-ablation_gca_dataset_heterogeneous.pdf) and [b)](fig-v-b-ablation_gca_dataset_homogeneous.pdf), both of which shows the effects on the prediction accuracy of GCA when removing the proposed features.
- [gca-feature-selection.ipynb](gca-feature-selection.ipynb]) is the notebook that generates the fourth table, which shows the effect of feature selection on the chosen coefficients, prediction accuracy, and feature selection and training times.

To run the experiments, Python <=3.10 is needed as minepy does not supports newer Python and numpy versions. All of the packages used can be found in [gca-packages.yml](gca-packages.yml).
