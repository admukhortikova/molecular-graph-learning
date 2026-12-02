# Molecular graph learning on BACE

A small benchmark comparing graph neural networks against a Morgan-fingerprint Random Forest baseline on the public MoleculeNet BACE classification dataset. This is a separate study on public data, not a reproduction of the original MSc thesis.

## Method

- Reuse the canonicalization, conflicting-label removal, Morgan fingerprint and scaffold-group splitting protocol from [Molecular ML Baselines](https://github.com/admukhortikova/molecular-ml-baselines).
- Evaluate ten matched scaffold-group holdouts, using starting split seeds 42 + 100i, i = 0, ..., 9, with both classes in train and test. About 20% of scaffold groups are held out per split.
- Compare GCN and GIN (three message-passing layers with mean pooling), AttentiveFP (two atom layers and two molecular attention timesteps), Random Forest (300 trees, minimum leaf size 2) and a class-prior baseline.
- Atom features encode element, degree, formal charge, aromaticity, ring membership and hydrogen count. AttentiveFP additionally consumes bond type, conjugation and ring features; GCN and GIN use untyped connectivity.
- Graph models use 48 hidden units, Adam (learning rate 0.001, weight decay 0.00001), batch size 64, dropout 0.2 and 20 fixed epochs. All graph training occurs on training molecules only, with no test-based checkpoint selection or hyperparameter tuning. Seed 42 is fixed for model training.
- Measure ROC-AUC and average precision on the held-out scaffolds. Report per-split values and mean ± sample standard deviation across overlapping holdouts.

## Reproduce

Python 3.11; CPU training is sufficient. Install PyTorch separately from the CPU wheel index.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/download_bace.py
for i in {0..9}; do
  python scripts/evaluate.py --split "$i" --epochs 20 --output "results/split-$i.json"
done
python scripts/aggregate.py --input results --output results --expected 10
```

The [Actions workflow](.github/workflows/benchmark.yml) executes the ten splits in parallel and aggregates their metrics and plots only if all ten jobs succeed.

## Results

The [completed benchmark run](https://github.com/admukhortikova/molecular-graph-learning/actions/runs/46918748121) evaluated all ten holdouts (1,513 unique molecules). All five graph tests passed in each training job. The reported values are mean ± sample standard deviation.

| Model | ROC-AUC | Average precision |
| --- | ---: | ---: |
| Random Forest | 0.881 ± 0.017 | 0.837 ± 0.033 |
| GCN | 0.691 ± 0.035 | 0.608 ± 0.091 |
| GIN | 0.754 ± 0.029 | 0.650 ± 0.076 |
| AttentiveFP | 0.790 ± 0.029 | 0.729 ± 0.046 |
| Class prior | 0.500 ± 0.000 | 0.437 ± 0.067 |

Random Forest outperformed all graph models under the prespecified settings. AttentiveFP had the highest mean performance among the graph models. This comparison does not establish that fingerprints are universally superior: the dataset is small, the graph models use fixed short training schedules, and the input features differ. An independent validation protocol would be needed to tune architectures and training duration without using the test sets.

![ROC-AUC by holdout](figures/roc_auc.svg)

![Average precision by holdout](figures/average_precision.svg)

The [full per-split records](reports/summary.json) and [CSV table](reports/per_split.csv) are retained in the repository. The SVG plots are drawn from these verified run records; the workflow also produces PNG plots in its result artifact.

## Training duration and inner scaffold validation

The follow-up experiment compares training budgets of 20, 40 and 80 epochs. For each of the ten original outer holdouts, the outer training set is partitioned again by scaffold group (starting seeds 10042 + 100i). The inner fitting, inner validation and outer test scaffold sets are mutually disjoint.

Each graph model is trained for 80 epochs on inner fitting molecules. Training BCE loss, validation ROC-AUC and validation average precision are recorded after each epoch. Among the three prespecified budgets, the one with highest inner validation average precision is selected (ties favor the shorter schedule). A new model is then trained from scratch on the full outer training set for the selected number of epochs and evaluated on the outer test set. The same settings and seed as in the fixed-20 benchmark are used. The selected-epoch policy is compared against the original fixed-20 results on identical test molecules, checked by SHA-256 hashes.

The outer test results were already observed in the initial benchmark. Consequently, this is an exploratory follow-up, not a fresh confirmatory test. Inner validation curves are not test learning curves; their variability is descriptive across overlapping partitions.

```bash
for i in {0..9}; do
  python scripts/learning_curves.py --split "$i" --output "results/curve-$i.json"
done
python scripts/aggregate_curves.py --input results --output results
```

The [learning-curve workflow](.github/workflows/learning-curves.yml) runs this analysis automatically. The [completed follow-up run](https://github.com/admukhortikova/molecular-graph-learning/actions/runs/46919726126) completed all ten holdouts and aggregation successfully; seven tests passed in the training jobs. The results use the same outer test molecules as the original benchmark (verified hashes).

| Model | Epochs selected (20 / 40 / 80) | Outer ROC-AUC | Outer AP | Mean paired ΔROC-AUC vs 20 | Mean paired ΔAP vs 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GCN | 3 / 1 / 6 | 0.754 ± 0.051 | 0.654 ± 0.109 | +0.063 | +0.046 |
| GIN | 0 / 0 / 10 | 0.833 ± 0.031 | 0.745 ± 0.036 | +0.080 | +0.095 |
| AttentiveFP | 2 / 1 / 7 | 0.828 ± 0.032 | 0.771 ± 0.047 | +0.039 | +0.042 |

All three graph models improved on average relative to their earlier fixed-20 runs. GIN selected 80 epochs on all ten inner validations and achieved the highest mean outer ROC-AUC among graph models, whereas AttentiveFP achieved the highest mean outer average precision. Neither exceeded the original Random Forest mean (0.881 ROC-AUC, 0.837 AP). These observations support training duration as one contributor to the initial gap, not as its sole cause. A repeated fixed-20 run with unchanged test partitions showed metric differences up to 0.0092, so small improvements should not be attributed exclusively to training duration. The comparison is exploratory, and uncertainty across overlapping splits is descriptive rather than inferential.

![Training loss](figures/learning_train_loss.svg)

![Inner validation AP](figures/learning_validation_ap.svg)

![Inner validation ROC-AUC](figures/learning_validation_auc.svg)

The [complete learning histories and metrics](reports/learning_summary.json) are retained in the repository.

## AttentiveFP feature ablation

A 2 × 2 factorial feature-masking study investigates the contribution of explicit atom and bond descriptors within the same AttentiveFP architecture.

| Variant | Atom features | Bond features |
| --- | --- | --- |
| Full | All 21 channels | All 7 channels |
| No bond features | All 21 channels | Zero-masked |
| Element only | Element identity (10 channels); others zero-masked | All 7 channels |
| Both masked | Element identity; others zero-masked | Zero-masked |

Atom identity includes nine predefined elements and an unknown category. The masked atom channels describe degree, formal charge, aromaticity, ring membership and hydrogen count. Bond channels encode bond type, conjugation and ring membership. All variants retain the same graph connectivity, tensor dimensions, parameter count and labels. Masking bond features does not remove edges, and some masked information may still be inferred from topology or the remaining atom/bond features.

All four variants are retrained from scratch on each of the ten original scaffold holdouts with 80 fixed epochs and three paired model seeds (42, 43 and 44): 120 fits in total. The 80-epoch budget is informed by the earlier exploratory duration experiment and held constant here. CPU training uses one thread and deterministic PyTorch operations. No test-based model or variant selection is performed in this experiment. Aggregation averages training seeds within each split before computing the mean and sample SD across splits. Paired differences are computed relative to the full-feature variant, with a descriptive factorial interaction contrast.

The test partitions have been inspected in earlier experiments, so this is exploratory; a fresh dataset is needed for confirmatory evaluation. Zero masking tests the value of information in these input channels under fixed settings, not the causal importance of individual chemical properties.

```bash
for i in {0..9}; do
  python scripts/ablation.py --split "$i" --output "results/ablation-$i.json"
done
python scripts/aggregate_ablation.py --input results --output results
```

The [ablation workflow](.github/workflows/ablation.yml) executes the experiment and stores per-seed scores, paired contrasts and plots. The [completed run](https://github.com/admukhortikova/molecular-graph-learning/actions/runs/46921260208) completed all 120 fits and aggregation successfully. Twelve tests passed in each training job. Data and outer test hashes match the original benchmark. Results below are means ± sample SD across ten scaffold splits after averaging the three training seeds within each split.

| Variant | ROC-AUC | Average precision |
| --- | ---: | ---: |
| Full | 0.851 ± 0.021 | 0.794 ± 0.036 |
| No bond features | 0.849 ± 0.021 | 0.793 ± 0.036 |
| Element only | 0.785 ± 0.039 | 0.690 ± 0.052 |
| Both masked | 0.776 ± 0.035 | 0.672 ± 0.044 |

| Paired contrast (variant minus full) | ΔROC-AUC | ΔAP |
| --- | ---: | ---: |
| No bond features | -0.002 ± 0.006 | -0.001 ± 0.009 |
| Element only | -0.066 ± 0.037 | -0.104 ± 0.043 |
| Both masked | -0.075 ± 0.030 | -0.123 ± 0.030 |

Masking supplementary atom channels lowered ROC-AUC and AP on every split, even when bond features were retained. With full atom features, masking explicit bond channels had little average effect (−0.002 ROC-AUC and −0.001 AP), with mixed split-level differences. Masking both groups had the largest average loss. This does not show that chemical bonds are unimportant: connectivity and correlated atom descriptors remain available. Nor does it identify which individual atom descriptor matters most. The full 80-epoch, three-seed protocol reached 0.851 ROC-AUC and 0.794 AP; the original Random Forest mean remains higher (0.881, 0.837). The full-feature ablation setting differs from the earlier validation-selected schedule, so their scores are not a controlled comparison of a single change.

![ROC-AUC feature ablation](figures/ablation_roc_auc.svg)

![Average precision feature ablation](figures/ablation_average_precision.svg)

The [complete JSON report](reports/ablation_summary.json) includes paired effects and the interaction contrast. The [per-seed CSV](reports/ablation_per_seed.csv) retains all 120 fits.

## Cross-dataset replication: BBBP

The [MoleculeNet BBBP dataset](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/bbbp_datasets.py) provides molecular SMILES and binary blood–brain barrier penetration labels (`p_np`). This experiment tests whether the qualitative BACE observations replicate on a different molecular property prediction task. Models are trained from scratch on BBBP; this is **not** transfer learning or external validation of the original BACE-trained predictors.

The source CSV is downloaded from the upstream DeepChem location. Rows with invalid structures or labels are excluded, SMILES are canonicalized, duplicates and conflicting labels are handled as in the BACE benchmark, and empty graphs are removed. The data hash, sample counts and split-specific class prevalence are recorded.

The evaluation settings are fixed before inspecting BBBP test scores: ten scaffold-group holdouts (starting seeds 42 + 100i), three paired model seeds (42, 43, 44), 80 fixed epochs for GNNs, one CPU thread and deterministic PyTorch operations. GCN, GIN and AttentiveFP are compared with a 300-tree Morgan Random Forest and the class-prior baseline. The same three AttentiveFP feature masks from the BACE ablation are evaluated on each split. There are 180 graph fits and 30 forest fits; the full AttentiveFP fit is shared between the model comparison and ablation. All variants use the same train/test molecules within each holdout. Scores are averaged over training seeds within each split before computing summary statistics across splits.

The two datasets have different endpoints, compositions and class prevalences, so absolute AP values should not be directly interpreted as cross-task performance improvements. Scaffold holdouts can overlap across repetitions. This is a replication of the experimental protocol on a second dataset, not evidence of clinical performance or generalization of a trained BACE model to BBBP. No optimization based on BBBP test scores is planned.

```bash
for i in {0..9}; do
  python scripts/bbbp.py --split "$i" --output "results/bbbp-$i.json"
done
python scripts/aggregate_bbbp.py --input results --output results
```

The [BBBP workflow](.github/workflows/bbbp.yml) automatically runs the experiment and aggregates per-seed records, paired ablation effects and plots. The [completed run](https://github.com/admukhortikova/molecular-graph-learning/actions/runs/46927395099) successfully executed all 210 model fits and aggregation. All 14 tests passed in each training job. Of 2,050 source rows, 1,965 unique labeled molecules remained after cleaning; 1,500 were positive (76.3%). Test sizes ranged from 331 to 546 molecules, and positive prevalence from 70.5% to 84.3%. Means ± sample SD across ten splits are reported after averaging three model seeds within each split.

### Model comparison

| Variant | ROC-AUC | Average precision |
| --- | ---: | ---: |
| Random Forest | 0.904 ± 0.027 | 0.961 ± 0.014 |
| GCN | 0.877 ± 0.028 | 0.946 ± 0.018 |
| GIN | 0.899 ± 0.015 | 0.958 ± 0.010 |
| AttentiveFP | 0.907 ± 0.018 | 0.961 ± 0.013 |
| Class prior | 0.500 ± 0.000 | 0.765 ± 0.046 |

AttentiveFP and Random Forest were close: paired AttentiveFP-minus-RF mean differences were 0.0028 ROC-AUC and 0.0002 AP, with split SDs 0.0142 and 0.0114, respectively. These descriptive results do not establish superiority or equivalence. The BACE Random Forest advantage does not clearly replicate on BBBP.

![BBBP model comparison ROC-AUC](figures/bbbp_models_roc_auc.svg)

![BBBP model comparison AP](figures/bbbp_models_average_precision.svg)

### Feature ablation

| Variant | ROC-AUC | Average precision |
| --- | ---: | ---: |
| AttentiveFP | 0.907 ± 0.018 | 0.961 ± 0.013 |
| No bond features | 0.906 ± 0.015 | 0.961 ± 0.012 |
| Element only | 0.868 ± 0.027 | 0.944 ± 0.016 |
| Both masked | 0.868 ± 0.027 | 0.943 ± 0.016 |

With full atom features, explicit bond masking changed mean ROC-AUC by -0.0008 and AP by 0.0002. Masking supplementary atom channels while retaining bond features reduced mean ROC-AUC by 0.039 and AP by 0.017. Both contrasts qualitatively replicate BACE: extra atom channels were useful on every split, while explicit bond channels had little marginal average contribution when full atom descriptors remained. Topology was retained throughout, and these results do not establish individual feature importance.

![BBBP ablation ROC-AUC](figures/bbbp_ablation_roc_auc.svg)

![BBBP ablation AP](figures/bbbp_ablation_average_precision.svg)

The [JSON report](reports/bbbp_summary.json) retains the complete scores and paired contrasts; the [CSV](reports/bbbp_per_seed.csv) contains all 240 score rows (210 fitted models and 30 class-prior records). Higher BBBP AP is not evidence of a universally easier task or improved model quality: the average positive test prevalence was 0.765, compared with 0.437 for BACE. The protocols and endpoints also differ.

### Overall conclusions

Across the two public datasets, model rankings depend on the prediction task and training protocol; a strong fingerprint baseline remains essential. Longer training improved GNN scores on BACE under the exploratory validation-selected policy. Supplementary atom descriptors contributed more than explicit bond channels under the fixed AttentiveFP masking protocol on both datasets. These are descriptive benchmark observations, not claims of prospective drug discovery performance.

## Limitations

Fixed settings do not establish optimal architecture performance. GCN and GIN do not use explicit bond attributes, unlike AttentiveFP, so the comparison mixes architectural and feature differences. The models do not use conformers or stereochemical atom features. Repeated scaffold holdouts overlap, and the observed standard deviations are not confidence intervals. The BBBP replication uses a different endpoint, not an independent validation cohort for BACE. Average precision depends on class prevalence. Results on BACE do not imply performance on unrelated targets or prospective screening.

## References

- Wu et al. (2018). MoleculeNet: a benchmark for molecular machine learning. https://doi.org/10.1039/C7SC02664A
- Kipf and Welling (2017). Semi-Supervised Classification with Graph Convolutional Networks. https://arxiv.org/abs/1609.02907
- Xu et al. (2019). How Powerful are Graph Neural Networks? https://arxiv.org/abs/1810.00826
- Xiong et al. (2020). Pushing the Boundaries of Molecular Representation for Drug Discovery with the Graph Attention Mechanism. https://doi.org/10.1021/acs.jmedchem.9b00959
