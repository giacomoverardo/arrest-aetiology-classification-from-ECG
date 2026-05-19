# Arrest Aetiology Classification From ECG

This repository contains code for training and evaluating deep learning models for ECG-based classification tasks, with a focus on cardiac arrest aetiology and related outcome prediction settings. The project uses Hydra configuration files to combine datasets, models, optimizers, and training settings.

## Main Entry Points

- `main_cross_validation.ipynb`: main notebook for training models and running cross-validation experiments.
- `reevaluate_models.ipynb`: notebook for loading saved experiments and reevaluating trained models.

Additional analysis notebooks are also included for specific reevaluation workflows:

- `reevaluate_models_vs_time.ipynb`
- `reevaluate_models_with_voting.ipynb`

## Configuration Structure

The project is organized around configuration files in `config/`:

- `config/conf.yaml`: base experiment configuration.
- `config/dataset/`: dataset definitions.
- `config/model/`: model definitions.
- `config/optimizer/`: optimizer definitions.
- `config/callbacks/`: training callback definitions.

The main notebook composes these configurations with Hydra and allows overrides such as dataset selection, model type, learning rate, batch size, number of classes, and data location.

## Available Models

The following model configurations are currently available in `config/model/`:

- `cnn-classification`
- `cnntabular-classification`
- `densetabular-classification`
- `ecgFounder-classification`
- `ecgFoundertabular-classification`
- `hubertECG-classification`
- `hubertECGLora-classification`
- `hubertECGLoratabular-classification`
- `hubertECGReinit-classification`
- `hubertECGtabular-classification`
- `lstm-classification`
- `lstmtabular-classification`
- `rese2ecg-classification`
- `rese2ecgtabular-classification`
- `resnetTabular-classification`
- `transformer-classification`
- `transformertabular-classification`

These include ECG-only models as well as multimodal variants that combine ECG and tabular features.

## Data

Datasets are expected to be stored locally and referenced through the `data_path` setting in the experiment configuration.

The NTUH dataset used in this project is not distributed in this repository. Access information is available through the Nightingale documentation:

- https://docs.ngsci.org/datasets/arrest-ntuh-ecg/

## Typical Workflow

1. Set the dataset and model overrides in `main_cross_validation.ipynb`.
2. Set `data_path` to your local dataset directory.
3. Run cross-validation training.
4. Inspect saved outputs under the configured results directory.
5. Use `reevaluate_models.ipynb` to reload and compare trained experiments.

## Repository Layout

- `src/datasets/`: dataset loading and preprocessing logic.
- `src/models/classification/`: model implementations.
- `src/utils/`: utility functions for preprocessing, plotting, callbacks, metrics, and helpers.
- `config/`: experiment configuration files.

## Notes

This repository is intended as a research codebase. Some workflows are notebook-based, and experiments are driven through Hydra configuration overrides rather than a single command-line entry point.