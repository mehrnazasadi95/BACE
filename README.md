# BACE: Behavior-Adaptive Connectivity Estimation

This is the official repository for BACE, a forecasting-based framework for estimating behavior-adaptive predictive effective connectivity from multi-region neural recordings.

BACE learns one directed adjacency matrix per behavioral context and trains these graphs end-to-end through a neural forecasting objective. The model uses region-specific temporal encoders, context-specific graph parameters, graph-conditioned projection, and an autoregressive forecasting head.

## Paper

[BACE: Behavior-Adaptive Connectivity Estimation for Interpretable Graphs of Neural Dynamics](https://arxiv.org/abs/2510.20831)

## Release status

The implementation and documentation are being prepared for release. This repository will be updated with the model code, training and evaluation scripts, and instructions for reproducing the experiments.

## Data availability

Clinical recordings and participant-identifying information are not included in this repository.
