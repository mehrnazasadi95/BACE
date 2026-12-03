# -*- coding: utf-8 -*-
"""
BACE: Behavior-Adaptive Connectivity Estimation
from Multi-Region Neural Recordings

Official implementation of the NeurIPS 2026 paper.

Modules:
    config.py       - Model and experiment configurations.
    data_utils.py   - Data generation, loading, and preprocessing.
    model.py        - BACE architecture and context-specific graph learning.
    train_eval.py   - Model training and evaluation.
    utils.py        - Visualization and utility functions.
    main_*.py       - Entry points for synthetic and real-data experiments.

Repository:
    https://github.com/mehrnazasadi95/BACE
"""

__version__ = "1.0.0"

__all__ = [
    "config",
    "data_utils",
    "model",
    "train_eval",
    "utils",
]
