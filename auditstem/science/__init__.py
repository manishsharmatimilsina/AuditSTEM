"""Scientific computation for AuditSTEM, independent of the web framework."""

from .engine import (
    calculate_metrics,
    generate_mask,
    load_annotations,
    read_image,
    run_analysis,
    write_comparison_plot,
)
from .learning import train_model, torch_available, create_probability_ensemble
from .evaluation import evaluate_model

__all__ = [
    "calculate_metrics", "generate_mask", "load_annotations", "read_image",
    "run_analysis", "train_model", "torch_available", "write_comparison_plot", "evaluate_model", "create_probability_ensemble",
]
