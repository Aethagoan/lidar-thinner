# Agent Implementation Requirements

## General Coding Style

- **Verbose naming**: Use descriptive, underscored identifiers (e.g. `calculate_average_score`). Avoid short or ambiguous names.
- **Function granularity**: Break logic into small, single‑purpose functions. Each function should perform one clear task.
- **Docstrings**: Provide a one‑sentence summary of what the function does, that's all we need.
- **Comments**: Add inline comments only when the intent is not obvious from the code.

## Hard Rules (No Exceptions)

1. **CWD only**; all changes and written code goes in the CWD (Current Working Directory).

---

This document must be the single source of truth for all agent implementations. Any deviation should be reported to the maintainer.

## Specifications

- **Conda environment**: The correct environment is `lidar-thinner-env`. Activate it with `conda activate lidar-thinner-env` before running any scripts.

python -m unittest discover -s tests -q  