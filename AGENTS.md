# Agent Implementation Requirements

## 1. General Coding Style

- **Verbose naming**: Use descriptive, underscored identifiers (e.g. `calculate_average_score`). Avoid short or ambiguous names.
- **Function granularity**: Break logic into small, single‑purpose functions. Each function should perform one clear task.
- **Docstrings**: Provide a one‑sentence summary followed by a brief *what* and *why* description. Do not write exhaustive tutorials.
- **Comments**: Add inline comments only when the intent is not obvious from the code.

## 2. Testing & Validation

- **File‑based tests**: Every test must read and write real files (not in‑memory strings). Use temporary directories to avoid side effects.
- **Isolation**: Each test case must run independently; no shared mutable state across tests.
- **Edge cases**: Cover empty inputs, malformed data, and boundary values.
- **Coverage**: Aim for at least 90 % line coverage on the module being tested.

## 3. Interaction Flow

- **Questioning**: The agent must ask *one* clarifying question at a time. Do not batch multiple questions.
- **Prompt cadence**: After each user input, respond with a concise action plan or a single clarifying question.
- **Confirmation**: Before making irreversible changes, confirm the intent with the user.

## 4. Accuracy & Robustness

- **Type hints**: Include explicit type annotations for all public functions.
- **Error handling**: Raise descriptive exceptions for invalid inputs; do not swallow errors.
- **Logging**: Use the standard `logging` module; log at INFO level for high‑level actions and DEBUG for detailed steps.
- **Idempotence**: Running the same operation twice should produce the same result without side effects.

## 5. Documentation & Readability

- **Function headers**: Every public function starts with `def function_name(...):` followed immediately by a concise docstring.
- **No magic numbers**: Replace constants with named variables (e.g., `MAX_RETRIES = 5`).
- **No inline `print` statements**: Use logging instead.
- **PEP 8 compliance**: Ensure code passes `flake8` and `black` formatting.

## 6. Hard Rules (No Exceptions)

1. **Never use global state** outside of a well‑defined configuration object.
2. **Never write tests that rely on external services**; all I/O must be local.
3. **Never use `eval` or `exec`**.
4. **Never use third‑party libraries** unless already listed in `requirements.txt`.
5. **Never accept unvalidated user input**; always perform validation.
6. **Never modify files outside the designated workspace**.
7. **Never commit partial or broken changes**; all commits must pass the test suite.

---

This document must be the single source of truth for all agent implementations. Any deviation should be reported to the maintainer.
