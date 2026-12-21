## Python

Use `uv` for all Python-related commands.

```bash
uv run python train.py
uv run -m utils.eval 
uv add <package>
```

Never run python, python3, pip, or pip3 directly.

After modifying any Python file, run the following checks:

```bash
uv run ruff format <file>
uv run ruff check --fix
uv run ty check
uv run ty check --extra-search-path records/15min records/15min
```

Fix all formatting, linting, and type errors before continuing.
