# Contributing to triage-sklearn

## Development Setup

```bash
uv sync
uv run python scripts/generate_fixtures.py
uv run pytest tests/ -v
```

## Framework

This project follows SuperClaude Framework conventions. See [PLANNING.md](PLANNING.md) for architecture and design constraints before making changes — in particular, the cost-asymmetry and exception-pattern rules described there are load-bearing and covered by tests.
