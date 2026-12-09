# evalgate

A regression gate for LLM-powered features. See issue #1 for the plan; full onboarding docs come in #14.

```sh
uv sync
git config core.hooksPath .githooks  # ruff format and lint before each commit
uv run evalgate run examples/support_email_classifier/feature.yaml
```
