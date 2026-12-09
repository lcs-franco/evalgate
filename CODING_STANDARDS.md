# Coding standards

Rules a review applies to every change. Formatting, import order, line length and types are already enforced by ruff and mypy (`pyproject.toml`), so they are not repeated here.

## Comments

- Write a comment only for a *why* the code cannot express: an external API quirk, a non-obvious workaround, a constraint that comes from elsewhere. Example: the comment in `record.py` on why a pull request's head commit comes from the event payload.
- When a comment would explain *what* something is, rename the thing instead.
- Docstrings appear only where a tool renders them (Typer command help) or where they state a contract the signature cannot, such as which error a function raises before any model call.

## Names

- Names say what a value holds or a function does: `_pass_rate_of`, `error_reason`, `raw_output`, `judge_llm`. One-letter and abbreviated names (`s`, `r`, `cfg`) are a finding, comprehensions included.
- Domain concepts use the terms in `GLOSSARY.md`, and avoid the words it lists under *Avoid*. A term the glossary defines keeps that one meaning: *verdict* means the gate verdict, so the judge returns a *rating*.

## Function bodies

Function bodies read as paragraphs, with a blank line:

- after a guard clause (`if …: raise` or `return`);
- between consecutive `try`/`except` blocks;
- before and after a loop;
- before and after any statement that spans several lines;
- before the final `return` of a multi-step function.

Functions of two or three lines are exempt.

## Tests

- Tests drive the entry points the CLI uses (today `run_feature`) and assert only on what comes out: the run record, or the configuration error. No test imports a module's internals to check them.
- The LLM client is the only test double: `tests/fakes.py`'s `ScriptedLLM`, which answers both feature and judge requests. Anything else runs for real, with temporary directories.
- Expected values come from a source independent of the code under test: a literal, a worked example, or the input file itself (for example a hash computed from the file). An assertion that compares a recorded value with itself is a finding.
- Calls to a real provider live in `tests/live/` and are marked `live`, so the default suite never spends money.
