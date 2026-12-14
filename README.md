# RepoPilot AI

A command-line tool that helps you understand a Python codebase. It scans a
repository, indexes its functions and classes, maps imports between files,
and answers questions about the code with file and line references.

Everything runs locally. No account or API key is needed.

## What it can do

| Command | What it does |
|---|---|
| `repopilot index <repo>` | List the Python files in a repository |
| `repopilot analyze <repo>` | Count functions, classes, methods and imports |
| `repopilot save <repo>` | Save the code index to SQLite |
| `repopilot search <repo> "<name>" [--exact]` | Find functions and classes by name |
| `repopilot deps <repo> [--external]` | Map which files import which |
| `repopilot chunks <repo>` | Split the code into pieces for AI search |
| `repopilot embed <repo> [--embedder hash]` | Turn the chunks into vectors and save them |
| `repopilot ask <repo> "<question>"` | Find the code that best matches a question |
| `repopilot ask <repo> "<question>" --answer` | Write an answer from that code, with citations |

Useful options for `ask`: `--top N`, `--code`, `--no-tests`, `--provider`, `--model`.

## How it works

```
scan files -> parse with Tree-sitter -> index in SQLite -> map imports
                       |
              split into chunks (functions, methods, classes)
                       |
              turn each chunk into a vector -> store in SQLite
                       |
   question -> find the closest chunks -> (optional) ask a local model
                       |
        ranked code locations, or a written answer with checked citations
```

- **Chunks.** Each function, method and class becomes one chunk with its file
  and line numbers. Long chunks are cut at 80 lines.
- **Embedders.** `hash` is fast, works offline and matches on shared words (with
  simple stemming, so "saved" matches `save_session`). `fastembed` is an
  optional real model that matches on meaning.
- **Answers.** `--answer` sends the best chunks to a local model through
  [Ollama](https://ollama.com). The prompt tells the model to use only that code
  and to cite it. RepoPilot then checks every citation against the code the
  model was given and warns about any it can't find.

## Install

Requires Python 3.11 or newer.

```
git clone https://github.com/AnushaH22/repopilot-ai.git
cd repopilot-ai
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
repopilot --version
```

Optional extras:

```
python -m pip install fastembed          # real semantic embeddings
ollama pull qwen2.5-coder:3b             # local model for --answer
```

## Try it

```
repopilot embed path\to\repo
repopilot ask path\to\repo "how is the session saved" --no-tests
repopilot ask path\to\repo "how is the session saved" --no-tests --answer
```

### Example: Flask

```
$ repopilot ask flask "how is the session saved"

1. METHOD: SessionInterface.should_set_cookie  (score 0.620)
   File: src/flask/sessions.py  Lines: 233-247
2. CLASS: SessionInterface  (score 0.604)
   File: src/flask/sessions.py  Lines: 100-270
3. METHOD: SessionInterface.save_session  (score 0.565)
   File: src/flask/sessions.py  Lines: 263-270
4. CLASS: SecureCookieSessionInterface  (score 0.544)
   File: src/flask/sessions.py  Lines: 284-385
5. CLASS: SecureCookieSession  (score 0.507)
   File: src/flask/sessions.py  Lines: 57-80
```

```
$ repopilot ask flask "load config from file" --top 3 --no-tests

1. METHOD: Config.from_file  (score 0.644)
   File: src/flask/config.py  Lines: 256-302
2. CLASS: Config  (score 0.558)
   File: src/flask/config.py  Lines: 50-367
3. METHOD: Config.from_pyfile  (score 0.503)
   File: src/flask/config.py  Lines: 187-216
```

## Benchmarks

Measured on the [Flask](https://github.com/pallets/flask/tree/) repository
(83 Python files) on a Windows laptop with Python 3.14.

| Task | Result |
|---|---|
| Analyze | 1,060 functions, 160 classes, 402 methods, 648 imports in about 0.63 s |
| Exact symbol search | about 0.46 s |
| Chunking | 927 chunks (523 functions, 334 methods, 70 classes), 0 files skipped |
| Embedding (`hash`) | 927 chunks in about 0.3 s |

## Known limits

- **`hash` matches words, not meaning.** It can miss code that uses different
  words than the question. Use `--embedder fastembed` for better results.
- **Python only.**
- **`--answer` needs Ollama running.** Without it you get a clear error message
  and the ranked results still work.
- **A small local model can be wrong.** The citation check shows which parts of
  an answer are backed by the retrieved code, but it can't prove the answer is
  correct.

## Development

```
python -m ruff check .
python -m mypy src
python -m pytest
```

The tests never need Ollama, a model download or an internet connection: they
use a fake model and a small local test server.

