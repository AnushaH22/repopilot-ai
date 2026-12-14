## Commands

| Command | What it does |
|---|---|
| `repopilot index <repo>` | Finds all Python files |
| `repopilot analyze <repo>` | Extracts functions, classes, methods, imports |
| `repopilot save <repo>` | Stores the index in SQLite |
| `repopilot search <repo> "<name>" [--exact]` | Finds symbols by name |
| `repopilot deps <repo>` | Maps internal, external, and unresolved imports |

## Benchmark (Flask repository)

- 83 Python files, 1,060 functions, 160 classes, 648 imports
- Analyze: ~0.63 s
- Exact symbol search: ~0.46 s