# Repository Guidelines

## Project Structure & Module Organization
AI Novel CoPilot is a Streamlit app rooted in `app.py`, which wires sidebar controls to the retrieval-augmented generation pipeline. Shared logic lives in `core/` (`rag_manager.py`, `context_builder.py`, `llm_client.py`, `outline_manager.py`, `state_manager.py`); keep any new engines there so they remain reusable outside the UI. Authoring references (`configs/world_setting.md`, `configs/characters.json`) and narrative artifacts (`data/raw_chapters`, `data/summaries`, `data/world_db`) stay isolated to keep diffs readable. Automation tasks belong in `scripts/` (`init_import.py` ingests `my_current_draft.txt` into chapters, summaries, and embeddings). Large manuscripts should remain outside git or under `data/.gitignore`.

## Build, Test, and Development Commands
- `python -m venv .venv && source .venv/bin/activate` – provision a Python 3.10+ interpreter per project.
- `pip install -r requirements.txt` – install Streamlit, LangChain, Chroma, and Gemini/OpenAI adapters.
- `streamlit run app.py` – launch the local UI at `http://localhost:8501`; ensure the v2rayN proxy matches the hard-coded `http://127.0.0.1:1087` or update `PROXY_URL` first.
- `python scripts/init_import.py` – split `my_current_draft.txt` into `data/raw_chapters/chap_*.md`, generate summaries, and refresh the vector store.
- `pytest` – execute automated tests once a `tests/` tree exists; favor deterministic modules over live LLM calls.

## Coding Style & Naming Conventions
Use 4-space indentation, type hints, and snake_case for Python symbols. Keep Streamlit widgets declarative, move reusable text/prompt logic into `core/`, and order imports as stdlib → third-party → local. JSON configs should stay pretty-printed with double quotes. Run `ruff check .` or `black .` before committing and maintain one H1 heading per generated chapter Markdown so ingestion tools remain stable.

## Testing Guidelines
Start with pure logic: mock `LLMClient`/`RAGManager` when validating context assembly, chunking, or summary trimming to avoid hitting paid APIs. Name files `tests/test_<module>.py`, share fixtures under `tests/fixtures/`, and aim for >80% coverage on deterministic helpers. Document any manual smoke tests (e.g., Streamlit UI walkthrough) inside the PR when automation is not yet available.

## Commit & Pull Request Guidelines
Current history uses short imperative messages (`Remove hardcoded API keys…`, `Initial commit - …`). Keep the same tone, cap subjects at 72 characters, and reference issue IDs or config changes in the body. Pull requests should summarize UI/core/data impacts, link relevant issues, attach screenshots for UI work, and include evidence of tests or manual runs. Flag migrations that touch `configs/` or `data/` so reviewers can prep their environment.

## Security & Configuration Tips
Never commit API keys; prefer Streamlit secrets or environment variables (`export GOOGLE_API_KEY=…`). Scrub or encrypt manuscripts before pushing `data/`. If you alter proxy behavior, document the required host/port so other agents can reach Gemini/OpenAI endpoints without re-running ingestion.
