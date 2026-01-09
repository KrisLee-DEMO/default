# Repository Guidelines

## Project Structure & Module Organization
`app.py` is the Streamlit entry point binding the UI to the RAG pipeline. Engine components live in `core/` (`rag_manager.py`, `context_builder.py`, `llm_client.py`) and stay focused on reusable logic with minimal Streamlit coupling. Narrative artifacts reside in `data/` (`raw_chapters/`, `summaries/`, `world_db/`), while authoring references live in `configs/` (`world_setting.md`, `characters.json`). Automation scripts such as `scripts/init_import.py` encapsulate ingestion jobs. Place new assets beside their owning module to preserve the presentation / orchestration / content split.

## Build, Test, and Development Commands
- `python -m venv .venv && source .venv/bin/activate` – create an isolated workspace for dependencies.
- `pip install -r requirements.txt` – install Streamlit, LangChain, ChromaDB, and the LLM adapters.
- `streamlit run app.py` – start the local AI Novel CoPilot UI.
- `python scripts/init_import.py` – import `my_current_draft.txt`, cut chapters, and refresh embeddings.
- `pytest` – execute automated tests (add the `tests/` folder if it is missing).

## Coding Style & Naming Conventions
Use Python 3.10 features, 4-space indentation, and descriptive snake_case names. Keep Streamlit labels concise, push reusable prompts or templates into helper functions, and organize imports as stdlib, third-party, then local modules. Run a formatter (`ruff format` or `black`) before committing, and keep JSON keys lowercase with double quotes to minimize diff noise.

## Testing Guidelines
Write `pytest` suites that stub `LLMClient` and `RAGManager` so tests stay deterministic. Name files `test_<module>.py` and target pure logic such as context assembly, chunking, and summary trimming; heavier workflows can rely on fixtures stored in `tests/fixtures/`. Document (and when possible skip) tests that require networked LLM calls, while aiming for high coverage on pure utilities.

## Commit & Pull Request Guidelines
Git history is not yet available, so default to Conventional Commits (`feat:`, `fix:`, `chore:`) phrased in the imperative mood and capped at 72 characters. Reference relevant issues in the body, and mention any configs or secrets reviewers must set. Pull requests should state motivation, summarize UI/core/data changes, attach test evidence (`pytest`, manual Streamlit run), and flag any data or schema migrations.

## Security & Configuration Tips
Never hard-code API keys; load them from environment variables, Streamlit secrets, or a non-committed `.env`. Sanitize anything stored under `data/` or `configs/` before sharing the repo, and avoid uploading copyrighted manuscripts. When pointing at alternative Gemini/OpenAI endpoints, document the base URL and required environment variables in the PR so reviewers can reproduce the setup quickly.
