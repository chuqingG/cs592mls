# cs592mls

## MetaGPT MBPP Evaluation
- Dataset: `mbpp_sample.jsonl` (JSONL with `text`, `test_list`, etc.). Add more lines to expand coverage.
- Run: `python run_mbpp_eval.py --dataset mbpp_sample.jsonl --out-dir outputs/mbpp_run --model gpt-4o-mini`
- Requirements: set `OPENAI_API_KEY` (or `--api-key`) and optional `OPENAI_API_BASE`/`LLM_MODEL` env vars. The script calls MetaGPT's LLM wrapper, generates code, executes provided tests, and reports pass@1 plus cost/time/token productivity metrics in `outputs/mbpp_run/summary.json` and per-task details in `results.jsonl`.

## ChatDev Evaluation
- Prepare: `conda activate chatdev` and set `OPENAI_API_KEY` (and optionally `OPENAI_API_BASE` or `OPENAI_EMBED_MODEL`).
- Run: `python run_chatdev_eval.py --dataset mbpp_sample.jsonl --out-dir outputs/chatdev_run --limit 2 --model GPT_4O_MINI`
- Behavior: uses ChatDev to generate software for each task and evaluates the result with `chatdev.eval_quality` metrics (completeness, executability, consistency). Results land in `results.jsonl`/`results.csv` with an aggregated `summary.json`.

## AutoGen Evaluation
- Dataset: `mbpp.jsonl` (JSONL with `text`, `test_list`, etc.). The script reads the first 100 tasks by default.
- Prepare: Install `pyautogen` and create `OAI_CONFIG_LIST` JSON file with LLM configuration (e.g., `[{"model": "gpt-4o-mini", "api_key": "...", "base_url": "..."}]`).
- Run: `python benchmark/run_ag2_eval.py` (from the project root). Modify `k` in `main()` to change the number of tasks.
- Behavior: uses AutoGen's group chat with AutoPattern, creating a coder, reviewer, and response_agent. Generates code through multi-agent collaboration, executes provided tests, and reports pass rate plus cost/time/token metrics. Results are saved in `test_results.json` with per-task details, and generated code is saved in `code/task{id}.py`.

## CAMEL Evaluation
- Dataset: `mbpp.jsonl` (JSONL with `text`, `test_list`, etc.). The script reads the first 100 tasks by default.
- Prepare: Install `camel-ai` (`pip install camel-ai`) and create `OAI_CONFIG_LIST` JSON file with LLM configuration (e.g., `[{"model": "gpt-4o-mini", "api_key": "...", "base_url": "..."}]`).
- Run: `python benchmark/run_camel_eval.py` (from the project root). Modify `k` in `main()` to change the number of tasks.
- Behavior: uses CAMEL's RolePlaying framework with Python Developer and Code Reviewer roles. Generates code through role-playing conversation, executes provided tests, and reports pass rate plus cost/time/token metrics. Results are saved in `test_results.json` with per-task details, and generated code is saved in `code/task{id}.py`.