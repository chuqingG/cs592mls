# cs592mls

## MetaGPT MBPP Evaluation
- Dataset: `mbpp_sample.jsonl` (JSONL with `text`, `test_list`, etc.). Add more lines to expand coverage.
- Run: `python run_mbpp_eval.py --dataset mbpp_sample.jsonl --out-dir outputs/mbpp_run --model gpt-4o-mini`
- Requirements: set `OPENAI_API_KEY` (or `--api-key`) and optional `OPENAI_API_BASE`/`LLM_MODEL` env vars. The script calls MetaGPT's LLM wrapper, generates code, executes provided tests, and reports pass@1 plus cost/time/token productivity metrics in `outputs/mbpp_run/summary.json` and per-task details in `results.jsonl`.

## ChatDev Evaluation
- Prepare: `conda activate chatdev` and set `OPENAI_API_KEY` (and optionally `OPENAI_API_BASE` or `OPENAI_EMBED_MODEL`).
- Run: `python run_chatdev_eval.py --dataset mbpp_sample.jsonl --out-dir outputs/chatdev_run --limit 2 --model GPT_4O_MINI`
- Behavior: uses ChatDev to generate software for each task and evaluates the result with `chatdev.eval_quality` metrics (completeness, executability, consistency). Results land in `results.jsonl`/`results.csv` with an aggregated `summary.json`.