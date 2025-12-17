"""Dataset runner that uses ChatDev to build software and ChatDev's evaluation metrics.

Usage is similar to `run_mbpp_eval.py`, but it calls ChatDev instead of MetaGPT.
Run inside the chatdev conda environment (e.g., `conda activate chatdev`) and
ensure `OPENAI_API_KEY` is set for ChatDev generation and consistency scoring.
"""

import argparse
import ast
import csv
import inspect
import json
import keyword
import logging
import os
import re
import sys
import traceback
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

RESULT_FIELDS = [
    "task_id",
    "passed",
    "error",
    "runtime_sec",
    "prompt_tokens",
    "completion_tokens",
    "cost_usd",
    "loc",
    "productivity_tokens_per_loc",
    "code_file",
]


def reset_output_files(out_dir: Path) -> None:
    """Remove per-run result files so each run starts clean."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["results.jsonl", "results.csv"]:
        target = out_dir / name
        if target.exists():
            try:
                target.unlink()
            except Exception:
                pass


def alias_missing_functions(ns: dict, tests: list[str]) -> None:
    """Alias expected test function names to the main user function (earliest top-level def)."""
    expected: set[str] = set()
    for stmt in tests or []:
        for name in re.findall(r"\b([a-zA-Z_]\w*)\s*\(", stmt):
            if keyword.iskeyword(name):
                continue
            expected.add(name)

    user_funcs = [
        (name, obj)
        for name, obj in ns.items()
        if inspect.isfunction(obj) and not name.startswith("__") and not name.startswith("_")
    ]
    if not user_funcs:
        # fall back to any user function if all are private
        user_funcs = [
            (name, obj)
            for name, obj in ns.items()
            if inspect.isfunction(obj) and not name.startswith("__")
        ]
    if not user_funcs:
        return

    # pick the earliest-defined function as the main one (co_firstlineno smallest)
    sole_name, sole_fn = min(user_funcs, key=lambda item: getattr(item[1], "__code__", None).co_firstlineno if getattr(item[1], "__code__", None) else 1_000_000_000)
    sig = inspect.signature(sole_fn)
    param_list = list(sig.parameters.values())
    required_params = [
        p
        for p in param_list
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect._empty
    ]

    def _adapter(*args, **kwargs):
        try:
            return sole_fn(*args, **kwargs)
        except TypeError:
            missing = max(0, len(required_params) - len(args) - len([k for k in kwargs if k in sig.parameters]))
            if missing > 0:
                new_args = list(args) + [None] * missing
                return sole_fn(*new_args, **kwargs)
            raise

    for name in expected:
        if name not in ns:
            ns[name] = _adapter


def run_assertions_fraction(code_str: str, setup_code: str, tests: list[str]) -> tuple[float, Optional[str]]:
    """Run MBPP-style assertions and return pass fraction plus first failure detail."""
    if not tests:
        return 0.0, "No tests provided"
    ns: dict = {"__name__": "__main__"}
    try:
        if setup_code:
            exec(setup_code, ns, ns)
        exec(code_str, ns, ns)
        alias_missing_functions(ns, tests)
        passed = 0
        first_error: Optional[str] = None
        for stmt in tests:
            try:
                exec(stmt, ns, ns)
                passed += 1
            except AssertionError as exc:
                tb = traceback.format_exc().strip()
                expected_val = "<unknown>"
                actual_val = "<unknown>"
                try:
                    parsed = ast.parse(stmt)
                    if (
                        len(parsed.body) == 1
                        and isinstance(parsed.body[0], ast.Assert)
                        and isinstance(parsed.body[0].test, ast.Compare)
                        and len(parsed.body[0].test.ops) == 1
                        and isinstance(parsed.body[0].test.ops[0], ast.Eq)
                        and len(parsed.body[0].test.comparators) == 1
                    ):
                        comp = parsed.body[0].test
                        left_expr = compile(ast.Expression(comp.left), "<assert-left>", "eval")
                        right_expr = compile(ast.Expression(comp.comparators[0]), "<assert-right>", "eval")
                        actual_val = eval(left_expr, ns, ns)
                        expected_val = eval(right_expr, ns, ns)
                except Exception:
                    pass
                first_error = (
                    f"AssertionError: expected {expected_val!r}, got {actual_val!r} | "
                    f"failing_test: {stmt} | traceback: {tb}"
                )
                break
            except Exception as exc:  # noqa: BLE001
                tb = traceback.format_exc().strip()
                first_error = f"{exc} | failing_test: {stmt} | traceback: {tb}"
                break
        return passed / len(tests), first_error
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc().strip()
        return 0.0, f"{exc} | traceback: {tb}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ChatDev on tasks and evaluate with chatdev.eval_quality.")
    parser.add_argument("--dataset", default="mbpp.jsonl", help="Path to JSONL dataset with fields like text/task_id.")
    parser.add_argument("--out-dir", default="outputs/chatdev_run", help="Directory for results and generated code.")
    parser.add_argument("--limit", type=int, required=True, help="Number of tasks to process.")
    parser.add_argument("--config", default="Default", help="ChatDev company config name under CompanyConfig/.")
    parser.add_argument("--org", default="DefaultOrganization", help="Organization name for ChatDev outputs.")
    # Model is hardcoded to GPT_5_MINI per request; arg kept for compatibility but ignored.
    parser.add_argument("--model", default="GPT_5_MINI", help="Ignored: model is hardcoded to GPT_5_MINI.")
    parser.add_argument("--project-prefix", default="chatdev_task", help="Prefix for ChatDev project_name.")
    parser.add_argument("--chatdev-root", default="../ChatDev", help="Path to ChatDev repository root.")
    parser.add_argument(
        "--warehouse-root",
        default=None,
        help="Override ChatDev WareHouse root (uses CHATDEV_WAREHOUSE_ROOT env var if provided).",
    )
    parser.add_argument("--skip-consistency", action="store_true", help="Skip embedding-based consistency scoring.")
    parser.add_argument(
        "--code-path",
        default="",
        help="Optional existing code path for ChatDev incremental mode (passed to ChatChain).",
    )
    return parser.parse_args()


def extract_usage_from_log(log_path: Optional[Path]) -> tuple[int, int]:
    """Parse prompt/completion tokens from a ChatDev log if present."""
    if not log_path:
        return 0, 0
    if not log_path.exists():
        return 0, 0
    prompt = 0
    completion = 0
    try:
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines:
            line = line.strip()
            if line.startswith("prompt_tokens:"):
                try:
                    prompt += int(line.split(":", 1)[1].strip())
                except Exception:
                    pass
            elif line.startswith("completion_tokens:"):
                try:
                    completion += int(line.split(":", 1)[1].strip())
                except Exception:
                    pass
    except Exception:
        return 0, 0
    return prompt, completion


def find_log_file(project_dir: Optional[Path], initial_log_path: Optional[Path]) -> Optional[Path]:
    """Return an existing log file path, preferring the initial path then any *.log under the project dir."""
    if initial_log_path and initial_log_path.exists():
        return initial_log_path
    if project_dir and project_dir.exists():
        for cand in project_dir.glob("*.log"):
            return cand
    return initial_log_path if initial_log_path else None


def add_chatdev_to_path(chatdev_root: Path) -> None:
    chatdev_root = chatdev_root.resolve()
    if str(chatdev_root) not in sys.path:
        sys.path.insert(0, str(chatdev_root))


def resolve_config_paths(chatdev_root: Path, company: str) -> tuple[Path, Path, Path]:
    config_dir = chatdev_root / "CompanyConfig" / company
    default_dir = chatdev_root / "CompanyConfig" / "Default"
    config_files = ["ChatChainConfig.json", "PhaseConfig.json", "RoleConfig.json"]
    paths: list[Path] = []
    for cfg in config_files:
        candidate = config_dir / cfg
        paths.append(candidate if candidate.exists() else default_dir / cfg)
    return tuple(paths)


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    records: list[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                records.append(json.loads(text))
    return records


def collect_generated_code(project_path: Path) -> str:
    """Concatenate generated Python files for reporting."""
    parts: list[str] = []
    py_files = sorted(p for p in project_path.rglob("*.py") if p.is_file())
    for pf in py_files:
        if pf.name.startswith("__init__"):
            continue
        parts.append(pf.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def model_from_name(name: str):
    from camel.typing import ModelType

    _ = name  # ignored
    return ModelType.GPT_5_MINI


def generate_with_chatdev(
    *,
    task_text: str,
    project_name: str,
    org_name: str,
    model_type,
    config_paths: tuple[Path, Path, Path],
    code_path: str,
):
    from chatdev.chat_chain import ChatChain

    chain = ChatChain(
        config_path=str(config_paths[0]),
        config_phase_path=str(config_paths[1]),
        config_role_path=str(config_paths[2]),
        task_prompt=task_text,
        project_name=project_name,
        org_name=org_name,
        model_type=model_type,
        code_path=code_path,
    )

    logging.basicConfig(
        filename=chain.log_filepath,
        level=logging.INFO,
        format='[%(asctime)s %(levelname)s] %(message)s',
        datefmt='%Y-%d-%m %H:%M:%S',
        encoding="utf-8",
        force=True,
    )
    start = perf_counter()
    chain.pre_processing()
    chain.make_recruitment()
    chain.execute_chain()
    chain.post_processing()
    runtime = perf_counter() - start
    project_dir = Path(chain.chat_env.env_dict["directory"])
    log_path = Path(chain.log_filepath)
    # log may be moved or missing; best-effort locator will run later
    return project_dir, runtime, log_path


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)

    def _avg(key: str) -> float:
        vals = [r.get(key) for r in results if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    passed_sum = sum(r.get("passed", 0.0) or 0.0 for r in results)
    pass_at_1 = passed_sum / total if total else 0.0

    return {
        "total_tasks": total,
        "passed": passed_sum,
        "pass@1": pass_at_1,
        "avg_runtime_sec": _avg("runtime_sec"),
        "avg_prompt_tokens": _avg("prompt_tokens"),
        "avg_completion_tokens": _avg("completion_tokens"),
        "avg_cost_usd": _avg("cost_usd"),
        "avg_loc": _avg("loc"),
        "productivity_tokens_per_loc": _avg("productivity_tokens_per_loc"),
    }


def write_results(out_dir: Path, results: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_csv = out_dir / "summary.csv"

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # summary CSV (single row)
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(summary.keys()))
        writer.writerow(list(summary.values()))


def append_result(out_dir: Path, result: Dict[str, Any]) -> None:
    """Append a single task result to results.jsonl and results.csv (with header once)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / "results.jsonl"
    with results_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result) + "\n")

    csv_path = out_dir / "results.csv"
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: result.get(k, "") for k in RESULT_FIELDS})


def main():
    args = parse_args()
    if args.limit <= 0:
        raise ValueError("--limit must be a positive integer.")

    out_dir = Path(args.out_dir)
    reset_output_files(out_dir)

    chatdev_root = Path(args.chatdev_root).expanduser().resolve()
    add_chatdev_to_path(chatdev_root)

    from chatdev.statistics import prompt_cost

    warehouse_root = (
        Path(args.warehouse_root).expanduser().resolve()
        if args.warehouse_root
        else (chatdev_root / "WareHouse")
    )
    os.environ.setdefault("CHATDEV_WAREHOUSE_ROOT", str(warehouse_root))
    # Skip manual phase to save tokens unless explicitly allowed
    os.environ.setdefault("CHATDEV_SKIP_MANUAL", "1")

    from chatdev import eval_quality

    config_paths = resolve_config_paths(chatdev_root, args.config)
    model_type = model_from_name(args.model)

    dataset = load_dataset(Path(args.dataset))
    if dataset and "task_id" in dataset[0]:
        dataset = sorted(dataset, key=lambda r: r.get("task_id", 0))
    samples = dataset[: args.limit]

    results: List[Dict[str, Any]] = []
    for sample in samples:
        task_id = sample.get("task_id")
        base_text = sample.get("text") or sample.get("prompt") or ""
        test_setup_code = sample.get("test_setup_code", "")
        test_list = (sample.get("test_list") or []) + (sample.get("challenge_test_list") or [])
        task_text = (
            base_text
            + "\n\nConstraints: produce exactly one Python function that solves the task. "
            + "Do not build GUIs, CLIs, or extra helper files. Output only that single function implementation."
        )
        project_name = f"{args.project_prefix}_{task_id if task_id is not None else len(results)}"

        runtime = 0.0
        metrics = None
        project_dir: Optional[Path] = None
        log_path: Optional[Path] = None
        error: Optional[str] = None
        code_file: Optional[Path] = None
        loc = 0
        code_str = ""

        try:
            project_dir, runtime, log_path = generate_with_chatdev(
                task_text=task_text,
                project_name=project_name,
                org_name=args.org,
                model_type=model_type,
                config_paths=config_paths,
                code_path=args.code_path,
            )

            log_path = find_log_file(project_dir, log_path)

            # Save aggregated code (even if later evaluation fails)
            try:
                code_str = collect_generated_code(project_dir)
                code_out_dir = out_dir / "generated_code"
                code_out_dir.mkdir(parents=True, exist_ok=True)
                code_file = code_out_dir / f"task_{task_id if task_id is not None else len(results)}.py"
                code_file.write_text(code_str, encoding="utf-8")
                loc = len(code_str.splitlines())
            except Exception:
                pass

            metrics = eval_quality.evaluate_project(
                project_dir,
                task_text=task_text,
                include_consistency=not args.skip_consistency,
            )
        except Exception:
            import traceback

            error = traceback.format_exc()

        prompt_tokens, completion_tokens = extract_usage_from_log(log_path)
        cost_usd = prompt_cost("gpt-5-mini", prompt_tokens, completion_tokens)
        productivity = (prompt_tokens + completion_tokens) / max(loc, 1)

        pass_frac = None
        test_error = None
        if test_list:
            pass_frac, test_error = run_assertions_fraction(code_str, test_setup_code, test_list)
        else:
            pass_frac = float(bool(getattr(metrics, "executability", 0.0) >= 1.0)) if metrics else 0.0
        if pass_frac is None:
            pass_frac = 0.0

        result = {
            "task_id": task_id,
            "passed": pass_frac,
            "error": test_error or error or (metrics.exec_info if metrics and hasattr(metrics, "exec_info") else ""),
            "runtime_sec": runtime,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "loc": loc,
            "productivity_tokens_per_loc": productivity,
            "code_file": str(code_file) if code_file else "",
        }
        results.append(result)
        # incremental progress output for long runs
        append_result(out_dir, result)

    summary = summarize(results)
    write_results(out_dir, results, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
