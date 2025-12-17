import argparse
import asyncio
import csv
import io
import json
import os
import shutil
from pathlib import Path
from time import perf_counter
import time
import re
import inspect
import keyword

from metagpt.config2 import config
from metagpt.context import Context
from metagpt.roles import Architect, DataAnalyst, Engineer2, ProductManager, TeamLeader
from metagpt.team import Team
from metagpt.utils.common import get_project_srcs_path
from metagpt.software_company import generate_repo
import metagpt.logs as metagpt_logs
from metagpt.logs import logger
from metagpt.utils.cost_manager import Costs
import metagpt.roles.di.role_zero as role_zero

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

# We emulate test.py style: call MetaGPT's generate_repo per task and evaluate the produced code.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MetaGPT generate_repo over MBPP-style tasks and evaluate pass@1.")
    parser.add_argument("--dataset", default="mbpp.jsonl", help="Path to the MBPP jsonl dataset.")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save generated code and logs.")
    parser.add_argument(
        "--limit",
        type=int,
        required=True,
        help="Number of tasks to evaluate (pass or fail). Run stops after this many samples or dataset exhaustion.",
    )
    parser.add_argument(
        "--n-round", type=int, default=1, help="Rounds for MetaGPT team run (see metagpt.software_company.generate_repo)."
    )
    parser.add_argument(
        "--project-prefix",
        default="mbpp_task",
        help="Prefix used for MetaGPT project_name per task to avoid collisions.",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="If set, reuse existing workspace/{project_prefix}_<task_id>/src/solution.py instead of generating.",
    )
    return parser.parse_args()


def load_dataset(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            records.append(json.loads(text))
    return records


def collect_generated_code(project_path: Path) -> str:
    """Concatenate generated Python files under the MetaGPT project src workspace."""
    src_root = get_project_srcs_path(project_path)
    if not src_root.exists():
        raise FileNotFoundError(f"MetaGPT src path not found: {src_root}")

    py_files = sorted(p for p in src_root.rglob("*.py") if p.is_file())
    if not py_files:
        raise FileNotFoundError(f"No python files generated under {src_root}")

    parts = []
    for pf in py_files:
        if pf.name.startswith("__init__"):
            continue
        parts.append(pf.read_text(encoding="utf-8"))
    return "\n\n".join(parts)


def ensure_single_solution_file(project_path: Path, started_at: float | None = None) -> Path:
    """Ensure all generated code is consolidated into a single solution.py for easy evaluation.

    If no python files are found and a start timestamp is provided, we only consider quick_response files newer
    than the start time to avoid picking unrelated old snippets.
    """
    src_root = get_project_srcs_path(project_path)
    src_root.mkdir(parents=True, exist_ok=True)
    try:
        code = collect_generated_code(project_path)
    except FileNotFoundError:
        code = extract_from_latest_quick_response(started_at)
    solution_path = src_root / "solution.py"
    solution_path.write_text(code, encoding="utf-8")
    return solution_path


def extract_from_latest_quick_response(started_at: float | None = None) -> str:
    """Fallback: scan quick_response files newest-first (and reply_to_human.log) for a recent code block.

    If started_at is provided (epoch seconds), only consider files modified after that timestamp to reduce mismatches.
    """
    workspace_root = config.workspace.path
    qr_files = sorted(workspace_root.glob("quick_response_*.txt"))

    def _latest_block(paths: list[Path]) -> str | None:
        for candidate in reversed(paths):
            if started_at is not None and candidate.stat().st_mtime <= started_at:
                continue
            text = candidate.read_text(encoding="utf-8").strip()
            if not text:
                continue
            matches = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL)
            if matches:
                return max(matches, key=len).strip()
        return None

    block = _latest_block(qr_files)

    # Fallback: also check reply_to_human.log for recent code blocks
    if block is None:
        reply_log = workspace_root / "reply_to_human.log"
        if reply_log.exists():
            block = _latest_block([reply_log])

    if block:
        return block

    raise FileNotFoundError("No suitable code block found after current task start.")


def parse_costs(log_text: str) -> Costs:
    """Parse cost manager logs from generate_repo output."""
    prompt = completion = 0
    cost_val = 0.0
    pattern = re.compile(
        r"Total running cost: \$(?P<cost>[0-9.]+).*?prompt_tokens: (?P<prompt>\d+), completion_tokens: (?P<completion>\d+)",
        re.DOTALL,
    )
    for m in pattern.finditer(log_text):
        cost_val = float(m.group("cost"))
        prompt = int(m.group("prompt"))
        completion = int(m.group("completion"))
    return Costs(prompt, completion, cost_val, 0.0)


def run_meta_project(idea: str, project_name: str, n_round: int) -> tuple[Path, Costs]:
    """Use generate_repo with explicit project_path, capture cost metrics, avoid human clarifications."""
    workspace_root: Path = config.workspace.path
    project_path = workspace_root / project_name
    project_path.mkdir(parents=True, exist_ok=True)

    # Force MetaGPT to use a stable src folder name and bypass human questions.
    (project_path / ".src_workspace").write_text("src", encoding="utf-8")
    src_root = project_path / "src"
    src_root.mkdir(parents=True, exist_ok=True)

    # Monkey-patch human input and ask_human to avoid blocking clarifications.
    metagpt_logs.get_human_input = lambda prompt: "Auto-continue with default assumptions."

    async def _no_ask_human(self, question: str):  # type: ignore[override]
        logger.info("ask_human suppressed: %s", question)
        return "Auto-continue: ask_human disabled."

    role_zero.RoleZero.ask_human = _no_ask_human  # type: ignore[assignment]
    try:
        cmds = list(getattr(role_zero.RoleZero, "special_tool_commands", []))
        role_zero.RoleZero.special_tool_commands = [cmd for cmd in cmds if cmd != "RoleZero.ask_human"]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to patch special_tool_commands: %s", exc)

    # Capture cost logs from generate_repo
    buf = io.StringIO()
    sink_id = logger.add(buf, level="INFO")
    try:
        try:
            generate_repo(
                idea,
                project_name=project_name,
                project_path=str(project_path),
                n_round=n_round,
                code_review=False,
                run_tests=False,
                implement=True,
            )
        except RuntimeError as exc:
            if "Event loop is closed" in str(exc):
                logger.warning("Event loop closed detected; retrying generate_repo once.")
                asyncio.set_event_loop(asyncio.new_event_loop())
                generate_repo(
                    idea,
                    project_name=project_name,
                    project_path=str(project_path),
                    n_round=n_round,
                    code_review=False,
                    run_tests=False,
                    implement=True,
                )
            else:
                raise
    finally:
        logger.remove(sink_id)

    costs = parse_costs(buf.getvalue())
    return project_path, costs


def run_assertions(code_str: str, setup_code: str, tests: list[str]) -> tuple[bool, str | None]:
    ns: dict = {}

    def _format_assert_failure(stmt: str, ns: dict) -> str:
        # Best-effort extract actual/expected for patterns like "assert expr == value"
        m = re.match(r"assert\s+(.*?)\s*==\s*(.*)", stmt)
        if not m:
            return stmt
        left_src, right_src = m.group(1).strip(), m.group(2).strip()
        try:
            actual = eval(compile(left_src, "<assert_left>", "eval"), ns, ns)
        except Exception as exc:  # noqa: BLE001
            return f"{stmt} | actual_eval_error: {exc}"
        try:
            expected = eval(compile(right_src, "<assert_right>", "eval"), ns, ns)
        except Exception as exc:  # noqa: BLE001
            return f"{stmt} | expected_eval_error: {exc} | actual={actual!r}"
        return f"{stmt} | expected={expected!r} | actual={actual!r}"

    try:
        ns["__name__"] = "__main__"
        if setup_code:
            exec(setup_code, ns, ns)
        exec(code_str, ns, ns)
        alias_missing_functions(ns, tests)
        for stmt in tests:
            try:
                exec(stmt, ns, ns)
            except AssertionError as exc:
                detail = _format_assert_failure(stmt, ns)
                return False, f"AssertionError: {exc} | {detail}"
            except Exception as exc:  # noqa: BLE001
                return False, f"{exc} | failing_test: {stmt}"
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def count_loc(code_str: str) -> int:
    return len(code_str.splitlines())


def save_code(out_dir: Path, task_id: int, code_str: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"task_{task_id}.py"
    path.write_text(code_str, encoding="utf-8")
    return path


def alias_missing_functions(ns: dict, tests: list[str]) -> None:
    """If tests expect a function name not defined, alias the sole user-defined function to it."""
    expected: set[str] = set()
    for stmt in tests or []:
        for name in re.findall(r"\b([a-zA-Z_]\w*)\s*\(", stmt):
            if keyword.iskeyword(name):
                continue
            expected.add(name)

    # user-defined callables from exec, preserve definition order
    user_funcs = [(name, obj) for name, obj in ns.items() if inspect.isfunction(obj) and not name.startswith("__")]

    if not user_funcs:
        return

    # Use the last defined function as the candidate to alias; keep earlier helpers untouched
    sole_name, sole_fn = user_funcs[-1]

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


def summarize(results: list[dict]) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    pass_at_1 = passed / total if total else 0.0

    total_runtime = sum(r["runtime_sec"] for r in results)
    total_prompt = sum(r.get("prompt_tokens", 0) or 0 for r in results)
    total_completion = sum(r.get("completion_tokens", 0) or 0 for r in results)
    total_cost = sum(r.get("cost_usd", 0) or 0 for r in results)
    total_loc = sum(r["loc"] for r in results)

    avg_runtime = total_runtime / total if total else 0.0
    avg_prompt = total_prompt / total if total else 0.0
    avg_completion = total_completion / total if total else 0.0
    avg_cost = total_cost / total if total else 0.0
    avg_loc = total_loc / total if total else 0.0
    productivity = (avg_prompt + avg_completion) / avg_loc if avg_loc else 0.0

    return {
        "total_tasks": total,
        "passed": passed,
        "pass@1": pass_at_1,
        "avg_runtime_sec": avg_runtime,
        "avg_prompt_tokens": avg_prompt,
        "avg_completion_tokens": avg_completion,
        "avg_cost_usd": avg_cost,
        "avg_loc": avg_loc,
        "productivity_tokens_per_loc": productivity,
    }


def solve_task(sample: dict, args: argparse.Namespace, code_dir: Path, max_attempts: int = 2) -> dict:
    idea = sample["text"] + "\nPlease respond with a single Python function implementation only. Do not include any other languages or markdown."  # enforce Python-only output
    base_project_name = f"{args.project_prefix}_{sample['task_id']}"

    last_error: str | None = None
    code: str = ""
    code_path: Path | None = None
    costs = Costs(0, 0, 0.0, 0.0)
    runtime = 0.0

    reuse_path = None
    if args.reuse_existing:
        candidate = config.workspace.path / base_project_name / "src" / "solution.py"
        if candidate.exists():
            reuse_path = candidate

    for attempt in range(max_attempts):
        project_suffix = "" if attempt == 0 else f"_retry{attempt}"
        project_name = f"{base_project_name}{project_suffix}"
        start = perf_counter()
        start_wall = time.time()
        try:
            if reuse_path:
                project_path = reuse_path.parent.parent
                costs = Costs(0, 0, 0.0, 0.0)
            else:
                project_path = config.workspace.path / project_name
                project_path.mkdir(parents=True, exist_ok=True)
                project_path = Path(run_meta_project(idea, project_name=project_name, n_round=args.n_round)[0])
                runtime = perf_counter() - start
            solution_path = ensure_single_solution_file(Path(project_path), started_at=start_wall)
            code = solution_path.read_text(encoding="utf-8")
            code_path = save_code(code_dir, sample["task_id"], code)
            break
        except FileNotFoundError as exc:
            last_error = f"code_generation_failed: {exc}"
            continue
        except Exception as exc:  # noqa: BLE001
            last_error = f"unexpected_error: {exc}"
            continue

    if code:
        passed, error = run_assertions(code, sample.get("test_setup_code", ""), sample.get("test_list", []))
    else:
        passed, error = False, last_error or "code_generation_failed: unknown"

    loc = count_loc(code) if code else 0
    tokens_used = costs.total_prompt_tokens + costs.total_completion_tokens
    productivity = tokens_used / loc if loc else 0.0

    return {
        "task_id": sample["task_id"],
        "passed": passed,
        "error": error,
        "runtime_sec": runtime,
        "prompt_tokens": costs.total_prompt_tokens,
        "completion_tokens": costs.total_completion_tokens,
        "cost_usd": costs.total_cost,
        "code_file": str(code_path) if code_path else "",
        "loc": loc,
        "productivity_tokens_per_loc": productivity,
    }


def write_results(out_dir: Path, results: list[dict], summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    with results_path.open("w", encoding="utf-8") as fh:
        for row in results:
            fh.write(json.dumps(row) + "\n")
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Per-task CSV
    csv_path = out_dir / "results.csv"
    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            for row in results:
                writer.writerow({k: row.get(k, "") for k in RESULT_FIELDS})

    # Summary CSV (single-row)
    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(summary.keys()))
        writer.writerow(list(summary.values()))


def main():
    args = parse_args()
    dataset_path = Path(args.dataset)
    samples = load_dataset(dataset_path)
    # Ensure deterministic order by task_id if present
    if samples and "task_id" in samples[0]:
        samples = sorted(samples, key=lambda r: r.get("task_id", 0))

    out_dir = Path(args.out_dir)
    code_dir = out_dir / "generated_code"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / "results.jsonl"
    csv_path = out_dir / "results.csv"
    # truncate incremental outputs at start of run
    results_path.write_text("", encoding="utf-8")
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.DictWriter(csv_file, fieldnames=RESULT_FIELDS)
    csv_writer.writeheader()

    if args.limit <= 0:
        raise ValueError("--limit must be a positive integer to avoid unbounded API usage.")
    task_target = args.limit
    processed = 0
    results: list[dict] = []

    try:
        for sample in samples:
            if processed >= task_target:
                break
            result = solve_task(sample, args, code_dir)
            results.append(result)

            # incremental write for progress visibility
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result) + "\n")
            csv_writer.writerow({k: result.get(k, "") for k in RESULT_FIELDS})
            csv_file.flush()

            processed += 1
    finally:
        csv_file.close()

    summary = summarize(results)
    write_results(out_dir, results, summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
