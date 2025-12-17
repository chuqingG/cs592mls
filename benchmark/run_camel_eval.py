import logging
import json
import re
import time
import ast
import tempfile
import os
from typing import Dict, List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from camel.societies import RolePlaying
    from camel.messages import BaseMessage
    from camel.types import TaskType, ModelType
    CAMEL_AVAILABLE = True
except ImportError as e:
    CAMEL_AVAILABLE = False
    logger.warning(f"camel-ai library not found or import error: {e}. Please install it with: pip install camel-ai")


def load_llm_config(config_path: str = "OAI_CONFIG_LIST"):
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config[0] if isinstance(config, list) else config


llm_config = load_llm_config() if os.path.exists("OAI_CONFIG_LIST") else {}


def print_token_usage(usage_stats: Dict, title: str = "Token Usage Summary"):
    if not usage_stats:
        print("No token usage data available.")
        return {}

    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")

    total_input = usage_stats.get("prompt_tokens", 0)
    total_output = usage_stats.get("completion_tokens", 0)
    total_tokens = usage_stats.get("total_tokens", 0)
    total_cost = usage_stats.get("cost", 0)

    print(f"  Input Tokens:        {total_input:,}")
    print(f"  Output Tokens:       {total_output:,}")
    print(f"  Total Tokens:        {total_tokens:,}")
    print(f"  Cost:                ${total_cost:.6f}")
    print(f"{'='*60}\n")

    return usage_stats


def read_mbpp_data(file_path: str, k: int = 100) -> List[Dict]:
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= k:
                break
            data.append(json.loads(line.strip()))
    return data


def extract_expected_function_name(test_list: List[str], challenge_test_list: List[str]) -> Optional[str]:
    all_tests = test_list + challenge_test_list

    for test_case in all_tests:
        match = re.search(r'assert\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', test_case)
        if match:
            return match.group(1)

    return None


def extract_python_code(text: str) -> Optional[str]:
    if not text:
        return None

    code_patterns = [
        r'```python\s*(.*?)```',
        r'```\s*(.*?)```',
        r'<code>(.*?)</code>',
    ]

    for pattern in code_patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            code = matches[-1].strip()
            if code:
                code = clean_code(code)
                if re.search(r'^\s*def\s+\w+\s*\(', code, re.MULTILINE):
                    return code

    lines = text.split('\n')
    code_lines = []
    in_code = False
    found_function = False
    function_indent = -1
    in_docstring = False
    docstring_quotes = None
    docstring_started = False

    explanation_patterns = [
        r'^Quick tests',
        r'^If you want',
        r'^Example',
        r'^Note[s]?:',
        r'^Usage:',
        r'^To use',
        r'^You can',
        r'^This function',
        r'^Here is',
        r'^For example',
    ]

    for i, line in enumerate(lines):
        stripped = line.strip()

        if stripped.upper() in ['DONE!', 'DONE', 'FINISHED', 'COMPLETE']:
            continue

        # 处理文档字符串
        if not in_docstring:
            # 检查是否是文档字符串的开始
            if '"""' in stripped or "'''" in stripped:
                # 查找三引号的位置
                triple_quotes = '"""' if '"""' in stripped else "'''"
                if stripped.count(triple_quotes) >= 2:
                    # 单行文档字符串
                    in_docstring = False
                    docstring_started = False
                else:
                    # 多行文档字符串开始
                    in_docstring = True
                    docstring_quotes = triple_quotes
                    docstring_started = True
        else:
            # 在文档字符串中，检查是否结束
            if docstring_quotes in stripped:
                in_docstring = False
                docstring_started = False
            # 文档字符串内的内容也要包含（因为它是代码的一部分）
            if in_code:
                code_lines.append(line)
            # 继续处理，不要跳过，以便在文档字符串结束后继续提取函数体
            if not in_docstring:
                # 文档字符串已结束，继续处理这一行（可能是函数体的开始）
                pass
            else:
                continue

        is_explanation = False
        if stripped and not in_docstring:
            for pattern in explanation_patterns:
                if re.match(pattern, stripped, re.IGNORECASE):
                    is_explanation = True
                    break
            if stripped.startswith('- ') and '->' in stripped:
                is_explanation = True
            if re.match(r'^If you (want|need)', stripped, re.IGNORECASE):
                is_explanation = True

        # 只有在找到函数后才检查说明文字，并且要确保已经提取了函数体
        if is_explanation and found_function:
            # 检查是否已经有函数体代码（不仅仅是文档字符串）
            has_actual_code = False
            for prev_line in code_lines:
                prev_stripped = prev_line.strip()
                if prev_stripped and not prev_stripped.startswith('def ') and not prev_stripped.startswith('"""') and not prev_stripped.startswith("'''") and not prev_stripped.startswith('#'):
                    # 检查是否有实际的代码逻辑（不是文档字符串）
                    if '"""' not in prev_line and "'''" not in prev_line:
                        has_actual_code = True
                        break
            if has_actual_code:
                break

        is_code_line = False

        if stripped.startswith('def '):
            is_code_line = True
            found_function = True
            function_indent = len(line) - len(line.lstrip())
            in_code = True
        elif stripped.startswith('import ') or stripped.startswith('from '):
            is_code_line = True
            in_code = True
        elif stripped.startswith('class '):
            is_code_line = True
            in_code = True
        elif stripped.startswith('@'):
            is_code_line = True
            in_code = True
        elif stripped.startswith('#'):
            if in_code:
                is_code_line = True
        elif in_code:
            if found_function and function_indent >= 0:
                line_indent = len(line) - len(line.lstrip())
                # 函数体：缩进大于函数定义，或者是空行，或者是注释
                if line_indent > function_indent or not stripped:
                    is_code_line = True
                # 新的顶级定义（同级或更少缩进）
                elif line_indent == function_indent and (stripped.startswith('def ') or stripped.startswith('class ') or stripped.startswith('@')):
                    is_code_line = True
                # 回到顶级且不是注释，可能是代码结束（但允许别名定义）
                elif line_indent <= function_indent and stripped and not stripped.startswith('#'):
                    # 允许别名定义（如 "function_name = other_function"）
                    if re.match(r'^\w+\s*=\s*\w+', stripped):
                        is_code_line = True
                    else:
                        # 只有在不是函数体内容时才停止
                        # 检查是否是有效的代码行（可能是 return 语句等）
                        if not (stripped.startswith('return ') or 
                                stripped.startswith('if ') or 
                                stripped.startswith('for ') or 
                                stripped.startswith('while ') or
                                stripped.startswith('elif ') or
                                stripped.startswith('else:') or
                                stripped.startswith('try:') or
                                stripped.startswith('except') or
                                stripped.startswith('finally:') or
                                stripped.startswith('with ') or
                                stripped.startswith('raise ') or
                                stripped.startswith('pass') or
                                stripped.startswith('break') or
                                stripped.startswith('continue') or
                                '=' in stripped or
                                stripped.endswith(':') or
                                stripped.startswith('import ') or
                                stripped.startswith('from ')):
                            break
            else:
                if stripped or line.startswith(' ') or line.startswith('\t'):
                    is_code_line = True
        elif not in_code and (re.match(r'^\w+\s*=\s*', stripped) or re.match(r'^\w+\s*=\s*\w+', stripped)):
            is_code_line = True
            in_code = True

        if is_code_line:
            code_lines.append(line)
        elif in_code and not stripped:
            code_lines.append(line)

    if code_lines:
        code = '\n'.join(code_lines)
        code = clean_code(code)
        if re.search(r'^\s*def\s+\w+\s*\(', code, re.MULTILINE):
            return code

    return None


def clean_code(code: str) -> str:
    if not code:
        return code

    lines = code.split('\n')
    cleaned_lines = []

    explanation_indicators = [
        r'^Quick tests',
        r'^If you want',
        r'^Example',
        r'^Note[s]?:',
        r'^Usage:',
        r'^To use',
        r'^You can',
        r'^This function',
        r'^Here is',
        r'^For example',
    ]

    for i, line in enumerate(lines):
        stripped = line.strip()

        if stripped.upper() in ['DONE!', 'DONE', 'FINISHED', 'COMPLETE']:
            continue

        if stripped and stripped.upper().endswith('DONE!'):
            if 'DONE!' in stripped.upper():
                cleaned = re.sub(r'\s*DONE!?\s*$', '', line, flags=re.IGNORECASE)
                if cleaned.strip():
                    cleaned_lines.append(cleaned)
            break

        is_explanation = False

        for pattern in explanation_indicators:
            if re.match(pattern, stripped, re.IGNORECASE):
                is_explanation = True
                break

        if stripped.startswith('- ') and '->' in stripped:
            is_explanation = True

        if re.match(r'^If you (want|need)', stripped, re.IGNORECASE):
            is_explanation = True

        if is_explanation:
            is_valid_code = (
                stripped.startswith('#') or
                re.match(r'^\w+\s*=\s*\w+', stripped) or
                stripped.startswith('"""') or
                stripped.startswith("'''")
            )
            if not is_valid_code:
                break

        cleaned_lines.append(line)

    while cleaned_lines and not cleaned_lines[-1].strip():
        cleaned_lines.pop()

    result = '\n'.join(cleaned_lines).strip()

    lines_result = result.split('\n')
    final_lines = []
    found_explanation = False

    for line in lines_result:
        stripped = line.strip()

        if not found_explanation:
            for pattern in explanation_indicators:
                if re.match(pattern, stripped, re.IGNORECASE):
                    found_explanation = True
                    break
            if stripped.startswith('- ') and '->' in stripped:
                found_explanation = True

        if found_explanation:
            if stripped.startswith('#') or re.match(r'^\w+\s*=\s*\w+', stripped):
                final_lines.append(line)
        else:
            final_lines.append(line)

    return '\n'.join(final_lines).strip()


def fix_function_name(code: str, expected_name: Optional[str]) -> Tuple[str, bool]:
    if not code or not expected_name:
        return code, False

    function_pattern = r'^def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\('
    matches = list(re.finditer(function_pattern, code, re.MULTILINE))

    if not matches:
        return code, False

    first_function_name = matches[0].group(1)

    if first_function_name == expected_name:
        return code, False

    fixed_code = code
    if first_function_name != expected_name:
        alias_pattern = rf'^\s*{re.escape(expected_name)}\s*=\s*{re.escape(first_function_name)}\s*$'
        if not re.search(alias_pattern, fixed_code, re.MULTILINE):
            fixed_code = f"{code}\n\n# Alias for compatibility with test cases\n{expected_name} = {first_function_name}"
            logger.info(f"Added alias: {expected_name} = {first_function_name}")
            return fixed_code, True

    return fixed_code, False


def count_code_lines(code: str) -> Tuple[int, int]:
    if not code:
        return 0, 0

    lines = code.split('\n')
    total_lines = len([line for line in lines if line.strip()])

    non_comment_lines = 0
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            non_comment_lines += 1

    return total_lines, non_comment_lines


def test_code_with_test_cases(code: str, test_list: List[str], challenge_test_list: List[str],
                              test_setup_code: str = "") -> Tuple[int, int, Dict]:
    if not code:
        total_tests = len(test_list) + len(challenge_test_list)
        return 0, total_tests, {"error": "No code extracted"}

    import subprocess
    all_tests = test_list + challenge_test_list

    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        if test_setup_code:
            f.write(test_setup_code + '\n')
        f.write(code + '\n')
        for test_case in all_tests:
            f.write(test_case + '\n')
        temp_file = f.name

    try:
        result = subprocess.run(
            ['python', temp_file],
            capture_output=True,
            text=True,
            timeout=10
        )

        if result.returncode == 0:
            return len(all_tests), len(all_tests), {
                "passed": len(all_tests),
                "failed": 0,
                "error": None,
                "stdout": result.stdout,
                "stderr": result.stderr
            }

        error_msg = result.stderr
        passed = 0
        failed_tests = []

        for test_case in all_tests:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as test_f:
                if test_setup_code:
                    test_f.write(test_setup_code + '\n')
                test_f.write(code + '\n')
                test_f.write(test_case + '\n')
                test_file = test_f.name

            try:
                test_result = subprocess.run(
                    ['python', test_file],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if test_result.returncode == 0:
                    passed += 1
                else:
                    failed_tests.append(test_case)
            except:
                failed_tests.append(test_case)
            finally:
                try:
                    os.unlink(test_file)
                except:
                    pass

        return passed, len(all_tests), {
            "passed": passed,
            "failed": len(all_tests) - passed,
            "error": error_msg,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "failed_tests": failed_tests[:5]
        }

    except subprocess.TimeoutExpired:
        return 0, len(all_tests), {"error": "Test execution timeout"}
    except Exception as e:
        return 0, len(all_tests), {"error": str(e)}
    finally:
        try:
            os.unlink(temp_file)
        except:
            pass


def calculate_cost(input_tokens: int, output_tokens: int, cached_tokens: int, model_name: str = "gpt-4o") -> Tuple[float, float]:
    """
    根据 token 数量和模型类型计算 cost
    
    Returns:
        (cost_including_cached, cost_excluding_cached)
    """
    # OpenAI 模型定价（每 1M tokens，美元）
    # 注意：这些价格可能需要根据实际 API 定价更新
    pricing = {
        "gpt-4o": {"input": 2.50, "output": 10.00},  # $2.50/$10.00 per 1M tokens
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},  # $0.15/$0.60 per 1M tokens
        "gpt-5-mini": {"input": 0.15, "output": 0.60},  # 假设与 gpt-4o-mini 相同
        "gpt-5": {"input": 2.50, "output": 10.00},  # 假设与 gpt-4o 相同
        "gpt-4": {"input": 30.00, "output": 60.00},  # $30/$60 per 1M tokens
        "gpt-4-turbo": {"input": 10.00, "output": 30.00},  # $10/$30 per 1M tokens
    }
    
    # 标准化模型名称
    model_key = model_name.lower()
    if "gpt-5" in model_key:
        if "mini" in model_key:
            model_key = "gpt-5-mini"
        else:
            model_key = "gpt-5"
    elif "gpt-4o" in model_key:
        if "mini" in model_key:
            model_key = "gpt-4o-mini"
        else:
            model_key = "gpt-4o"
    elif "gpt-4" in model_key:
        if "turbo" in model_key:
            model_key = "gpt-4-turbo"
        else:
            model_key = "gpt-4"
    
    # 获取定价，如果不存在则使用默认值（gpt-4o-mini）
    price = pricing.get(model_key, pricing["gpt-4o-mini"])
    
    # 计算 cost（包括缓存的 tokens）
    input_cost = (input_tokens / 1_000_000) * price["input"]
    output_cost = (output_tokens / 1_000_000) * price["output"]
    cached_cost = (cached_tokens / 1_000_000) * price["input"] * 0.25  # 缓存 tokens 通常更便宜（假设 25%）
    
    cost_including_cached = input_cost + output_cost
    cost_excluding_cached = (input_tokens - cached_tokens) / 1_000_000 * price["input"] + output_cost
    
    return cost_including_cached, cost_excluding_cached


def estimate_tokens_with_tiktoken(text: str, model_name: str = "gpt-4o") -> int:
    """使用 tiktoken 估算文本的 token 数量"""
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model(model_name)
        return len(encoding.encode(text))
    except Exception:
        # 如果 tiktoken 不可用或模型不存在，使用简单的估算（约 4 个字符 = 1 token）
        return len(text) // 4


def accumulate_token_usage_from_response(response, token_stats: Dict, model_name: str = "gpt-4o", 
                                        chat_history_for_input: List[str] = None):
    """从响应对象中提取 token 使用情况，如果无法获取则使用 tiktoken 估算"""
    if response is None:
        return
    
    # 方法1: 尝试从响应对象的 info 字典中获取（最准确）
    if hasattr(response, "info") and response.info is not None:
        info = response.info
        usage = info.get("usage") or info.get("token_usage") or {}
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
            completion_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
            total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
            
            if prompt_tokens > 0 or completion_tokens > 0:
                token_stats["input_tokens"] += prompt_tokens
                token_stats["output_tokens"] += completion_tokens
                token_stats["total_tokens"] += total_tokens
                
                prompt_details = usage.get("prompt_tokens_details") or {}
                token_stats["cached_input_tokens"] += prompt_details.get("cached_tokens", 0)
                return  # 成功获取，直接返回
    
    # 方法2: 如果无法从 info 获取，使用 tiktoken 估算
    # 估算输出 token（从响应消息内容）
    if hasattr(response, "msg") and response.msg and hasattr(response.msg, "content"):
        content = response.msg.content
        if content:
            estimated_output_tokens = estimate_tokens_with_tiktoken(content, model_name)
            token_stats["output_tokens"] += estimated_output_tokens
            token_stats["total_tokens"] += estimated_output_tokens
            
            # 估算输入 token（从历史消息）
            if chat_history_for_input:
                # 估算所有历史消息的 token 数
                history_text = "\n".join([msg for msg in chat_history_for_input if msg])
                estimated_input_tokens = estimate_tokens_with_tiktoken(history_text, model_name)
                # 添加系统消息的估算（约 50 tokens）
                estimated_input_tokens += 50
                token_stats["input_tokens"] += estimated_input_tokens
                token_stats["total_tokens"] += estimated_input_tokens
            else:
                # 如果没有历史消息，只估算当前响应的输入（假设是任务提示）
                estimated_input_tokens = 100  # 默认估算
                token_stats["input_tokens"] += estimated_input_tokens
                token_stats["total_tokens"] += estimated_input_tokens
            
            logger.debug(f"Estimated tokens - Input: {estimated_input_tokens}, Output: {estimated_output_tokens}")


def run_single_test(task_data: Dict, task_id: int) -> Dict:
    text = task_data.get("text", "")
    test_list = task_data.get("test_list", [])
    challenge_test_list = task_data.get("challenge_test_list", [])
    test_setup_code = task_data.get("test_setup_code", "")

    logger.info(f"Processing task {task_id}: {text[:50]}...")

    if not CAMEL_AVAILABLE:
        raise ImportError("camel-ai library is not available. Please install it with: pip install camel-ai")

    api_key = llm_config.get("api_key", "")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    base_url = llm_config.get("base_url", "")
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url

    model_type = None
    model_name = llm_config.get("model", "gpt-5-mini")

    try:
        model_name_upper = model_name.upper().replace("-", "_")
        if hasattr(ModelType, model_name_upper):
            model_type = getattr(ModelType, model_name_upper)
        elif "gpt-5" in model_name.lower() or "gpt5" in model_name.lower():
            if "mini" in model_name.lower():
                model_type = ModelType.GPT_5_MINI if hasattr(ModelType, 'GPT_5_MINI') else ModelType.GPT_4O
            else:
                model_type = ModelType.GPT_5 if hasattr(ModelType, 'GPT_5') else ModelType.GPT_4O
        else:
            model_type = ModelType.GPT_4O if hasattr(ModelType, 'GPT_4O') else ModelType.GPT_4
    except Exception as e:
        logger.warning(f"Failed to resolve model type for {model_name}: {e}, using default")
        model_type = ModelType.GPT_4O if hasattr(ModelType, 'GPT_4O') else ModelType.GPT_4

    start_time = time.time()

    try:
        task_prompt = f"Write a Python function based on this requirement: {text}. When satisfied, output DONE!"

        role_playing = RolePlaying(
            assistant_role_name="Python Developer",
            user_role_name="Code Reviewer",
            assistant_agent_kwargs={
                "model": model_type,
            },
            user_agent_kwargs={
                "model": model_type,
            },
            task_prompt=task_prompt,
            with_task_specify=False,
            task_type=TaskType.CODE if hasattr(TaskType, 'CODE') else None,
        )

        chat_history = []
        response_history = []
        max_rounds = 5
        actual_rounds = 0

        token_stats = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "total_tokens": 0,
            "cost_including_cached": 0.0,
            "cost_excluding_cached": 0.0,
        }

        input_msg = role_playing.init_chat()

        logger.info(f"Task {task_id}: Starting conversation (max_rounds={max_rounds})")

        for round_num in range(max_rounds):
            actual_rounds = round_num + 1
            logger.info(f"Task {task_id}: Round {actual_rounds}/{max_rounds}")

            assistant_response, user_response = role_playing.step(input_msg)

            response_history.append({
                "assistant": assistant_response,
                "user": user_response,
            })

            # 收集当前轮次之前的所有消息内容用于估算输入 token
            previous_messages = []
            for prev_entry in chat_history:
                previous_messages.append(prev_entry.get("assistant", ""))
                previous_messages.append(prev_entry.get("user", ""))
            
            # 添加当前输入消息
            if input_msg and hasattr(input_msg, 'content'):
                previous_messages.append(input_msg.content)
            
            # 累积 token 使用情况
            accumulate_token_usage_from_response(
                assistant_response, token_stats, model_name, previous_messages
            )
            accumulate_token_usage_from_response(
                user_response, token_stats, model_name, previous_messages + [
                    assistant_response.msg.content if hasattr(assistant_response, 'msg') and assistant_response.msg else ""
                ]
            )

            if assistant_response.terminated or user_response.terminated:
                logger.info(f"Task {task_id}: Conversation terminated at round {actual_rounds}")
                break

            assistant_content = assistant_response.msg.content if hasattr(assistant_response, 'msg') and assistant_response.msg else str(assistant_response)
            user_content = user_response.msg.content if hasattr(user_response, 'msg') and user_response.msg else str(user_response)

            chat_history.append({
                "assistant": assistant_content,
                "user": user_content,
            })

            logger.debug(f"Task {task_id}: Round {actual_rounds} - Assistant message length: {len(assistant_content)}")

            if "DONE!" in assistant_content.upper() or "CAMEL_TASK_DONE" in user_content:
                logger.info(f"Task {task_id}: Task completed at round {actual_rounds}")
                break

            input_msg = assistant_response.msg

        logger.info(f"Task {task_id}: Conversation ended after {actual_rounds} rounds")

        end_time = time.time()
        running_time = end_time - start_time

        assistant_messages = []
        for entry in chat_history:
            assistant_messages.append(entry["assistant"])

        generated_code = None
        for idx, msg_text in enumerate(reversed(assistant_messages)):
            code = extract_python_code(msg_text)
            if code:
                if re.search(r'^\s*def\s+\w+\s*\([^)]*\)\s*:', code, re.MULTILINE):
                    lines = code.split('\n')
                    has_body = False
                    in_docstring = False
                    docstring_quotes = None

                    for line in lines:
                        stripped = line.strip()

                        if not in_docstring:
                            if stripped.startswith('"""') or stripped.startswith("'''"):
                                docstring_quotes = stripped[:3]
                                in_docstring = True
                                if stripped.endswith(docstring_quotes) and len(stripped) > 3:
                                    in_docstring = False
                        else:
                            if docstring_quotes in stripped:
                                in_docstring = False
                            continue

                        if not stripped or stripped.startswith('#'):
                            continue

                        if 'def ' in stripped and ':' in stripped:
                            continue

                        if stripped and not stripped.startswith('#'):
                            has_body = True
                            break

                    if has_body:
                        generated_code = code
                        round_msg_num = len(assistant_messages) - idx
                        logger.info(f"Task {task_id}: Extracted code from assistant's message (round {round_msg_num})")
                        break

        if not generated_code and assistant_messages:
            combined_text = '\n'.join(assistant_messages)
            generated_code = extract_python_code(combined_text)
            if generated_code and re.search(r'^\s*def\s+\w+\s*\([^)]*\)\s*:', generated_code, re.MULTILINE):
                logger.info(f"Task {task_id}: Extracted code from combined assistant messages")

        if not generated_code:
            logger.warning(f"Task {task_id}: Failed to extract valid Python code from assistant messages")
            logger.debug(f"Task {task_id}: Assistant messages preview: {[msg[:100] for msg in assistant_messages[-2:]]}")

        expected_function_name = extract_expected_function_name(test_list, challenge_test_list)

        if generated_code and expected_function_name:
            generated_code, name_fixed = fix_function_name(generated_code, expected_function_name)
            if name_fixed:
                logger.info(f"Task {task_id}: Fixed function name to match expected '{expected_function_name}'")

        if generated_code:
            code_dir = "code"
            os.makedirs(code_dir, exist_ok=True)
            code_file = os.path.join(code_dir, f"task{task_id}.py")
            with open(code_file, 'w', encoding='utf-8') as f:
                f.write(generated_code)
            logger.info(f"Task {task_id}: Code saved to {code_file}")

        total_lines, non_comment_lines = count_code_lines(generated_code) if generated_code else (0, 0)

        passed, total, test_details = test_code_with_test_cases(
            generated_code, test_list, challenge_test_list, test_setup_code
        )
        pass_rate = passed / total if total > 0 else 0.0

        # 计算 cost
        if token_stats["input_tokens"] > 0 or token_stats["output_tokens"] > 0:
            cost_including, cost_excluding = calculate_cost(
                token_stats["input_tokens"],
                token_stats["output_tokens"],
                token_stats["cached_input_tokens"],
                model_name
            )
            token_stats["cost_including_cached"] = cost_including
            token_stats["cost_excluding_cached"] = cost_excluding
            
            logger.info(
                f"Task {task_id}: Token usage - "
                f"Input: {token_stats['input_tokens']}, "
                f"Output: {token_stats['output_tokens']}, "
                f"Total: {token_stats['total_tokens']}, "
                f"Cached Input: {token_stats['cached_input_tokens']}, "
                f"Cost: ${cost_including:.6f}"
            )
        else:
            logger.warning(f"Task {task_id}: Could not extract token usage from responses")

        result = {
            "task_id": task_id,
            "text": text,
            "running_time": running_time,
            "token_usage": token_stats,
            "code": generated_code,
            "total_lines": total_lines,
            "non_comment_lines": non_comment_lines,
            "tests_passed": passed,
            "tests_total": total,
            "pass_rate": pass_rate,
            "test_details": test_details,
        }

        logger.info(f"Task {task_id} completed: Pass rate = {pass_rate:.2%}, Time = {running_time:.2f}s")

        return result

    except Exception as e:
        end_time = time.time()
        running_time = end_time - start_time
        logger.error(f"Task {task_id} failed with error: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {
            "task_id": task_id,
            "text": text,
            "running_time": running_time,
            "error": str(e),
            "tests_passed": 0,
            "tests_total": len(test_list) + len(challenge_test_list),
            "pass_rate": 0.0,
        }


def main():
    k = 100
    mbpp_file = "mbpp.jsonl"

    logger.info(f"Reading first {k} tasks from {mbpp_file}...")
    tasks = read_mbpp_data(mbpp_file, k)
    logger.info(f"Loaded {len(tasks)} tasks")

    results = []
    total_start_time = time.time()

    for i, task_data in enumerate(tasks, 1):
        result = run_single_test(task_data, task_data.get("task_id", i))
        results.append(result)

        if i % 10 == 0:
            logger.info(f"Progress: {i}/{len(tasks)} tasks completed")

    total_end_time = time.time()
    total_running_time = total_end_time - total_start_time

    total_tests_passed = sum(r.get("tests_passed", 0) for r in results)
    total_tests = sum(r.get("tests_total", 0) for r in results)
    overall_pass_rate = total_tests_passed / total_tests if total_tests > 0 else 0.0

    total_input_tokens = sum(r.get("token_usage", {}).get("input_tokens", 0) for r in results)
    total_output_tokens = sum(r.get("token_usage", {}).get("output_tokens", 0) for r in results)
    total_cached_input_tokens = sum(r.get("token_usage", {}).get("cached_input_tokens", 0) for r in results)
    total_all_tokens = sum(r.get("token_usage", {}).get("total_tokens", 0) for r in results)
    total_cost_including_cached = sum(r.get("token_usage", {}).get("cost_including_cached", 0) for r in results)
    total_cost_excluding_cached = sum(r.get("token_usage", {}).get("cost_excluding_cached", 0) for r in results)

    total_code_lines = sum(r.get("total_lines", 0) for r in results)
    total_non_comment_lines = sum(r.get("non_comment_lines", 0) for r in results)

    print("\n" + "="*80)
    print("FINAL SUMMARY REPORT")
    print("="*80)
    print(f"\nTotal Tasks Processed: {len(results)}")
    print(f"Total Running Time: {total_running_time:.2f} seconds ({total_running_time/60:.2f} minutes)")
    print(f"\nTest Results:")
    print(f"  Total Tests: {total_tests}")
    print(f"  Passed Tests: {total_tests_passed}")
    print(f"  Overall Pass Rate: {overall_pass_rate:.2%}")
    print(f"\nToken Usage:")
    print(f"  Input Tokens (total):        {total_input_tokens:,}")
    print(f"  Cached Input Tokens:         {total_cached_input_tokens:,}")
    print(f"  Output Tokens:               {total_output_tokens:,}")
    print(f"  Total Tokens:                 {total_all_tokens:,}")
    print(f"\nCost:")
    print(f"  Cost (including cached):     ${total_cost_including_cached:.6f}")
    if total_cost_excluding_cached != total_cost_including_cached:
        print(f"  Cost (excluding cached):     ${total_cost_excluding_cached:.6f}")
    print(f"\nCode Statistics:")
    print(f"  Total Lines of Code:         {total_code_lines:,}")
    print(f"  Lines (excluding comments):  {total_non_comment_lines:,}")
    print("="*80)

    output_file = "test_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            "summary": {
                "total_tasks": len(results),
                "total_running_time": total_running_time,
                "total_tests": total_tests,
                "total_tests_passed": total_tests_passed,
                "overall_pass_rate": overall_pass_rate,
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "total_cached_input_tokens": total_cached_input_tokens,
                "total_tokens": total_all_tokens,
                "total_cost_including_cached": total_cost_including_cached,
                "total_cost_excluding_cached": total_cost_excluding_cached,
                "total_code_lines": total_code_lines,
                "total_non_comment_lines": total_non_comment_lines,
            },
            "results": results
        }, f, indent=2, ensure_ascii=False)

    logger.info(f"Detailed results saved to {output_file}")


if __name__ == "__main__":
    main()
