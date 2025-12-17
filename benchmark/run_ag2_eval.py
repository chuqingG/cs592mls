import logging
import json
import re
import time
import ast
import tempfile
import os
from typing import Dict, List, Tuple, Optional
from autogen import ConversableAgent, LLMConfig, gather_usage_summary
from autogen.agentchat import run_group_chat
from autogen.agentchat.group.patterns import AutoPattern

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

llm_config = LLMConfig.from_json(path="OAI_CONFIG_LIST")


def print_token_usage(agents: list, title: str = "Token Usage Summary"):
    """
    显示所有 agents 的 token 使用情况
    
    Args:
        agents: 包含所有 ConversableAgent 的列表
        title: 显示标题
    """
    usage_summary = gather_usage_summary(agents)
    
    total_usage = usage_summary.get("usage_including_cached_inference", {})
    actual_usage = usage_summary.get("usage_excluding_cached_inference", {})
    
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    
    # 处理所有模型
    all_models = set()
    if total_usage:
        all_models.update(k for k in total_usage.keys() if k != "total_cost")
    if actual_usage:
        all_models.update(k for k in actual_usage.keys() if k != "total_cost")
    
    if not all_models:
        print("No token usage data available.")
        return {}
    
    result = {}
    for model in sorted(all_models):
        print(f"\nModel: {model}")
        print("-" * 60)
        
        # 从 total_usage 获取数据（包括缓存）
        total_model_data = total_usage.get(model, {})
        actual_model_data = actual_usage.get(model, {})
        
        # Input tokens (prompt_tokens)
        total_input = total_model_data.get("prompt_tokens", 0)
        actual_input = actual_model_data.get("prompt_tokens", 0)
        
        # Cached input tokens (差值)
        cached_input = total_input - actual_input
        
        # Output tokens (completion_tokens)
        total_output = total_model_data.get("completion_tokens", 0)
        actual_output = actual_model_data.get("completion_tokens", 0)
        
        # Total tokens
        total_tokens = total_model_data.get("total_tokens", 0)
        
        # Cost
        total_cost = total_model_data.get("cost", 0)
        actual_cost = actual_model_data.get("cost", 0)
        
        print(f"  Input Tokens (total):        {total_input:,}")
        print(f"  Input Tokens (non-cached):   {actual_input:,}")
        print(f"  Cached Input Tokens:         {cached_input:,}")
        print(f"  Output Tokens:               {total_output:,}")
        print(f"  Total Tokens:                {total_tokens:,}")
        print(f"  Cost (including cached):     ${total_cost:.6f}")
        if actual_cost != total_cost:
            print(f"  Cost (excluding cached):     ${actual_cost:.6f}")
        
        result[model] = {
            "input_tokens_total": total_input,
            "input_tokens_non_cached": actual_input,
            "cached_input_tokens": cached_input,
            "output_tokens": total_output,
            "total_tokens": total_tokens,
            "cost_including_cached": total_cost,
            "cost_excluding_cached": actual_cost,
        }
    
    # 总成本
    total_cost_all = total_usage.get("total_cost", 0)
    actual_cost_all = actual_usage.get("total_cost", 0)
    print(f"\n{'='*60}")
    print(f"Total Cost (including cached):     ${total_cost_all:.6f}")
    if actual_cost_all != total_cost_all:
        print(f"Total Cost (excluding cached):     ${actual_cost_all:.6f}")
    print(f"{'='*60}\n")

    result["total_cost_including_cached"] = total_cost_all
    result["total_cost_excluding_cached"] = actual_cost_all
    return result


def read_mbpp_data(file_path: str, k: int = 100) -> List[Dict]:
    """
    从 JSONL 文件读取前 k 条数据
    
    Args:
        file_path: JSONL 文件路径
        k: 读取的数据条数
    
    Returns:
        包含所有数据的列表
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= k:
                break
            data.append(json.loads(line.strip()))
    return data


def extract_expected_function_name(test_list: List[str], challenge_test_list: List[str]) -> Optional[str]:
    """
    从测试用例中提取期望的函数名
    
    Args:
        test_list: 普通测试用例列表
        challenge_test_list: 挑战测试用例列表
    
    Returns:
        期望的函数名，如果无法提取返回 None
    """
    all_tests = test_list + challenge_test_list
    
    for test_case in all_tests:
        # 尝试匹配 assert function_name(...) 的模式
        # 匹配 assert function_name( 或 assert function_name ( 的情况
        match = re.search(r'assert\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', test_case)
        if match:
            return match.group(1)
    
    return None


def extract_python_code(text: str) -> Optional[str]:
    """
    从文本中提取 Python 代码，并清理终止消息
    
    Args:
        text: 包含代码的文本
    
    Returns:
        提取的 Python 代码，如果提取失败返回 None
    """
    # 尝试提取代码块
    code_patterns = [
        r'```python\s*(.*?)```',
        r'```\s*(.*?)```',
        r'<code>(.*?)</code>',
    ]
    
    for pattern in code_patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            code = matches[-1].strip()  # 取最后一个匹配的代码块
            if code:
                # 清理终止消息
                code = clean_code(code)
                return code
    
    # 如果没有找到代码块，尝试提取函数定义
    lines = text.split('\n')
    code_lines = []
    in_code = False
    found_function = False
    
    # 说明文字的标识符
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
        
        # 跳过终止消息
        if stripped.upper() in ['DONE!', 'DONE', 'FINISHED', 'COMPLETE']:
            continue
        
        # 检测说明文字的开始
        is_explanation = False
        if stripped:
            for pattern in explanation_patterns:
                if re.match(pattern, stripped, re.IGNORECASE):
                    is_explanation = True
                    break
            
            # 检测列表项格式的说明（如 "- largest_numbers([], 1) -> []"）
            if stripped.startswith('- ') and '->' in stripped:
                is_explanation = True
            
            # 检测问题格式的说明（如 "If you want, I can:"）
            if re.match(r'^If you (want|need)', stripped, re.IGNORECASE):
                is_explanation = True
        
        # 如果检测到说明文字，停止提取
        if is_explanation and found_function:
            break
        
        # 检测是否是 Python 代码行
        is_code_line = (
            stripped.startswith('def ') or 
            stripped.startswith('import ') or 
            stripped.startswith('from ') or
            stripped.startswith('class ') or
            stripped.startswith('#') or  # 注释
            stripped.startswith('@') or  # 装饰器
            (in_code and (stripped or line.startswith(' ') or line.startswith('\t'))) or
            re.match(r'^\w+\s*=\s*', stripped) or  # 变量赋值
            re.match(r'^\w+\s*=\s*\w+', stripped)  # 别名定义
        )
        
        if is_code_line:
            code_lines.append(line)
            in_code = True
            if stripped.startswith('def '):
                found_function = True
        elif in_code and not stripped:
            # 空行，可能是代码的一部分
            code_lines.append(line)
        elif in_code and stripped.startswith('#'):
            # 注释行
            code_lines.append(line)
    
    if code_lines:
        code = '\n'.join(code_lines)
        # 清理终止消息和说明文字
        code = clean_code(code)
        return code
    
    return None


def clean_code(code: str) -> str:
    """
    清理代码中的终止消息和其他非代码内容
    
    Args:
        code: 原始代码字符串
    
    Returns:
        清理后的代码字符串
    """
    if not code:
        return code
    
    lines = code.split('\n')
    cleaned_lines = []
    
    # 标识符：用于检测说明文字的开始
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
        
        # 跳过终止消息
        if stripped.upper() in ['DONE!', 'DONE', 'FINISHED', 'COMPLETE']:
            continue
        
        # 如果遇到单独的终止消息行，停止添加
        if stripped and stripped.upper().endswith('DONE!'):
            if 'DONE!' in stripped.upper():
                cleaned = re.sub(r'\s*DONE!?\s*$', '', line, flags=re.IGNORECASE)
                if cleaned.strip():
                    cleaned_lines.append(cleaned)
            break
        
        # 检测说明文字的开始
        is_explanation = False
        
        # 检查各种说明文字模式
        for pattern in explanation_indicators:
            if re.match(pattern, stripped, re.IGNORECASE):
                is_explanation = True
                break
        
        # 检查列表项格式的说明（如 "- largest_numbers([], 1) -> []"）
        if stripped.startswith('- ') and '->' in stripped:
            is_explanation = True
        
        # 检查问题格式的说明（如 "If you want, I can:"）
        if re.match(r'^If you (want|need)', stripped, re.IGNORECASE):
            is_explanation = True
        
        # 如果检测到说明文字，停止添加后续内容
        # 但保留有效的 Python 代码（如注释和别名定义）
        if is_explanation:
            # 检查是否是有效的 Python 代码（注释或别名定义）
            is_valid_code = (
                stripped.startswith('#') or 
                re.match(r'^\w+\s*=\s*\w+', stripped) or  # 别名定义
                stripped.startswith('"""') or 
                stripped.startswith("'''")
            )
            if not is_valid_code:
                # 不是有效的代码，是说明文字，停止添加
                break
        
        cleaned_lines.append(line)
    
    # 移除末尾的空行和说明性注释
    while cleaned_lines and not cleaned_lines[-1].strip():
        cleaned_lines.pop()
    
    # 移除末尾的说明性内容
    result = '\n'.join(cleaned_lines).strip()
    
    # 最后检查：如果代码末尾有说明文字模式，移除它们
    lines_result = result.split('\n')
    final_lines = []
    found_explanation = False
    
    for line in lines_result:
        stripped = line.strip()
        
        # 检测说明文字的开始
        if not found_explanation:
            for pattern in explanation_indicators:
                if re.match(pattern, stripped, re.IGNORECASE):
                    found_explanation = True
                    break
            
            # 检测列表项格式
            if stripped.startswith('- ') and '->' in stripped:
                found_explanation = True
        
        if found_explanation:
            # 只保留有效的 Python 代码（如别名定义）
            if stripped.startswith('#') or re.match(r'^\w+\s*=\s*\w+', stripped):
                final_lines.append(line)
            # 否则跳过说明文字
        else:
            final_lines.append(line)
    
    return '\n'.join(final_lines).strip()


def fix_function_name(code: str, expected_name: Optional[str]) -> Tuple[str, bool]:
    """
    修复代码中的函数名，使其匹配期望的函数名
    
    Args:
        code: 原始代码
        expected_name: 期望的函数名
    
    Returns:
        (修复后的代码, 是否进行了修复)
    """
    if not code or not expected_name:
        return code, False
    
    # 查找代码中定义的所有函数
    function_pattern = r'^def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\('
    matches = list(re.finditer(function_pattern, code, re.MULTILINE))
    
    if not matches:
        return code, False
    
    # 获取第一个定义的函数名（通常是主函数）
    first_function_name = matches[0].group(1)
    
    # 如果函数名已经匹配，不需要修复
    if first_function_name == expected_name:
        return code, False
    
    # 如果函数名不匹配，添加一个别名
    # 在代码末尾添加：expected_name = first_function_name
    fixed_code = code
    if first_function_name != expected_name:
        # 检查是否已经有别名
        alias_pattern = rf'^\s*{re.escape(expected_name)}\s*=\s*{re.escape(first_function_name)}\s*$'
        if not re.search(alias_pattern, fixed_code, re.MULTILINE):
            # 添加别名
            fixed_code = f"{code}\n\n# Alias for compatibility with test cases\n{expected_name} = {first_function_name}"
            logger.info(f"Added alias: {expected_name} = {first_function_name}")
            return fixed_code, True
    
    return fixed_code, False


def count_code_lines(code: str) -> Tuple[int, int]:
    """
    统计代码行数
    
    Args:
        code: Python 代码字符串
    
    Returns:
        (总行数, 排除注释后的行数)
    """
    if not code:
        return 0, 0
    
    lines = code.split('\n')
    total_lines = len([line for line in lines if line.strip()])
    
    # 排除注释和空行
    non_comment_lines = 0
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            non_comment_lines += 1
    
    return total_lines, non_comment_lines


def test_code_with_test_cases(code: str, test_list: List[str], challenge_test_list: List[str], 
                              test_setup_code: str = "") -> Tuple[int, int, Dict]:
    """
    使用测试用例验证代码
    
    Args:
        code: 要测试的 Python 代码
        test_list: 普通测试用例列表
        challenge_test_list: 挑战测试用例列表
        test_setup_code: 测试设置代码
    
    Returns:
        (通过的测试数, 总测试数, 详细结果)
    """
    if not code:
        total_tests = len(test_list) + len(challenge_test_list)
        return 0, total_tests, {"error": "No code extracted"}
    
    import subprocess
    all_tests = test_list + challenge_test_list
    
    # 首先尝试一起运行所有测试
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        # 写入测试设置代码
        if test_setup_code:
            f.write(test_setup_code + '\n')
        
        # 写入生成的代码
        f.write(code + '\n')
        
        # 写入测试用例
        for test_case in all_tests:
            f.write(test_case + '\n')
        
        temp_file = f.name
    
    try:
        # 执行测试
        result = subprocess.run(
            ['python', temp_file],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        # 如果所有测试都通过
        if result.returncode == 0:
            return len(all_tests), len(all_tests), {
                "passed": len(all_tests),
                "failed": 0,
                "error": None,
                "stdout": result.stdout,
                "stderr": result.stderr
            }
        
        # 如果有测试失败，尝试单独运行每个测试用例来统计通过的数量
        error_msg = result.stderr
        passed = 0
        failed_tests = []
        
        # 单独测试每个测试用例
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
            "failed_tests": failed_tests[:5]  # 只保存前5个失败的测试用例
        }
    
    except subprocess.TimeoutExpired:
        return 0, len(all_tests), {"error": "Test execution timeout"}
    except Exception as e:
        return 0, len(all_tests), {"error": str(e)}
    finally:
        # 清理临时文件
        try:
            os.unlink(temp_file)
        except:
            pass


def run_single_test(task_data: Dict, task_id: int) -> Dict:
    """
    运行单个测试任务
    
    Args:
        task_data: 任务数据字典
        task_id: 任务ID
    
    Returns:
        包含测试结果的字典
    """
    text = task_data.get("text", "")
    test_list = task_data.get("test_list", [])
    challenge_test_list = task_data.get("challenge_test_list", [])
    test_setup_code = task_data.get("test_setup_code", "")
    
    logger.info(f"Processing task {task_id}: {text[:50]}...")
    
    # 创建 agents
    coder_message = "You are a Python developer. Write short Python scripts. When you finish writing the code, output DONE!"
    reviewer_message = "You are a code reviewer. Review the code and suggest improvements if needed."

    coder = ConversableAgent(
    name="coder",
        system_message=coder_message,
        description=coder_message,
    llm_config=llm_config,
)

    reviewer = ConversableAgent(
    name="reviewer",
    system_message=reviewer_message,
    description=reviewer_message,
    llm_config=llm_config,
)

    response_message = f"Write a Python function based on this requirement: {text}. When satisfied, output DONE!"

response_agent = ConversableAgent(
    name="response_agent",
    system_message=response_message,
    is_termination_msg=lambda x: "DONE!" in (x.get("content", "") or "").upper(),
    llm_config=llm_config,
)

    # 记录开始时间
    start_time = time.time()
    
    try:
auto_selection = AutoPattern(
    agents=[response_agent, coder, reviewer],
    initial_agent=response_agent,
    group_manager_args={"name": "group_manager", "llm_config": llm_config},
)

response = run_group_chat(
    pattern=auto_selection,
            messages=text,
    max_rounds=5,
)

response.process()

        # 记录结束时间
        end_time = time.time()
        running_time = end_time - start_time
        
        # 获取所有 agents 用于统计 token usage
all_agents = [response_agent, coder, reviewer]
try:
    if hasattr(response, 'group_chat') and hasattr(response.group_chat, 'manager'):
        manager = response.group_chat.manager
        if manager and hasattr(manager, 'client'):
            all_agents.append(manager)
    elif hasattr(auto_selection, '_group_manager'):
        manager = auto_selection._group_manager
        if manager and hasattr(manager, 'client'):
            all_agents.append(manager)
except Exception as e:
    logger.debug(f"Could not find group_manager for usage stats: {e}")

        # 获取 token usage
        usage_summary = gather_usage_summary(all_agents)
        total_usage = usage_summary.get("usage_including_cached_inference", {})
        actual_usage = usage_summary.get("usage_excluding_cached_inference", {})
        
        # 提取代码 - 只从 coder 的消息中提取
        generated_code = None
        
        def get_message_content(msg):
            """从消息对象中提取内容"""
            if isinstance(msg, dict):
                return msg.get('content', '')
            elif hasattr(msg, 'content'):
                return msg.content
            else:
                return str(msg)
        
        def get_message_name(msg):
            """从消息对象中提取发送者名称"""
            if isinstance(msg, dict):
                return msg.get('name', '')
            elif hasattr(msg, 'name'):
                return msg.name
            return ''
        
        # 尝试从多个可能的位置查找 coder 的消息
        all_messages = []
        
        # 1. 从 response.messages 中查找
        if hasattr(response, 'messages') and response.messages:
            all_messages.extend(response.messages)
        
        # 2. 从 response.group_chat.messages 中查找
        if hasattr(response, 'group_chat') and hasattr(response.group_chat, 'messages'):
            all_messages.extend(response.group_chat.messages)
        
        # 3. 从 response.chat_history 中查找（如果存在）
        if hasattr(response, 'chat_history') and response.chat_history:
            all_messages.extend(response.chat_history)
        
        # 收集所有来自 coder 的消息
        coder_messages = []
        for msg in all_messages:
            msg_name = get_message_name(msg)
            if msg_name == 'coder':
                content = get_message_content(msg)
                if content:
                    coder_messages.append(content)
        
        # 从 coder 的消息中提取代码（优先使用最后的消息，通常包含最终代码）
        if coder_messages:
            # 从后往前查找，找到第一个包含函数定义的代码
            for msg_text in reversed(coder_messages):
                code = extract_python_code(msg_text)
                if code and re.search(r'^\s*def\s+\w+\s*\(', code, re.MULTILINE):
                    generated_code = code
                    logger.info(f"Task {task_id}: Extracted code from coder's message")
                    break
            
            # 如果没找到包含函数定义的代码，尝试合并所有 coder 消息
            if not generated_code:
                coder_text = '\n'.join(coder_messages)
                generated_code = extract_python_code(coder_text)
                if generated_code and re.search(r'^\s*def\s+\w+\s*\(', generated_code, re.MULTILINE):
                    logger.info(f"Task {task_id}: Extracted code from combined coder messages")
        
        # 如果仍然没找到，尝试从 summary 中提取（作为后备方案）
        if not generated_code:
            response_text = response.summary if hasattr(response, 'summary') else str(response)
            generated_code = extract_python_code(response_text)
            # 验证提取的代码是否包含函数定义
            if generated_code and not re.search(r'^\s*def\s+\w+\s*\(', generated_code, re.MULTILINE):
                # 没有函数定义，可能是提取了错误的内容（如 reviewer 的评论）
                logger.warning(f"Task {task_id}: Extracted code doesn't contain function definition, may be incorrect")
                generated_code = None
        
        # 从测试用例中提取期望的函数名
        expected_function_name = extract_expected_function_name(test_list, challenge_test_list)
        
        # 修复函数名匹配问题
        if generated_code and expected_function_name:
            generated_code, name_fixed = fix_function_name(generated_code, expected_function_name)
            if name_fixed:
                logger.info(f"Task {task_id}: Fixed function name to match expected '{expected_function_name}'")
        
        # 保存代码到文件
        if generated_code:
            code_dir = "code"
            os.makedirs(code_dir, exist_ok=True)
            code_file = os.path.join(code_dir, f"task{task_id}.py")
            with open(code_file, 'w', encoding='utf-8') as f:
                f.write(generated_code)
            logger.info(f"Task {task_id}: Code saved to {code_file}")
        
        # 统计代码行数
        total_lines, non_comment_lines = count_code_lines(generated_code) if generated_code else (0, 0)
        
        # 运行测试用例
        passed, total, test_details = test_code_with_test_cases(
            generated_code, test_list, challenge_test_list, test_setup_code
        )
        pass_rate = passed / total if total > 0 else 0.0
        
        # 汇总 token usage
        token_stats = {}
        all_models = set()
        if total_usage:
            all_models.update(k for k in total_usage.keys() if k != "total_cost")
        if actual_usage:
            all_models.update(k for k in actual_usage.keys() if k != "total_cost")
        
        total_input = 0
        total_output = 0
        total_cached_input = 0
        total_tokens = 0
        total_cost_including_cached = 0
        total_cost_excluding_cached = 0
        
        # 优先使用 total_cost（如果存在），否则累加各模型的 cost
        if "total_cost" in total_usage:
            total_cost_including_cached = total_usage.get("total_cost", 0)
        else:
            for model in all_models:
                total_model_data = total_usage.get(model, {})
                model_cost_total = total_model_data.get("cost", 0)
                total_cost_including_cached += model_cost_total
        
        if "total_cost" in actual_usage:
            total_cost_excluding_cached = actual_usage.get("total_cost", 0)
        else:
            for model in all_models:
                actual_model_data = actual_usage.get(model, {})
                model_cost_actual = actual_model_data.get("cost", 0)
                total_cost_excluding_cached += model_cost_actual
        
        for model in all_models:
            total_model_data = total_usage.get(model, {})
            actual_model_data = actual_usage.get(model, {})
            
            model_input = total_model_data.get("prompt_tokens", 0)
            model_actual_input = actual_model_data.get("prompt_tokens", 0)
            model_output = total_model_data.get("completion_tokens", 0)
            model_total = total_model_data.get("total_tokens", 0)
            
            total_input += model_input
            total_output += model_output
            total_cached_input += (model_input - model_actual_input)
            total_tokens += model_total
        
        token_stats = {
            "input_tokens": total_input,
            "output_tokens": total_output,
            "cached_input_tokens": total_cached_input,
            "total_tokens": total_tokens,
            "cost_including_cached": total_cost_including_cached,
            "cost_excluding_cached": total_cost_excluding_cached,
        }
        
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
    """
    主函数：批量测试 MBPP 数据集
    """
    k = 100  # 测试前 100 条数据
    mbpp_file = "mbpp.jsonl"
    
    logger.info(f"Reading first {k} tasks from {mbpp_file}...")
    tasks = read_mbpp_data(mbpp_file, k)
    logger.info(f"Loaded {len(tasks)} tasks")
    
    results = []
    total_start_time = time.time()
    
    for i, task_data in enumerate(tasks, 1):
        result = run_single_test(task_data, task_data.get("task_id", i))
        results.append(result)
        
        # 每 10 个任务输出一次进度
        if i % 10 == 0:
            logger.info(f"Progress: {i}/{len(tasks)} tasks completed")
    
    total_end_time = time.time()
    total_running_time = total_end_time - total_start_time
    
    # 汇总统计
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
    
    # 输出汇总报告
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
    
    # 保存详细结果到 JSON 文件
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
