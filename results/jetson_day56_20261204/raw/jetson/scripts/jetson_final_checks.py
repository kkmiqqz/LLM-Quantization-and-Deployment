"""Final Jetson checks: KV capacity allocation and ten fixed Q4 chat requests.

Python standard library only. Preserves raw server logs, requests, responses and
system-memory observations. Starts/stops only its own localhost server processes.
This is a functional check, not a latency or model-accuracy benchmark.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

SHORT_QUESTION = '请用两句话解释什么是模型量化。'
CASES = [
    {'id': 'math_cn_add', 'question': '1+1等于几？只回答数字。', 'expected': '2'},
    {'id': 'math_cn_multiply', 'question': '7乘8等于几？只回答数字。', 'expected': '56'},
    {'id': 'math_en_subtract', 'question': 'Answer with only the numeral: 12 minus 5.', 'expected': '7'},
    {'id': 'extract_device', 'question': '文本：设备编号为 JETSON-07，功耗模式为20W。只输出设备编号。', 'expected': 'JETSON-07'},
    {'id': 'json_format', 'question': '只输出一个合法 JSON 对象，不要解释或代码块。包含 device 和 power_w 两个字段，值分别为字符串 Jetson 和数字20。', 'expected': {'device': 'Jetson', 'power_w': 20}},
    {'id': 'kv_choice', 'question': 'KV Cache主要保存什么？A. 模型权重 B. 注意力机制中的键和值 C. 最终输出文本。只输出选项字母。', 'expected': 'B'},
    {'id': 'explain_quantization', 'question': '请用一句话解释什么是模型量化。', 'expected': None},
    {'id': 'explain_kv', 'question': '请用一句话解释KV Cache为什么能加速自回归生成。', 'expected': None},
    {'id': 'short_context', 'question': '记录：设备A工作在10W模式，设备B工作在20W模式。设备B的功耗模式是什么？只输出模式名称。', 'expected': '20W'},
    {'id': 'long_context', 'question': '请阅读以下背景与记录。\n' + '背景记录：设备按计划运行，系统持续记录状态。\n' * 30 + '\n记录：设备A编号AX-01；设备B编号BX-02。请只输出记录中设备B的编号，不要解释。', 'expected': 'BX-02'},
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_answer(case, answer):
    expected = case['expected']
    if expected is None:
        return None
    if not isinstance(expected, dict):
        return answer.strip() == expected
    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Duplicate key')
            value[key] = item
        return value
    def reject_constant(value):
        raise ValueError('Invalid JSON constant: ' + value)
    try:
        value = json.loads(answer, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, TypeError):
        return False
    return (isinstance(value, dict) and set(value) == set(expected)
            and value.get('device') == 'Jetson'
            and type(value.get('power_w')) in (int, float) and value['power_w'] == 20)


def memory_sample(pid=None):
    info = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
    vmstat = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    row = {'unix_s': time.time(), 'mem_total_kib': info['MemTotal'],
           'mem_available_kib': info['MemAvailable'], 'mem_free_kib': info['MemFree'],
           'cached_kib': info['Cached'], 'swap_used_kib': info['SwapTotal'] - info['SwapFree'],
           'vmstat': {k: int(vmstat[k]) for k in ('pswpin', 'pswpout', 'pgmajfault', 'oom_kill') if k in vmstat}}
    if pid is not None:
        try:
            fields = dict(line.split(':', 1) for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line)
            row['server_pid'] = pid
            row['server_rss_kib'] = int(fields['VmRSS'].split()[0])
            row['server_swap_kib'] = int(fields['VmSwap'].split()[0]) if 'VmSwap' in fields else None
        except (OSError, KeyError, ValueError) as error:
            row['process_memory_error'] = str(error)
    return row


def memory_window(folder, label, pid=None):
    samples = []
    for index in range(5):
        samples.append(memory_sample(pid))
        if index != 4:
            time.sleep(0.5)
    save(folder / f'memory_{label}.json', samples)
    return samples


def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def power_check(folder, label):
    result = subprocess.run(['sudo', '-n', 'nvpmodel', '-q'], capture_output=True, text=True)
    (folder / f'power_mode_{label}.txt').write_text(result.stdout + result.stderr, encoding='utf-8')
    if result.returncode or 'NV Power Mode: 20W' not in result.stdout:
        raise RuntimeError('Requires current 20W mode. Inspect power_mode file; run sudo -v before this script.')


def get_json(url, timeout=5):
    with OPENER.open(url, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def server(binary, model, context, folder):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    alias = 'qwen-q4-closure'
    url = f'http://127.0.0.1:{port}'
    command = [str(binary.resolve()), '-m', str(model.resolve()), '--alias', alias,
               '-ngl', '99', '-dev', 'CUDA0', '-t', '4', '-c', str(context), '-np', '1',
               '-b', '512', '-ub', '128', '-ctk', 'f16', '-ctv', 'f16', '-fa', 'off',
               '-lv', '5', '--host', '127.0.0.1', '--port', str(port)]
    save(folder / 'command.json', command)
    process = None
    with (folder / 'server.log').open('wb') as log:
        try:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 120
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'Server exited ({process.returncode}); inspect {folder / "server.log"}')
                try:
                    health = get_json(url + '/health', timeout=2)
                    if health.get('status') == 'ok':
                        save(folder / 'health.json', health)
                        break
                except (urllib.error.URLError, TimeoutError, ValueError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'Server readiness timed out; inspect {folder / "server.log"}')
                time.sleep(0.25)
            served = get_json(url + '/v1/models')
            save(folder / 'served_models.json', served)
            if alias not in {item.get('id') for item in served.get('data', [])}:
                raise RuntimeError('Unexpected served model alias')
            try:
                save(folder / 'slots_before.json', get_json(url + '/slots'))
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                save(folder / 'slots_unavailable.json', {'error': str(error)})
            yield process, url, alias
        finally:
            stop_process(process)


def chat(url, alias, question, folder, max_tokens=128):
    folder.mkdir(parents=True, exist_ok=False)
    payload = {'model': alias, 'messages': [{'role': 'user', 'content': question}],
               'temperature': 0, 'seed': 42, 'max_tokens': max_tokens,
               'stream': False, 'cache_prompt': False}
    save(folder / 'request.json', payload)
    request = urllib.request.Request(url + '/v1/chat/completions',
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'), headers={'Content-Type': 'application/json'})
    started = time.perf_counter()
    wall_start = time.time()
    try:
        with OPENER.open(request, timeout=180) as response:
            raw = response.read()
        elapsed_ms = (time.perf_counter() - started) * 1000
    except urllib.error.HTTPError as error:
        (folder / 'response_http_error.txt').write_bytes(error.read())
        raise
    (folder / 'response_raw.json').write_bytes(raw)
    body = json.loads(raw)
    choice = body['choices'][0]
    answer = choice['message']['content']
    if not isinstance(answer, str):
        raise ValueError('Expected textual answer')
    (folder / 'answer_raw.txt').write_text(answer, encoding='utf-8')
    usage, timings = body.get('usage') or {}, body.get('timings') or {}
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if cached is None:
        cached = timings.get('cache_n')
    result = {'api_success': True, 'answer': answer, 'usage': usage, 'timings': timings,
              'cached_tokens': cached, 'cache_disabled_confirmed': None if cached is None else cached == 0,
              'finish_reason': choice.get('finish_reason'), 'client_total_ms': elapsed_ms,
              'start_unix_s': wall_start, 'end_unix_s': time.time()}
    save(folder / 'result.json', result)
    return result


def parse_kv(log_text):
    buffers = {}
    evidence = []
    pattern = r'\b(CUDA\d+|CPU)\s+KV\s+buffer\s+size\s*=\s*([0-9.]+)\s*(KiB|MiB|GiB|B)\b'
    units = {'B': 1 / 2**20, 'KiB': 1 / 1024, 'MiB': 1, 'GiB': 1024}
    for line in log_text.splitlines():
        match = re.search(pattern, line)
        if match:
            device, value, unit = match.groups()
            buffers[device] = float(value) * units[unit]
            evidence.append(line)
    # Keep the last allocation reported for each device, not a sum of duplicate
    # initialisation messages. Preserve all evidence lines for manual inspection.
    context_lines = [line for line in log_text.splitlines()
                     if re.search(r'n_ctx\b|n_ctx_slot|n_ctx_per_seq|KV buffer|KV cache|offloaded.*layers', line, re.I)]
    return {'last_kv_buffer_mib_per_device': buffers,
            'reported_total_kv_buffer_mib': sum(buffers.values()) if buffers else None,
            'kv_allocation_evidence': evidence, 'context_and_offload_evidence': context_lines}


def run_capacity(binary, model, context, folder):
    folder.mkdir()
    power_check(folder, 'before')
    baseline = memory_window(folder, 'before_model')
    with server(binary, model, context, folder) as (process, url, alias):
        memory_window(folder, 'after_ready', process.pid)
        response = chat(url, alias, SHORT_QUESTION, folder / 'short_request', max_tokens=64)
        loaded = memory_window(folder, 'after_short_request', process.pid)
        try:
            save(folder / 'slots_after.json', get_json(url + '/slots'))
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            save(folder / 'slots_after_unavailable.json', {'error': str(error)})
    save(folder / 'memory_after_shutdown.json', memory_sample())
    power_check(folder, 'after')
    parsed = parse_kv((folder / 'server.log').read_text(encoding='utf-8', errors='replace'))
    theoretical = context * 28 * 2 * 2 * 128 * 2 / 2**20
    actual = parsed['reported_total_kv_buffer_mib']
    baseline_used = statistics.median(r['mem_total_kib'] - r['mem_available_kib'] for r in baseline)
    loaded_used = statistics.median(r['mem_total_kib'] - r['mem_available_kib'] for r in loaded)
    row = {'requested_context': context, 'theoretical_fp16_kv_mib': theoretical, **parsed,
           'reported_kv_matches_theory_within_rounding': None if actual is None else abs(actual - theoretical) <= 0.02,
           'server_rss_median_mib': statistics.median(r['server_rss_kib'] for r in loaded if 'server_rss_kib' in r) / 1024
               if any('server_rss_kib' in r for r in loaded) else None,
           'available_memory_median_mib': statistics.median(r['mem_available_kib'] for r in loaded) / 1024,
           'available_memory_range_mib': [min(r['mem_available_kib'] for r in loaded) / 1024, max(r['mem_available_kib'] for r in loaded) / 1024],
           'system_used_estimate_delta_mib': (loaded_used - baseline_used) / 1024,
           'swap_used_median_mib': statistics.median(r['swap_used_kib'] for r in loaded) / 1024,
           'prompt_tokens': response['usage'].get('prompt_tokens'),
           'completion_tokens': response['usage'].get('completion_tokens'),
           'cached_tokens': response['cached_tokens'], 'answer': response['answer']}
    save(folder / 'capacity_summary.json', row)
    shown = '未解析到，请查server.log' if actual is None else f'{actual:.2f} MiB'
    print(f"容量={context} | 日志KV={shown} | 理论KV={theoretical:.2f} MiB | 输入/输出={row['prompt_tokens']}/{row['completion_tokens']} | 缓存={row['cached_tokens']}", flush=True)
    return row


def run_functional(binary, model, folder):
    folder.mkdir()
    power_check(folder, 'before')
    records = []
    save(folder / 'fixed_cases.json', CASES)
    with server(binary, model, 2048, folder) as (process, url, alias):
        warmup = chat(url, alias, SHORT_QUESTION, folder / 'warmup', max_tokens=64)
        save(folder / 'warmup_record.json', warmup)
        for case in CASES:
            case_folder = folder / case['id']
            try:
                result = chat(url, alias, case['question'], case_folder)
                result['task_check'] = check_answer(case, result['answer'])
            except Exception as error:
                case_folder.mkdir(parents=True, exist_ok=True)
                result = {'api_success': False, 'error': f'{type(error).__name__}: {error}', 'task_check': None}
            result.update(id=case['id'], question=case['question'], expected=case['expected'])
            save(case_folder / 'result.json', result)
            records.append(result)
            label = '调用失败' if not result['api_success'] else ('人工检查' if result['task_check'] is None else ('符合要求' if result['task_check'] else '不符合要求'))
            print(f"{case['id']}: API={result['api_success']} | {label} | 输入/输出={(result.get('usage') or {}).get('prompt_tokens')}/{(result.get('usage') or {}).get('completion_tokens')} | 缓存={result.get('cached_tokens')}", flush=True)
            print('回答：', result.get('answer', result.get('error')), flush=True)
        memory_window(folder, 'after_cases', process.pid)
    power_check(folder, 'after')
    report = {'cases': records, 'api_successes': sum(r['api_success'] for r in records),
              'case_count': len(records), 'automatic_case_count': sum(c['expected'] is not None for c in CASES),
              'automatic_passes': sum(r['task_check'] is True for r in records),
              'manual_case_count': sum(c['expected'] is None for c in CASES),
              'cache_zero_confirmed_requests': sum(r.get('cached_tokens') == 0 for r in records),
              'cache_unknown_requests': sum(r.get('cached_tokens') is None for r in records)}
    save(folder / 'functional_summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path.home() / 'qwen-jetson'
    parser.add_argument('--server', type=Path, default=base / 'llama.cpp/build/bin/llama-server')
    parser.add_argument('--model', type=Path, default=base / 'models/qwen-q4.gguf')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.server.is_file() or not args.model.is_file():
        raise FileNotFoundError('Missing llama-server or Q4 GGUF model')
    if args.output.exists():
        raise FileExistsError('Choose a new output directory')
    for name in ('llama-server', 'llama-bench'):
        check = subprocess.run(['pgrep', '-x', name], capture_output=True, text=True)
        if check.returncode == 0:
            raise RuntimeError(f'{name} is already running. Stop your previous inference job before this check.')
        if check.returncode != 1:
            raise RuntimeError('Cannot check existing inference processes')
    args.output.mkdir(parents=True)
    power_check(args.output, 'before')
    for label, command in {
        'clocks_before': ['sudo', '-n', 'jetson_clocks', '--show'],
        'processes_before': ['ps', '-eo', 'pid,comm,rss'],
    }.items():
        result = subprocess.run(command, capture_output=True, text=True)
        (args.output / (label + '.txt')).write_text(result.stdout + result.stderr, encoding='utf-8')
    save(args.output / 'run_info.json', {
        'model': str(args.model.resolve()), 'model_bytes': args.model.stat().st_size,
        'model_sha256': hash_file(args.model), 'server_sha256': hash_file(args.server),
        'script_sha256': hash_file(Path(__file__)), 'contexts': [512, 2048, 4096],
        'np': 1, 'threads': 4, 'batch': 512, 'ubatch': 128, 'kv_types': ['f16', 'f16'],
        'flash_attention': 'off', 'power_mode': '20W', 'sampling': 'greedy', 'seed': 42,
        'kv_theory': {'layers': 28, 'kv_heads': 2, 'head_dim': 128, 'bytes_per_element': 2},
        'notes': {
            'memory': 'Five observations at 500 ms intervals after readiness/request; not a proof of global memory steady state. MemTotal-MemAvailable is a system-use estimate, not model VRAM. RSS does not cover all shared GPU allocations.',
            'kv': 'Core comparison is engine-reported KV allocation, not small differences in total system RAM. All allocation evidence is retained; last allocation per device is summarised.',
            'functional': 'Ten fixed requests, one each, after a separate warmup. Eight exact/JSON checks and two manual reviews; no general accuracy or P99 claim.',
            'timing': 'Non-streaming client total time and raw server timings are saved for inspection, not TTFT or repeated performance statistics.',
            'format': 'No JSON grammar/schema constraints and no Markdown removal.',
        },
    })
    monitor = None
    print('结果目录：', args.output, flush=True)
    with (args.output / 'tegrastats_error.log').open('wb') as errors:
        try:
            monitor = subprocess.Popen(['tegrastats', '--interval', '500', '--logfile', str(args.output / 'tegrastats.log')], stdout=subprocess.DEVNULL, stderr=errors)
            time.sleep(0.5)
            if monitor.poll() is not None:
                raise RuntimeError('tegrastats did not remain running')
            capacities = []
            print('\n第一项：KV容量预分配（同一短请求）', flush=True)
            for context in (512, 2048, 4096):
                capacities.append(run_capacity(args.server, args.model, context, args.output / f'capacity_{context}'))
            save(args.output / 'capacity_summary.json', capacities)
            print('\n第二项：Q4 HTTP十条固定提示（context=2048）', flush=True)
            functional = run_functional(args.server, args.model, args.output / 'functional_2048')
        finally:
            stop_process(monitor)
            result = subprocess.run(['sudo', '-n', 'jetson_clocks', '--show'], capture_output=True, text=True)
            (args.output / 'clocks_after.txt').write_text(result.stdout + result.stderr, encoding='utf-8')
            save(args.output / 'memory_after_all.json', memory_sample())
    save(args.output / 'summary.json', {'capacity': capacities, 'functional': functional})
    print('\n最终汇总：', flush=True)
    for row in capacities:
        print(f"context={row['requested_context']} | 日志KV={row['reported_total_kv_buffer_mib']} MiB | 理论={row['theoretical_fp16_kv_mib']:.2f} MiB | RSS中位数={row['server_rss_median_mib']} MiB | 可用内存中位数={row['available_memory_median_mib']:.2f} MiB", flush=True)
    print(f"HTTP调用成功：{functional['api_successes']}/10；自动要求符合：{functional['automatic_passes']}/{functional['automatic_case_count']}；另有{functional['manual_case_count']}项人工检查。", flush=True)
    print(f"缓存为0的正式请求：{functional['cache_zero_confirmed_requests']}/10；缓存字段缺失：{functional['cache_unknown_requests']}。", flush=True)
    print('结果目录：', args.output, flush=True)
    if functional['api_successes'] != 10:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
