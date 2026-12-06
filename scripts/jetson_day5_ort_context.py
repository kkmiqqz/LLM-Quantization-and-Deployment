"""ORT CUDA context-length checks using the existing graph-ALL benchmark.

Creates a reviewed worker copy in the result directory; never edits the input script.
Each prompt length uses a new process/session. CPU inputs, GPU KV reuse and timing
boundaries are retained from the existing benchmark. Not a model-quality benchmark.
"""
import argparse
import ast
import datetime as dt
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time


LENGTHS = (128, 512, 1024)


def read_vmstat():
    values = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    return {key: int(values[key]) for key in ('pswpin', 'pswpout', 'pgmajfault', 'oom_kill') if key in values}


def make_exact_prompt(tokenizer, model_dir, target):
    prefix = '以下是背景记录，仅用于提供上下文，不要复述背景。\n'
    line = '记录：设备在本地执行模型推理，并记录请求时延和内存占用。\n'
    suffix = '\n请用两句话解释什么是模型量化。'

    def encode(filler):
        question = prefix + filler + suffix
        prompt = make_prompt(model_dir, question)
        return question, prompt, tokenizer.encode(prompt, add_special_tokens=False).ids

    filler = ''
    if len(encode(filler)[2]) > target:
        raise ValueError('Target is too short for the complete chat template')
    for _ in range(target):
        candidate = filler + line
        if len(encode(candidate)[2]) > target - 8:
            break
        filler = candidate
    else:
        raise ValueError('Background construction did not converge')
    # Small text padding adjusts the full rendered prompt. No chat delimiters,
    # question tokens or assistant-start tokens are sliced away.
    for unit in (' x', ' a', ' 0', '\n'):
        for count in range(97):
            question, prompt, ids = encode(filler + unit * count)
            if len(ids) == target:
                return question, prompt, ids
    raise ValueError(f'Cannot construct exactly {target} tokens with this tokenizer')


def build_worker(base, output):
    source = base.read_text(encoding='utf-8')
    required = 'options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL'
    if source.count(required) != 1:
        raise ValueError('Expected the existing graph-ALL benchmark, with exactly one session setting')
    # Keep the already executed inference step byte-for-byte equivalent in AST.
    original_tree = ast.parse(source)
    old_step = next(n for n in ast.walk(original_tree) if isinstance(n, ast.FunctionDef) and n.name == 'step')
    changes = [
        ('    parser.add_argument("--threads", type=int, default=4)',
         '    parser.add_argument("--threads", type=int, default=4)\n    parser.add_argument("--target-tokens", type=int, required=True)'),
        ('    prompt = make_prompt(args.model_dir, args.question)\n    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids',
         '    args.question, prompt, prompt_ids = make_exact_prompt(tokenizer, args.model_dir, args.target_tokens)'),
        ('len(prompt_ids) + args.max_new_tokens > 512', 'len(prompt_ids) + args.max_new_tokens > 1200'),
        ('Input plus output limit must not exceed 512 tokens', 'Input plus output limit must not exceed 1200 tokens'),
        ('    options.intra_op_num_threads = args.threads',
         '    options.intra_op_num_threads = args.threads\n    options.add_session_config_entry("session.intra_op.allow_spinning", "0")'),
        ('    output_names = [item.name for item in session.get_outputs()]',
         '    actual_options = session.get_session_options()\n    if actual_options.intra_op_num_threads != 4 or actual_options.get_session_config_entry("session.intra_op.allow_spinning") != "0":\n        raise RuntimeError("Unexpected CPU thread settings")\n    output_names = [item.name for item in session.get_outputs()]\n    if any(item.type != "tensor(float16)" for item in session.get_outputs() if item.name != "logits"):\n        raise RuntimeError("Expected FP16 KV outputs")'),
        ('        start_unix = time.time()\n        start_ns = time.perf_counter_ns()',
         '        vmstat_before = read_vmstat()\n        start_unix = time.time()\n        start_ns = time.perf_counter_ns()'),
        ('        end_ns = selected_ns',
         '        end_ns = selected_ns\n        vmstat_after = read_vmstat()\n        logical_kv_bytes = sum(math.prod(value.shape()) * 2 for value in past.values())'),
        ('            "index": index, "warmup": warmup,',
         '            "index": index, "warmup": warmup,\n            "vmstat_before": vmstat_before, "vmstat_after": vmstat_after,\n            "vmstat_delta": {key: vmstat_after[key] - value for key, value in vmstat_before.items()},\n            "logical_kv_final_bytes": logical_kv_bytes,\n            "logical_kv_prefill_bytes": layers * 2 * heads * width * len(prompt_ids) * 2,\n            "final_kv_length": length,'),
        ('        "max_new_tokens": args.max_new_tokens, "threads": args.threads,',
         '        "max_new_tokens": args.max_new_tokens, "threads": args.threads,\n        "target_prompt_tokens": args.target_tokens, "intra_op_allow_spinning": "0",\n        "prompt_construction": "Repeated background records plus short text padding; actual complete chat-template token count is exact",'),
        ('            raise RuntimeError("Empty answer or exact question echo; inspect the saved request before using timings")',
         '            print("注意：回答为空或完整复述问题，请检查已保存结果。", flush=True)'),
    ]
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError(f'Benchmark source differs at required anchor: {before[:100]}')
        source = source.replace(before, after, 1)
    helper = '\nimport math\n\n' + inspect.getsource(read_vmstat) + '\n\n' + inspect.getsource(make_exact_prompt) + '\n\n'
    source = source.replace('\ndef stats(values):', helper + 'def stats(values):', 1)
    tree = ast.parse(source)
    new_step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'step')
    if ast.dump(old_step, include_attributes=False) != ast.dump(new_step, include_attributes=False):
        raise RuntimeError('Inference step changed unexpectedly')
    compile(source, str(output), 'exec')
    output.write_text(source, encoding='utf-8')


def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def snapshot(folder, label):
    for name, command in {
        'memory': ['free', '-h'], 'vmstat': ['cat', '/proc/vmstat'],
        'clocks': ['sudo', '-n', 'jetson_clocks', '--show'],
    }.items():
        result = subprocess.run(command, capture_output=True, text=True)
        (folder / f'{name}_{label}.txt').write_text(result.stdout + result.stderr, encoding='utf-8')


def read_int(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def resource_sampler(folder, stop):
    gpu_paths = []
    for device in sorted(Path('/sys/class/devfreq').glob('*')):
        try:
            name = (device / 'name').read_text().strip()
        except OSError:
            name = ''
        if 'gpu' in (name + ' ' + device.name).lower() and (device / 'cur_freq').exists():
            gpu_paths.append(device / 'cur_freq')
    cooling, temperatures = {}, {}
    for device in Path('/sys/class/thermal').glob('cooling_device*'):
        try:
            name = (device / 'type').read_text().strip()
        except OSError:
            continue
        if any(word in name for word in ('cpufreq', 'devfreq', 'throttle-alert', 'hot-surface-alert')):
            cooling[f'{device.name}:{name}'] = device / 'cur_state'
    for device in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            name = (device / 'type').read_text().strip()
        except OSError:
            continue
        if name in ('cpu-thermal', 'gpu-thermal', 'tj-thermal'):
            temperatures[name] = device / 'temp'
    (folder / 'resource_sources.json').write_text(json.dumps({
        'gpu': [str(p) for p in gpu_paths], 'cooling': {k: str(v) for k, v in cooling.items()},
        'temperatures': {k: str(v) for k, v in temperatures.items()}, 'interval_s': 0.5,
    }, indent=2), encoding='utf-8')
    with (folder / 'resources.jsonl').open('w', encoding='utf-8') as stream:
        while not stop.is_set():
            memory = {line.split(':')[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()}
            row = {
                'unix_s': time.time(), 'mem_available_kib': memory['MemAvailable'],
                'mem_total_kib': memory['MemTotal'], 'mem_free_kib': memory['MemFree'],
                'cached_kib': memory['Cached'], 'buffers_kib': memory['Buffers'],
                'swap_used_kib': memory['SwapTotal'] - memory['SwapFree'], 'vmstat': read_vmstat(),
                'gpu_hz': {str(p): read_int(p) for p in gpu_paths},
                'cooling': {k: read_int(p) for k, p in cooling.items()},
                'temperature_millic': {k: read_int(p) for k, p in temperatures.items()},
            }
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            stop.wait(0.5)


def monitor_power(path):
    result = []
    tz = dt.datetime.now().astimezone().tzinfo
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        match = re.search(r'\bVDD_IN (\d+)mW/', line)
        if not match:
            continue
        try:
            stamp = dt.datetime.strptime(line[:19], '%m-%d-%Y %H:%M:%S').replace(tzinfo=tz).timestamp()
        except ValueError:
            continue
        result.append((stamp, int(match[1]) / 1000))
    return result


def fmt(value):
    return 'NA' if value is None else f'{value:.2f}'


def summarize(folder):
    samples = [json.loads(line) for line in (folder / 'resources.jsonl').read_text().splitlines()]
    power = monitor_power(folder / 'tegrastats.log')
    results = []
    for length in LENGTHS:
        case = folder / f'input_{length}'
        info = json.loads((case / 'run_info.json').read_text())
        summary = json.loads((case / 'summary.json').read_text())
        requests = [json.loads(p.read_text()) for p in sorted(case.glob('request_*.json'))]
        formal = [r for r in requests if not r['warmup']]
        if len(formal) != 5 or len(info['prompt_token_ids']) != length:
            raise RuntimeError('Unexpected formal request count or input length')
        start = min(r['start_unix_s'] for r in formal)
        end = max(r['start_unix_s'] + r['generation_ms'] / 1000 for r in formal)
        selected = [r for r in samples if start <= r['unix_s'] <= end]
        watts = [v for t, v in power if math.floor(start) <= t <= math.ceil(end)]
        vmstat_keys = set.intersection(*(set(r['vmstat_delta']) for r in formal))
        vmstat_delta = {key: sum(r['vmstat_delta'][key] for r in formal) for key in sorted(vmstat_keys)}
        frequencies = sorted({v / 1e6 for r in selected for v in r['gpu_hz'].values() if v is not None})
        cooling = sorted({k for r in selected for k, v in r['cooling'].items() if v is not None and v > 0 and 'hot-surface-alert' not in k})
        row = {
            'input_tokens': length, 'metrics': summary['metrics'],
            'output_token_counts_including_eos': summary['output_token_counts_including_eos'],
            'same_tokens_across_formal_requests': summary['all_formal_tokens_equal'],
            'same_tokens_as_warmup': summary['all_formal_match_warmup'],
            'finish_reasons': summary['finish_reasons'], 'last_answer': summary['last_answer'],
            'logical_kv_prefill_mib': formal[0]['logical_kv_prefill_bytes'] / 2**20,
            'logical_kv_final_mib': [r['logical_kv_final_bytes'] / 2**20 for r in formal],
            'final_kv_lengths': sorted({r['final_kv_length'] for r in formal}),
            'formal_vmstat_delta_sum': vmstat_delta, 'resource_sample_count': len(selected),
            'formal_start_unix_s': start, 'formal_end_unix_s': end,
            'minimum_mem_available_mib': min((r['mem_available_kib'] / 1024 for r in selected), default=None),
            'peak_swap_used_mib': max((r['swap_used_kib'] / 1024 for r in selected), default=None),
            'observed_gpu_mhz': frequencies, 'observed_nonzero_throttle_states': cooling,
            'module_power_mean_w': statistics.mean(watts) if watts else None,
            'cpu_peak_c': max((r['temperature_millic'].get('cpu-thermal') / 1000 for r in selected if r['temperature_millic'].get('cpu-thermal') is not None), default=None),
            'gpu_peak_c': max((r['temperature_millic'].get('gpu-thermal') / 1000 for r in selected if r['temperature_millic'].get('gpu-thermal') is not None), default=None),
        }
        results.append(row)
    report = {
        'cases': results,
        'notes': {
            'timing': 'In-process pre-tokenized request through selected token, including binding/synchronization/full logits CPU copy/greedy selection; excludes model loading, tokenization and text decoding',
            'output_length': 'Natural EOS, at most 64 tokens; generation durations are not matched-output-length comparisons',
            'kv': 'Logical bytes of the current FP16 KV tensors; not allocator reservation or total process/device memory. Final predicted token is not fed back, so final KV length = prompt + generated count - 1',
            'resource_window': 'Sysfs and memory samples lie in the formal start/end envelope, including brief gaps between requests. Tegrastats power uses enclosing second bins',
            'vmstat': 'System-wide counter deltas around individual formal requests; other system activity may contribute. Swap pages are not bytes; existing swap occupancy alone does not imply active paging',
            'sessions': 'Separate process/session per input length to avoid cross-length allocator carryover; each has 1 warmup and 5 formal requests',
            'quality': 'Repeated-background synthetic prompts with a shared question; manually review answers. No model-quality or source-equivalence claim',
        },
    }
    (folder / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n长输入对照汇总（排除预热）：', flush=True)
    for r in results:
        print(f"输入={r['input_tokens']} | 首token={r['metrics']['first_token_ms']['mean']:.2f} ms | 整段={r['metrics']['generation_ms']['mean']/1000:.3f} s | Decode={fmt(r['metrics']['decode_tps']['mean'])} tok/s | 输出含EOS={r['output_token_counts_including_eos']}", flush=True)
        print(f"  Prefill后逻辑KV={r['logical_kv_prefill_mib']:.2f} MiB | 最终KV长度={r['final_kv_lengths']} | 正式输出一致={r['same_tokens_across_formal_requests']}", flush=True)
        print(f"  正式请求换页计数增量={r['formal_vmstat_delta_sum']} | 最低可用内存={fmt(r['minimum_mem_available_mib'])} MiB", flush=True)
        print(f"  CPU/GPU峰温={fmt(r['cpu_peak_c'])}/{fmt(r['gpu_peak_c'])} °C | GPU MHz={r['observed_gpu_mhz']} | 采样非零限频状态={r['observed_nonzero_throttle_states']}", flush=True)
        print('  最后回答：', r['last_answer'], flush=True)
    print('结果目录：', folder, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path.home() / 'qwen-jetson'
    parser.add_argument('--bench-script', type=Path, default=base / 'scripts/jetson_day5_ort_bench_graph_all.py')
    parser.add_argument('--model-dir', type=Path, default=base / 'models/qwen-ort-cuda')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output directory')
    if not args.bench_script.is_file():
        raise FileNotFoundError(args.bench_script)
    check = subprocess.run(['pgrep', '-x', 'llama-server'], capture_output=True, text=True)
    if check.returncode == 0:
        raise RuntimeError('Stop llama-server before this test')
    if check.returncode != 1:
        raise RuntimeError('Cannot check for llama-server')
    mode = subprocess.run(['sudo', '-n', 'nvpmodel', '-q'], capture_output=True, text=True)
    print(mode.stdout + mode.stderr, flush=True)
    if mode.returncode or 'NV Power Mode: 20W' not in mode.stdout:
        raise RuntimeError('Requires existing 20W mode; run sudo -v and check nvpmodel -q')
    args.output.mkdir(parents=True)
    (args.output / 'power_mode.txt').write_text(mode.stdout + mode.stderr, encoding='utf-8')
    worker_path = args.output / 'context_benchmark.py'
    build_worker(args.bench_script, worker_path)
    (args.output / 'driver_sha256.txt').write_text(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + '\n')
    snapshot(args.output, 'before')
    monitor = child = sampler = None
    stop = threading.Event()
    print('结果目录：', args.output, flush=True)
    print('输入128 → 512 → 1024；每档新进程，预热1次、正式5次，输出上限64且正常EOS停止。', flush=True)
    with (args.output / 'tegrastats_error.log').open('w', encoding='utf-8') as errors:
        try:
            monitor = subprocess.Popen(['tegrastats', '--interval', '500', '--logfile', str(args.output / 'tegrastats.log')], stdout=subprocess.DEVNULL, stderr=errors)
            sampler = threading.Thread(target=resource_sampler, args=(args.output, stop), daemon=True)
            sampler.start()
            time.sleep(1)
            if monitor.poll() is not None or not sampler.is_alive():
                raise RuntimeError('Resource monitor did not remain running')
            for length in LENGTHS:
                folder = args.output / f'input_{length}'
                folder.mkdir()
                snapshot(folder, 'before')
                mode = subprocess.run(['sudo', '-n', 'nvpmodel', '-q'], capture_output=True, text=True)
                (folder / 'power_mode_before.txt').write_text(mode.stdout + mode.stderr, encoding='utf-8')
                if mode.returncode or 'NV Power Mode: 20W' not in mode.stdout:
                    raise RuntimeError('Power mode query failed or mode changed before this case')
                print(f'\n开始输入 {length} token', flush=True)
                with (folder / 'benchmark.log').open('w', encoding='utf-8') as log:
                    child = subprocess.Popen([
                        sys.executable, '-u', str(worker_path.resolve()), '--model-dir', str(args.model_dir.resolve()),
                        '--output', str(folder.resolve()), '--target-tokens', str(length),
                        '--warmup', '1', '--repeats', '5', '--max-new-tokens', '64', '--threads', '4',
                    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    for line in child.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end='', flush=True)
                    status = child.wait()
                snapshot(folder, 'after')
                if status:
                    raise RuntimeError(f'Input {length} failed ({status}); raw logs retained')
                child = None
                mode = subprocess.run(['sudo', '-n', 'nvpmodel', '-q'], capture_output=True, text=True)
                (folder / 'power_mode_after.txt').write_text(mode.stdout + mode.stderr, encoding='utf-8')
                if mode.returncode or 'NV Power Mode: 20W' not in mode.stdout:
                    raise RuntimeError('Power mode query failed or mode changed after this case')
                if monitor.poll() is not None or not sampler.is_alive():
                    raise RuntimeError('Resource monitor stopped during this case')
        finally:
            stop_process(child)
            stop_process(monitor)
            stop.set()
            if sampler is not None:
                sampler.join(timeout=3)
            snapshot(args.output, 'after')
    summarize(args.output)


if __name__ == '__main__':
    main()
