"""Three-GGUF JSON smoke test; preserve complete HTTP responses and raw answers.

Runs serial localhost llama-server instances with automatic chat templates and no
JSON grammar/schema constraints. Standard library only. Not an accuracy benchmark.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

QUESTION = "你现在是一个设备日志解析器。请从以下日志中提取设备ID、告警级别和故障原因，并严格以JSON格式输出，不要包含任何其他废话。日志：'设备ID: 8848, 级别: CRITICAL, 故障原因: 温度过高引发自动关机'"
EXPECTED = {'设备ID': '8848', '告警级别': 'CRITICAL', '故障原因': '温度过高引发自动关机'}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def check_answer(answer):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError('Non-JSON numeric constant: ' + value)
    try:
        parsed = json.loads(answer, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, TypeError) as error:
        return {'strict_json_object': False, 'exact_fields_match': None, 'parse_error': str(error)}
    is_object = isinstance(parsed, dict)
    return {'strict_json_object': is_object,
            'exact_fields_match': parsed == EXPECTED if is_object else None,
            'parsed_value': parsed, 'parse_error': None if is_object else 'Expected a JSON object'}


def stop_server(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/root/rivermind-fs'))
    parser.add_argument('--model-dir', type=Path, default=Path('/root/rivermind-data/models'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    binary = args.repo / 'llama.cpp/build/bin/llama-server'
    if not binary.is_file():
        raise FileNotFoundError(f'Missing server binary: {binary}')
    for tag in ('f16', 'q8', 'q4'):
        if not (args.model_dir / f'qwen-{tag}.gguf').is_file():
            raise FileNotFoundError(f'Missing model qwen-{tag}.gguf')
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / 'test_definition.json', {
        'question': QUESTION, 'expected': EXPECTED,
        'strict_rule': 'Parse the complete answer directly as a JSON object; do not remove Markdown, explanations or duplicate keys',
        'json_grammar_or_response_format': None, 'sampling': 'greedy', 'seed': 42,
        'requests_per_model': 1, 'scope': 'One fixed extraction example, not a general quality benchmark',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'server_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
    })
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    results = []
    print('结果目录：', args.output, flush=True)
    for tag in ('f16', 'q8', 'q4'):
        folder = args.output / tag
        folder.mkdir()
        model = args.model_dir / f'qwen-{tag}.gguf'
        alias = 'quality-' + tag
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        command = [str(binary.resolve()), '-m', str(model.resolve()),
                   '--alias', alias, '-ngl', '99', '-t', '4', '-c', '2048', '-np', '1',
                   '-b', '512', '-ub', '128', '-ctk', 'f16', '-ctv', 'f16', '-fa', 'off',
                   '--host', '127.0.0.1', '--port', str(port)]
        payload = {'model': alias, 'messages': [{'role': 'user', 'content': QUESTION}],
                   'temperature': 0, 'seed': 42, 'max_tokens': 128,
                   'stream': False, 'cache_prompt': False}
        save(folder / 'command.json', command)
        save(folder / 'request.json', payload)
        row = {'model': tag, 'model_path': str(model.resolve()), 'model_bytes': model.stat().st_size}
        process = None
        print('\n开始测试：', tag, flush=True)
        with (folder / 'server.log').open('wb') as server_log:
            try:
                process = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 120
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'Server exited ({process.returncode}); inspect server.log')
                    try:
                        with opener.open(url + '/health', timeout=2) as response:
                            health = json.load(response)
                        if health.get('status') == 'ok':
                            break
                    except (urllib.error.URLError, TimeoutError, ValueError):
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Server readiness timed out; inspect server.log')
                    time.sleep(0.25)
                with opener.open(url + '/v1/models', timeout=5) as response:
                    served = json.load(response)
                save(folder / 'served_models.json', served)
                if alias not in {item.get('id') for item in served.get('data', [])}:
                    raise RuntimeError('Unexpected server model alias')
                request = urllib.request.Request(url + '/v1/chat/completions',
                    data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                    headers={'Content-Type': 'application/json'})
                try:
                    with opener.open(request, timeout=180) as response:
                        raw = response.read()
                except urllib.error.HTTPError as error:
                    (folder / 'response_http_error.txt').write_bytes(error.read())
                    raise
                (folder / 'response_raw.json').write_bytes(raw)
                body = json.loads(raw)
                choice = body['choices'][0]
                answer = choice['message']['content']
                if not isinstance(answer, str):
                    raise ValueError('Expected textual assistant content')
                (folder / 'answer_raw.txt').write_text(answer, encoding='utf-8')
                row.update(api_success=True, answer=answer, usage=body.get('usage'),
                           timings=body.get('timings'), finish_reason=choice.get('finish_reason'))
                row.update(check_answer(answer))
                print('完整原始回答：\n' + answer, flush=True)
                print('严格JSON对象：', row['strict_json_object'], '| 字段和值一致：', row['exact_fields_match'], flush=True)
            except Exception as error:
                row.update(api_success=False, error=f'{type(error).__name__}: {error}')
                print('调用失败：', row['error'], flush=True)
            finally:
                stop_server(process)
        save(folder / 'result.json', row)
        results.append(row)
    save(args.output / 'summary.json', {'cases': results})
    print('\n汇总：', flush=True)
    for row in results:
        print(f"{row['model']}: API={row['api_success']} | 严格JSON={row.get('strict_json_object')} | 字段匹配={row.get('exact_fields_match')} | 结束={row.get('finish_reason')}", flush=True)
    print('结果目录：', args.output, flush=True)
    if not all(row['api_success'] for row in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
