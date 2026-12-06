"""Diagnose invalid HF reference generation; no model/config/package changes.

Each variant runs in a separate process. Tests one recorded arithmetic prompt,
parameter finiteness, uncached initial logits and one-token generate() scores.
BF16 is a numerical diagnostic, not an FP16 equivalence reference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

VARIANTS = {'fp16_eager': ('float16', 'eager'),
            'fp16_sdpa': ('float16', 'sdpa'),
            'bf16_eager': ('bfloat16', 'eager')}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def worker(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    result = {'variant': args.variant, 'torch': torch.__version__,
              'transformers': transformers.__version__, 'python': sys.executable}
    try:
        dtype_name, attention = VARIANTS[args.variant]
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        if dtype_name == 'bfloat16' and not torch.cuda.is_bf16_supported():
            result['status'] = 'skipped_bf16_not_supported'
            save(folder / 'diagnostic.json', result)
            return
        records = json.loads(args.cases.read_text(encoding='utf-8'))
        row = next(r for r in records if r['id'] == 'math_cn_add')
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
        if tokenizer.encode(row['prompt'], add_special_tokens=False) != row['prompt_token_ids']:
            raise RuntimeError('Source tokenizer does not match the saved input')
        result.update(question=row['question'], prompt=row['prompt'],
                      prompt_token_ids=row['prompt_token_ids'],
                      token_zero_text=tokenizer.decode([0], skip_special_tokens=False),
                      gpu=torch.cuda.get_device_name(0), dtype=dtype_name, attention=attention)
        print('问题：', row['question'], '| 输入token：', len(row['prompt_token_ids']), flush=True)
        print('token ID 0 解码：', repr(result['token_zero_text']), flush=True)
        print('加载：', args.variant, flush=True)
        model, loading = AutoModelForCausalLM.from_pretrained(
            str(args.model_dir), torch_dtype=getattr(torch, dtype_name),
            attn_implementation=attention, local_files_only=True, output_loading_info=True,
        )
        model = model.to('cuda').eval()
        result['loading_info'] = loading
        result['config'] = model.config.to_dict()
        result['actual_attention'] = model.config._attn_implementation
        print('实际注意力实现：', result['actual_attention'], flush=True)
        print('缺失权重键：', loading.get('missing_keys', []), flush=True)
        print('额外权重键：', loading.get('unexpected_keys', []), flush=True)
        bad = []
        with torch.inference_mode():
            for name, parameter in model.named_parameters():
                if parameter.is_floating_point():
                    count = int((~torch.isfinite(parameter)).sum().item())
                    if count:
                        bad.append({'name': name, 'nonfinite_count': count})
        result['nonfinite_parameters'] = bad
        print('含NaN/Inf的权重张量数：', len(bad), flush=True)
        if bad:
            print('前10项：', bad[:10], flush=True)
        ids = torch.tensor([row['prompt_token_ids']], dtype=torch.long, device='cuda')
        mask = torch.ones_like(ids)

        def inspect_scores(scores):
            scores = scores.detach().float().reshape(-1)
            info = {'count': scores.numel(), 'nan': int(torch.isnan(scores).sum().item()),
                    'inf': int(torch.isinf(scores).sum().item()),
                    'all_finite': bool(torch.isfinite(scores).all().item())}
            if info['all_finite']:
                values, indices = torch.topk(scores, 5)
                info['top5'] = [{'id': i, 'text': tokenizer.decode([i], skip_special_tokens=False), 'score': v}
                                for i, v in zip(indices.tolist(), values.tolist())]
            return info

        with torch.inference_mode():
            output = model(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
        result['direct_last_logits'] = inspect_scores(output.logits[0, -1])
        del output
        print('直接前向末位置logits：', result['direct_last_logits'], flush=True)
        # One new token only: exposes the initial cached-generation path without
        # repeatedly selecting tokens from invalid scores.
        generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=1,
                                      eos_token_id=[151645, 151643], pad_token_id=151643,
                                      use_cache=True, return_dict_in_generate=True,
                                      output_scores=True, output_logits=True)
        with torch.inference_mode():
            output = model.generate(input_ids=ids, attention_mask=mask, generation_config=generation)
        result['generate_raw_logits'] = inspect_scores(output.logits[0][0])
        result['generate_processed_scores'] = inspect_scores(output.scores[0][0])
        result['generate_first_token_id'] = int(output.sequences[0, -1].item())
        result['generate_first_token_text'] = tokenizer.decode([result['generate_first_token_id']], skip_special_tokens=False)
        print('generate原始logits：', result['generate_raw_logits'], flush=True)
        print('generate处理后分数：', result['generate_processed_scores'], flush=True)
        print('generate首token：', result['generate_first_token_id'], repr(result['generate_first_token_text']), flush=True)
        result['status'] = 'diagnostic_completed'
    except Exception as error:
        result['status'] = 'error'
        result['error'] = str(error)
        result['traceback'] = traceback.format_exc()
        print(result['traceback'], flush=True)
        save(folder / 'diagnostic.json', result)
        raise
    save(folder / 'diagnostic.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=Path('/root/rivermind-data/models/qwen-hf'))
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.variant:
        worker(args)
        return
    if not (args.model_dir / 'config.json').is_file() or not args.cases.is_file():
        raise FileNotFoundError('Missing local source model or recorded cases')
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / 'inputs.json', {
        'model_dir': str(args.model_dir.resolve()), 'model_config': json.loads((args.model_dir / 'config.json').read_text()),
        'cases_sha256': hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'purpose': 'Diagnostic only; no model files or software versions are changed',
    })
    results = []
    for name in VARIANTS:
        print('\n===', name, '===', flush=True)
        with (args.output / (name + '.log')).open('w', encoding='utf-8') as log:
            command = [sys.executable, '-u', str(Path(__file__).resolve()),
                       '--model-dir', str(args.model_dir.resolve()), '--cases', str(args.cases.resolve()),
                       '--output', str((args.output / name).resolve()), '--variant', name]
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as child:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                status = child.wait()
        path = args.output / name / 'diagnostic.json'
        results.append({'variant': name, 'exit_code': status,
                        'diagnostic': json.loads(path.read_text()) if path.exists() else None})
    save(args.output / 'comparison.json', results)
    print('\n结果目录：', args.output, flush=True)
    print('本轮仅诊断首次前向与首token，不能替代八题正式源模型对照。', flush=True)


if __name__ == '__main__':
    main()
