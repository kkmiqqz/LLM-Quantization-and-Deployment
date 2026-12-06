"""Compare existing Hugging Face FP16 source weights with saved Jetson ORT cases.

Run on the RTX 3090 server, with its existing PyTorch/Transformers environment.
No model download. This is a functional comparison, not a speed benchmark.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=Path('/root/rivermind-data/models/qwen-hf'))
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not (args.model_dir / 'config.json').is_file():
        raise FileNotFoundError(f'Source model directory is missing: {args.model_dir}')
    records = json.loads(args.cases.read_text(encoding='utf-8'))
    if len(records) != 8 or len({row['id'] for row in records}) != 8:
        raise ValueError('Expected the eight saved cases from the Jetson validation run')
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this Python environment')
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    # Reuse the recorded input IDs and verify source-tokenizer consistency first.
    for row in records:
        actual = tokenizer.encode(row['prompt'], add_special_tokens=False)
        if actual != row['prompt_token_ids']:
            raise RuntimeError(f"Source tokenizer differs from saved ORT input: {row['id']}")
    print('Python:', sys.executable, flush=True)
    print('PyTorch:', torch.__version__, '| Transformers:', transformers.__version__, flush=True)
    print('Loading existing local FP16 source weights:', args.model_dir, flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), torch_dtype=torch.float16,
        attn_implementation='sdpa', local_files_only=True,
    ).to('cuda').eval()
    actual_attention = model.config._attn_implementation
    print("实际注意力实现:", actual_attention, flush=True)
    if actual_attention != "sdpa":
        raise RuntimeError("实际后端不是 SDPA，停止运行")

    def check_logits(module, inputs, logits):
        if not bool(torch.isfinite(logits[:, -1, :]).all().item()):
            raise RuntimeError("末位置 logits 出现 NaN/Inf，停止生成")

    model.lm_head.register_forward_hook(check_logits)
    print("逐步 logits 有限性检查：已启用", flush=True)

    metadata = {
        'created': datetime.datetime.now().astimezone().isoformat(),
        'python': sys.executable, 'torch': torch.__version__, 'transformers': transformers.__version__,
        'gpu': torch.cuda.get_device_name(0), 'model_dir': str(args.model_dir.resolve()),
        'config': model.config.to_dict(), 'dtype': str(next(model.parameters()).dtype),
        'attention_implementation': 'sdpa', 'sampling': 'greedy', 'max_new_tokens': 64,
        'same_recorded_prompt_token_ids': True, 'fresh_kv_each_request': True,
        'cases_sha256': hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        'scope': 'Functional comparison only; not a speed or numerical-equivalence benchmark',
    }
    (args.output / 'run_info.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    generation = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=64,
        eos_token_id=[151645, 151643], pad_token_id=151643, use_cache=True,
    )
    print('Source config name:', getattr(model.config, '_name_or_path', ''), flush=True)
    compared = []
    for row in records:
        ids = torch.tensor([row['prompt_token_ids']], dtype=torch.long, device='cuda')
        with torch.inference_mode():
            result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=generation)
        generated = result[0, ids.shape[1]:].tolist()
        answer = tokenizer.decode(generated, skip_special_tokens=True)
        record = {
            'id': row['id'], 'question': row['question'], 'prompt': row['prompt'],
            'prompt_token_ids': row['prompt_token_ids'], 'expected': row['expected'],
            'hf_generated_token_ids': generated, 'hf_answer': answer,
            'ort_generated_token_ids': row['generated_token_ids'], 'ort_answer': row['answer'],
            'same_generated_token_ids': generated == row['generated_token_ids'],
            'hf_finish_reason': 'eos' if generated and generated[-1] in (151645, 151643) else 'length',
        }
        compared.append(record)
        (args.output / (row['id'] + '.json')).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"\n{row['id']} | token完全一致={record['same_generated_token_ids']}", flush=True)
        print('HF :', answer, flush=True)
        print('ORT:', row['answer'], flush=True)
    summary = {'same_output_cases': sum(row['same_generated_token_ids'] for row in compared),
               'case_count': len(compared), 'cases': compared}
    (args.output / 'comparison.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"\nHF与ORT输出token完全一致：{summary['same_output_cases']}/8", flush=True)
    print('差异需要结合回答语义判断；跨框架的token不一致本身不等于导出错误。', flush=True)
    print('结果目录：', args.output, flush=True)


if __name__ == '__main__':
    main()
