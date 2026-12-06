        if actual != expected:
            raise RuntimeError("Arithmetic functional gate failed; timing aborted")
    rows = []
    for batch_size in info["batch_order"]:
        warmup = generate(prompt_ids, batch_size)
        reference_ids = warmup["requests"][0]["generated_token_ids"]
        warmup["phase"] = "warmup"
        rows.append(warmup)
        save(args.output / "samples.json", rows)
        print(f"batch={batch_size} | 预热完成 | 输出长度="
              f"{[len(r['generated_token_ids']) for r in warmup['requests']]}", flush=True)
        for repeat in range(1, 6):
            row = generate(prompt_ids, batch_size)
            row.update(phase="formal", repeat=repeat,
                       matches_first_warmup=all(r["generated_token_ids"] == reference_ids
                                               for r in row["requests"]))
            rows.append(row)
            save(args.output / "samples.json", rows)
            print(f"batch={batch_size} | 正式{repeat} | 整批={row['wall_seconds']*1000:.2f} ms"
                  f" | 输出={row['output_tokens']} token"
                  f" | 端到端输出吞吐={row['output_tokens']/row['wall_seconds']:.2f} tok/s"
                  f" | 与预热一致={row['matches_first_warmup']}", flush=True)
    summary = {str(bs): summarize([row for row in rows
                                  if row["phase"] == "formal" and row["batch_size"] == bs])
               for bs in (1, 4)}
    save(args.output / "summary.json", summary)
    gpu_snapshot(args.output / "nvidia_smi_after.txt")


def orchestrate(args):
    shutil.copy2(Path(__file__).resolve(), args.output / Path(__file__).name)
    order = list(CONFIGS) + list(reversed(CONFIGS))
    manifest = {"order": order, "timing_scope": __doc__, "runs": []}
    save(args.output / "manifest.json", manifest)
    for index, config in enumerate(order):
        pass_number = 1 if index < 4 else 2
        name = f"{index+1:02d}_{config}"
        output = args.output / name
        command = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--config", config, "--pass-number", str(pass_number),
                   "--hf-dir", str(args.hf_dir), "--awq-dir", str(args.awq_dir),
                   "--output", str(output)]
        print(f"\n=== {index+1}/8：{config}，第{pass_number}轮 ===", flush=True)
        with (args.output / f"{name}_console.log").open("w") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            status = process.wait()
        manifest["runs"].append({"name": name, "config": config,
                                 "pass_number": pass_number, "returncode": status})
        save(args.output / "manifest.json", manifest)
        if status:
            raise RuntimeError(f"{name} failed; preserve this result directory")

    combined = {}
    token_sets = {}
    for config in CONFIGS:
        formal = []
        for run in manifest["runs"]:
            if run["config"] == config:
                formal += [row for row in json.loads((args.output / run["name"] / "samples.json").read_text())
                           if row["phase"] == "formal"]
        combined[config] = {str(bs): summarize([row for row in formal if row["batch_size"] == bs])
                            for bs in (1, 4)}
        token_sets[config] = {tuple(r["generated_token_ids"]) for row in formal for r in row["requests"]}
    reference = token_sets["awq_eager"]
    agreement = {config: token_sets[config] == reference and len(reference) == 1
                 for config in CONFIGS}
    save(args.output / "comparison.json", {
        "scope": __doc__, "configurations": combined,
        "all_formal_token_ids_match_awq_eager": agreement,
        "note": "Different output lengths must be considered when comparing source FP16 and AWQ."
    })
    print("\n正式汇总（每配置两次独立加载，每批大小共10次正式测量）：", flush=True)
    for config, batches in combined.items():
        for bs, row in batches.items():
            print(f"{config:13s} batch={bs} | 整批={row['wall_ms_mean']:.2f}"
                  f" ± {row['wall_ms_sample_std']:.2f} ms"
                  f" | 端到端输出吞吐={row['output_tokens_per_second']:.2f} tok/s"
                  f" | 单请求输出长度={row['output_lengths_per_request']}", flush=True)
    print("正式输出token均与AWQ Eager一致：", agreement, flush=True)
    print("结果目录：", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-hf"))
    parser.add_argument("--awq-dir", type=Path, default=Path("/root/rivermind-data/models/qwen-awq-tiedfix"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", choices=list(CONFIGS), help=argparse.SUPPRESS)
    parser.add_argument("--pass-number", type=int, choices=(1, 2), default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.hf_dir = args.hf_dir.resolve(strict=True)
    args.awq_dir = args.awq_dir.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        worker(args) if args.config else orchestrate(args)
    except BaseException:
        (args.output / "error.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
