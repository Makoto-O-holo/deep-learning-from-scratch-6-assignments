"""CodeBot 3 モデル（pretrain / SFT / GRPO）の同一条件評価。

実行例:
    python experiments/src/evaluate.py --group group1 --run-id main_20261217

出力は experiments/results/<group>/<run_id>/ 以下に実行ごとに保存する:
    config.json                 実験設定・評価指標の定義
    env.json                    実行環境・git コミット・モデル/データの SHA256
    loss_items_<model>.jsonl    項目ごとの損失
    tinycodes_window_losses_<model>.npy  窓ごとの損失
    generations_<model>.jsonl   プロンプトごとの生成結果と判定
    metrics.json                集計結果
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

GEN_SETS_ADDITION = ["addition_in81", "addition_ood"]
GEN_SETS_CODE = ["code_in_output14", "code_in_sampled60", "code_template_ood", "code_ood"]
SET_FILES = {
    "addition_in81": "addition_in81.json",
    "addition_ood": "addition_ood.json",
    "code_in_output14": "code_in_output14.json",
    "code_in_sampled60": "code_in_sampled60.json",
    "code_template_ood": "code_template_ood.json",
    "code_ood": "code_ood.json",
}


# ---------------------------------------------------------------------------
# 環境・設定の記録
# ---------------------------------------------------------------------------
def git_info() -> dict:
    info = {"commit": None, "branch": None, "dirty_files": []}
    cmds = {
        "commit": ["git", "-c", f"safe.directory={C.ROOT}", "rev-parse", "HEAD"],
        "branch": ["git", "-c", f"safe.directory={C.ROOT}", "rev-parse", "--abbrev-ref", "HEAD"],
        "dirty_files": ["git", "-c", f"safe.directory={C.ROOT}", "status", "--porcelain"],
    }
    for key, cmd in cmds.items():
        try:
            out = subprocess.run(cmd, cwd=C.ROOT, capture_output=True, text=True, timeout=30)
            if out.returncode == 0:
                text = out.stdout.strip()
                info[key] = [line for line in text.splitlines() if line] if key == "dirty_files" else text
        except Exception as e:  # noqa: BLE001
            info[key] = f"error: {e}"
    return info


def collect_env() -> dict:
    import regex

    return {
        "timestamp": datetime.now().astimezone().isoformat(),
        "platform": platform.platform(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "numpy_version": np.__version__,
        "regex_version": regex.__version__,
        "cpu_count_logical": os.cpu_count(),
        "processor": platform.processor(),
        "device_used": "cpu",
        "git": git_info(),
        "model_sha256": {
            k: C.sha256_file(C.CODEBOT_DIR / f) for k, f in C.MODEL_FILES.items()
        },
        "tokenizer_sha256": C.sha256_file(C.TOKENIZER_PATH),
        "dataset_manifest_sha256": C.sha256_file(C.DATA_DIR / "manifest.json"),
        "script_sha256": {
            p.name: C.sha256_file(p) for p in sorted((C.ROOT / "experiments" / "src").glob("*.py"))
        },
    }


def build_config(args, run_dir: Path) -> dict:
    return {
        "run_id": args.run_id,
        "group": args.group,
        "created_at": datetime.now().astimezone().isoformat(),
        "global_seed": C.GLOBAL_SEED,
        "sample_seeds": C.SAMPLE_SEEDS,
        "generation": {
            "prompt_template": C.PROMPT_TEMPLATE,
            "greedy_temperature": C.GREEDY_TEMPERATURE,
            "sampling_temperature": C.TEMPERATURE_SAMPLE,
            "max_new_tokens": C.MAX_NEW_TOKENS,
            "seed_rule": "各 (プロンプト, シード) の生成前に torch.manual_seed(seed) を設定。貪欲法は乱数不使用。",
            "stop_rule": "end_token_id を生成したら終了。上限に達した場合は max_new_tokens で打ち切り。",
            "n_sampling_runs_per_prompt": len(C.SAMPLE_SEEDS),
        },
        "loss": {
            "tinycodes": "tiny_codes.bin の非重複 256 トークン窓すべて（入力 256→正解 256、窓ごとに平均 CE）",
            "response_masked": "ch03/03_sft.py と同一のチャット形式。プロンプトは -100 でマスクし、応答トークン（EOS 含む）のみ CE",
            "batch_size": C.LOSS_BATCH_SIZE,
            "tiny_context_len": C.TINY_CONTEXT_LEN,
        },
        "metrics": {
            "addition_accuracy": "応答中の最後の整数（正規表現 -?\\d+）が答えと一致した割合。GRPO の報酬関数と同じ抽出規則。分母は全プロンプト。",
            "addition_strict": "応答（前後空白除去）が答えの数字のみと一致した割合。",
            "syntax_valid": "応答のコードを compile(..., 'exec') に通して成功した割合。空応答は不正解（分母に含む）。",
            "code_extraction": "```...``` フェンスがあれば最初のフェンスの中身、なければ応答全文（前後空白除去）。",
            "exact_match_code": "応答（前後空白除去）が参照応答（前後空白除去）と完全一致した割合。",
            "sampled_summary": "5 シードそれぞれの正答率の平均±不偏標準偏差（ddof=1）。併せて全プロンプト×全シードのプール正答率と Wilson 95% CI を報告。",
        },
        "models": list(args.models),
        "device": args.device,
        "datasets": {k: str((C.DATA_DIR / v).relative_to(C.ROOT)) for k, v in SET_FILES.items()},
        "sft_all_items": C.SFT_JSON_PATH.name,
    }


# ---------------------------------------------------------------------------
# 集計
# ---------------------------------------------------------------------------
def _mean(values):
    return float(np.mean(values)) if values else float("nan")


def _rate_block(rows, flag: str) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if r[flag])
    lo, hi = C.wilson_interval(k, n)
    return {
        "n": n,
        "k": k,
        "rate": k / n if n else float("nan"),
        "wilson95_low": lo,
        "wilson95_high": hi,
    }


def summarize_addition_run(rows) -> dict:
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    lo, hi = C.wilson_interval(correct, n)
    strict = sum(1 for r in rows if r["strict_exact"])
    has_int = sum(1 for r in rows if r["pred"] is not None)
    eos = sum(1 for r in rows if r["hit_eos"])
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else float("nan"),
        "wilson95_low": lo,
        "wilson95_high": hi,
        "strict_exact": strict,
        "strict_exact_rate": strict / n if n else float("nan"),
        "integer_response_rate": has_int / n if n else float("nan"),
        "eos_rate": eos / n if n else float("nan"),
        "mean_new_tokens": _mean([r["n_new_tokens"] for r in rows]),
    }


def summarize_code_run(rows) -> dict:
    n = len(rows)
    valid = sum(1 for r in rows if r["syntax_valid"])
    lo, hi = C.wilson_interval(valid, n)
    empty = sum(1 for r in rows if r["empty"])
    fenced = sum(1 for r in rows if r["fenced"])
    exact = sum(1 for r in rows if r["exact_match"])
    eos = sum(1 for r in rows if r["hit_eos"])
    return {
        "n": n,
        "syntax_valid": valid,
        "syntax_valid_rate": valid / n if n else float("nan"),
        "wilson95_low": lo,
        "wilson95_high": hi,
        "empty": empty,
        "empty_rate": empty / n if n else float("nan"),
        "fenced": fenced,
        "fenced_rate": fenced / n if n else float("nan"),
        "exact_match": exact,
        "exact_match_rate": exact / n if n else float("nan"),
        "eos_rate": eos / n if n else float("nan"),
        "mean_new_tokens": _mean([r["n_new_tokens"] for r in rows]),
        "mean_response_chars": _mean([len(r["response"]) for r in rows]),
    }


def summarize_sampled(rows, summarizer, seed_key="seed") -> dict:
    """rows は全シード分（各シード N 件）。シードごとに要約し、平均±SD を返す。"""
    seeds = []
    for r in rows:
        if r[seed_key] not in seeds:
            seeds.append(r[seed_key])
    per_seed = []
    for s in seeds:
        sub = [r for r in rows if r[seed_key] == s]
        blk = summarizer(sub)
        blk["seed"] = s
        per_seed.append(blk)
    out = {"n_runs": len(seeds), "seeds": seeds, "per_seed": per_seed}
    for key in ["accuracy", "strict_exact_rate", "integer_response_rate", "syntax_valid_rate",
                "empty_rate", "fenced_rate", "exact_match_rate", "eos_rate", "mean_new_tokens",
                "mean_response_chars"]:
        vals = [b[key] for b in per_seed if key in b]
        if vals:
            m, sd = C.mean_std(vals)
            out[f"{key}_mean"] = m
            out[f"{key}_sd"] = sd
            out[f"{key}_min"] = float(min(vals))
            out[f"{key}_max"] = float(max(vals))
    # プール集計
    if "correct" in per_seed[0]:
        pooled_k = sum(b["correct"] for b in per_seed)
        pooled_n = sum(b["n"] for b in per_seed)
        lo, hi = C.wilson_interval(pooled_k, pooled_n)
        out.update({"pooled_correct": pooled_k, "pooled_total": pooled_n,
                    "pooled_accuracy": pooled_k / pooled_n if pooled_n else float("nan"),
                    "pooled_wilson95_low": lo, "pooled_wilson95_high": hi})
    else:
        pooled_k = sum(b["syntax_valid"] for b in per_seed)
        pooled_n = sum(b["n"] for b in per_seed)
        lo, hi = C.wilson_interval(pooled_k, pooled_n)
        out.update({"pooled_syntax_valid": pooled_k, "pooled_total": pooled_n,
                    "pooled_syntax_valid_rate": pooled_k / pooled_n if pooled_n else float("nan"),
                    "pooled_wilson95_low": lo, "pooled_wilson95_high": hi})
    return out


def summarize_addition_set(rows) -> dict:
    greedy = [r for r in rows if r["run_type"] == "greedy"]
    sampled = [r for r in rows if r["run_type"] != "greedy"]
    out = {
        "greedy": summarize_addition_run(greedy),
        "sampled": summarize_sampled(sampled, summarize_addition_run),
        "by_category": {},
    }
    cats = []
    for r in rows:
        if r["category"] not in cats:
            cats.append(r["category"])
    for cat in cats:
        cr = [r for r in rows if r["category"] == cat]
        g = [r for r in cr if r["run_type"] == "greedy"]
        s = [r for r in cr if r["run_type"] != "greedy"]
        sb = summarize_sampled(s, summarize_addition_run)
        out["by_category"][cat] = {
            "n": len(g),
            "greedy_correct": sum(1 for r in g if r["correct"]),
            "greedy_accuracy": sum(1 for r in g if r["correct"]) / len(g) if g else float("nan"),
            "sampled_accuracy_mean": sb.get("accuracy_mean"),
            "sampled_accuracy_sd": sb.get("accuracy_sd"),
            "greedy_strict_exact": sum(1 for r in g if r["strict_exact"]),
            "greedy_wrong_examples": [
                {"instruction": r["instruction"], "response": r["response"], "pred": r["pred"], "answer": r["answer"]}
                for r in g if not r["correct"]
            ][:5],
        }
    return out


def summarize_code_set(rows) -> dict:
    greedy = [r for r in rows if r["run_type"] == "greedy"]
    sampled = [r for r in rows if r["run_type"] != "greedy"]
    return {
        "greedy": summarize_code_run(greedy),
        "sampled": summarize_sampled(sampled, summarize_code_run),
    }


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="group1", help="班名（results/<group>/ 以下に保存）")
    parser.add_argument("--run-id", default=None, help="実行 ID（省略時は日時）")
    parser.add_argument("--models", nargs="+", default=["pretrain", "sft", "grpo"], choices=list(C.MODEL_FILES))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.run_id is None:
        args.run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    run_dir = C.RESULTS_DIR / args.group / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    # 以降の標準出力をコンソールと run_dir/run.log の両方に書く（実行ごとのログ）
    class _Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()
            return len(data)

        def flush(self):
            for s in self.streams:
                s.flush()

    _log = open(run_dir / "run.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _log)

    C.set_global_seed(C.GLOBAL_SEED)

    env = collect_env()
    config = build_config(args, run_dir)
    C.write_json(run_dir / "env.json", env)
    C.write_json(run_dir / "config.json", config)
    print(f"[setup] run_dir={run_dir}")
    print(f"[setup] torch={env['torch_version']} device={args.device} git={env['git']['commit']}")

    manifest = C.read_json(C.DATA_DIR / "manifest.json")
    datasets = {name: C.read_json(C.DATA_DIR / fname) for name, fname in SET_FILES.items()}
    sft = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
    tokenizer = C.load_tokenizer()
    tokens = np.fromfile(C.TINY_BIN_PATH, dtype=np.uint16).astype(np.int64)
    assert int(tokens.max()) < 1000, tokens.max()
    print(f"[setup] TinyCodes tokens={len(tokens):,}, SFT items={len(sft)}")

    # 生成時のコンテキスト切り捨てが起きないことを確認（プロンプト長 + 上限 <= 256）
    max_prompt_tokens = {}
    for name, items in datasets.items():
        kind = "addition" if name.startswith("addition") else "code"
        lengths = [len(tokenizer.encode(C.format_prompt(x["instruction"]))) for x in items]
        max_prompt_tokens[name] = max(lengths)
        assert max(lengths) + C.MAX_NEW_TOKENS[kind] <= 256, (name, max(lengths))
    config["max_prompt_tokens"] = max_prompt_tokens
    C.write_json(run_dir / "config.json", config)

    metrics = {
        "run_id": args.run_id,
        "group": args.group,
        "created_at": config["created_at"],
        "models": {},
    }

    for model_key in args.models:
        t_model = time.time()
        print(f"\n===== model={model_key} =====", flush=True)
        model = C.load_model(model_key, device=args.device)
        model_metrics = {}

        # ---- 1. TinyCodes 損失 ----
        t0 = time.time()
        win_losses, per_win = C.tinycodes_window_losses(model, tokens, C.LOSS_BATCH_SIZE)
        np.save(run_dir / f"tinycodes_window_losses_{model_key}.npy", win_losses)
        model_metrics["tinycodes_loss"] = C.summarize_window_losses(win_losses, per_win)
        print(f"[{model_key}] tinycodes loss: nll={model_metrics['tinycodes_loss']['nll_nats_per_token']:.4f} "
              f"ppl={model_metrics['tinycodes_loss']['ppl']:.2f} sd={model_metrics['tinycodes_loss']['window_sd']:.3f} "
              f"({win_losses.size} windows, {time.time()-t0:.1f}s)", flush=True)

        # ---- 2. 教師強制損失（SFT 全件 + 評価セット） ----
        loss_items_rows = []
        model_metrics["loss_sets"] = {}
        sft_items = [
            {"id": f"sft_{i:04d}", "prompt": C.format_prompt(x["instruction"]), "response": x["response"]}
            for i, x in enumerate(sft)
        ]
        t0 = time.time()
        rows = C.response_token_losses(model, tokenizer, sft_items)
        model_metrics["loss_sets"]["sft_all"] = C.summarize_item_losses(rows)
        for r in rows:
            loss_items_rows.append({"set": "sft_all", "model": model_key, **r})
        print(f"[{model_key}] loss sft_all: pooled={model_metrics['loss_sets']['sft_all']['pooled_nll_nats_per_token']:.4f} "
              f"item_sd={model_metrics['loss_sets']['sft_all']['item_sd_nll']:.3f} ({time.time()-t0:.1f}s)", flush=True)
        for name, items in datasets.items():
            t0 = time.time()
            eval_items = [
                {"id": x["id"], "prompt": C.format_prompt(x["instruction"]), "response": x["reference_response"]}
                for x in items
            ]
            rows = C.response_token_losses(model, tokenizer, eval_items)
            model_metrics["loss_sets"][name] = C.summarize_item_losses(rows)
            for r in rows:
                loss_items_rows.append({"set": name, "model": model_key, **r})
            print(f"[{model_key}] loss {name}: pooled={model_metrics['loss_sets'][name]['pooled_nll_nats_per_token']:.4f} "
                  f"item_sd={model_metrics['loss_sets'][name]['item_sd_nll']:.3f} ({time.time()-t0:.1f}s)", flush=True)
        with open(run_dir / f"loss_items_{model_key}.jsonl", "w", encoding="utf-8") as f:
            for r in loss_items_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # ---- 3. 生成評価 ----
        gen_rows_all = []
        t0 = time.time()
        for name in GEN_SETS_ADDITION + GEN_SETS_CODE:
            items = datasets[name]
            is_add = name in GEN_SETS_ADDITION
            kind = "addition" if is_add else "code"
            max_new = C.MAX_NEW_TOKENS[kind]
            runs = [("greedy", 0.0, None)] + [(f"sample_seed{seed}", C.TEMPERATURE_SAMPLE, seed) for seed in C.SAMPLE_SEEDS]
            for run_type, temperature, seed in runs:
                for x in items:
                    prompt = C.format_prompt(x["instruction"])
                    res = C.generate_with_info(model, tokenizer, prompt, max_new, temperature, seed=seed)
                    resp = res["response"]
                    row = {
                        "model": model_key, "set": name, "id": x["id"], "category": x["category"],
                        "instruction": x["instruction"], "run_type": run_type, "temperature": temperature,
                        "seed": seed, "response": resp, "n_new_tokens": res["n_new_tokens"],
                        "prompt_tokens": res["prompt_tokens"], "hit_eos": res["hit_eos"],
                        "stopped_by": res["stopped_by"],
                    }
                    if is_add:
                        pred = C.parse_answer(resp)
                        row.update({
                            "answer": x["answer"], "pred": pred, "correct": pred == x["answer"],
                            "strict_exact": C.is_strict_answer(resp, x["answer"]),
                        })
                    else:
                        code, fenced = C.extract_code(resp)
                        row.update({
                            "fenced": fenced,
                            "syntax_valid": C.is_valid_python(code),
                            "empty": len(resp.strip()) == 0,
                            "exact_match": resp.strip() == x["reference_response"].strip(),
                        })
                    gen_rows_all.append(row)
            print(f"[{model_key}] generated {name}: {len(items)} prompts x {len(runs)} runs ({time.time()-t0:.1f}s elapsed)", flush=True)

        with open(run_dir / f"generations_{model_key}.jsonl", "w", encoding="utf-8") as f:
            for r in gen_rows_all:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        model_metrics["addition"] = {}
        for name in GEN_SETS_ADDITION:
            rows = [r for r in gen_rows_all if r["set"] == name]
            model_metrics["addition"][name] = summarize_addition_set(rows)
        model_metrics["code"] = {}
        for name in GEN_SETS_CODE:
            rows = [r for r in gen_rows_all if r["set"] == name]
            model_metrics["code"][name] = summarize_code_set(rows)

        metrics["models"][model_key] = model_metrics
        C.write_json(run_dir / "metrics.json", metrics)

        g = model_metrics["addition"]["addition_in81"]["greedy"]
        gs = model_metrics["addition"]["addition_in81"]["sampled"]
        o = model_metrics["addition"]["addition_ood"]["greedy"]
        print(f"[{model_key}] DONE in {time.time()-t_model:.1f}s | add81 greedy={g['correct']}/{g['n']} "
              f"sampled={gs['accuracy_mean']:.3f}±{gs['accuracy_sd']:.3f} | addOOD greedy={o['correct']}/{o['n']}", flush=True)
        del model

    C.write_json(run_dir / "metrics.json", metrics)
    print(f"\n[done] metrics -> {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
