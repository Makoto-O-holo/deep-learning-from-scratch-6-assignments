"""課題2: 評価用 15 問を除いて SFT・GRPO をやり直す学習スクリプト。

公式コード ch03/03_sft.py, ch03/09_grpo.py の設定・損失・更新をそのまま踏襲し、
GPU で現実的な時間にするため「同一長プロンプトのグループ生成」をバッチ化した。
（バッチ化は生成の分布を変えない。貪欲法で公式 generate と一致することをテストで確認）

使用例:
  python train_gen.py --mode sft  --group main --run-id seed20261217_sft --seed 20261217
  python train_gen.py --mode grpo --group main --run-id seed20261217_official \
      --seed 20261217 --reward official --sft-checkpoint <path>/model_sft_split.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "src"))
sys.path.insert(0, str(ROOT))
import common as C  # noqa: E402
from codebot.model import GPT  # noqa: E402
from codebot.tokenizer import BPETokenizer  # noqa: E402

SPLIT_PATH = ROOT / "experiments" / "experiment2" / "data" / "split.json"
RESULTS_ROOT = ROOT / "experiments" / "experiment2" / "results"
INT_RE = re.compile(r"-?\d+")


# ---------------------------------------------------------------------------
# 課題2の評価セット（split.json から生成）
# ---------------------------------------------------------------------------
def load_split(path: Path = SPLIT_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def eval_instruction_set(split: dict) -> set[str]:
    return {x["instruction"] for x in split["eval"]}


# ---------------------------------------------------------------------------
# SFT（ch03/03_sft.py の SFTDataset を分割に対応させたもの）
# ---------------------------------------------------------------------------
class SFTDatasetSplit(Dataset):
    def __init__(self, sft_items: list[dict], eval_instructions: set[str], tokenizer, context_len: int = 256):
        self.samples = []
        self.kept_indices = []
        self.removed_instructions = []
        for idx, item in enumerate(sft_items):
            if item["instruction"] in eval_instructions:
                self.removed_instructions.append(item["instruction"])
                continue
            self.kept_indices.append(idx)
            ids, labels = self._create_sample(item["instruction"], item["response"], tokenizer)
            pad_len = context_len - len(ids)
            if pad_len > 0:
                ids = ids + [0] * pad_len
                labels = labels + [-100] * pad_len
            elif pad_len < 0:
                ids = ids[:context_len]
                labels = labels[:context_len]
            self.samples.append((ids, labels))

    @staticmethod
    def _create_sample(instruction: str, response: str, tokenizer):
        prompt = C.format_prompt(instruction)
        prompt_ids = tokenizer.encode(prompt)
        response_ids = tokenizer.encode(f"{response}<|endoftext|>")
        ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids
        ids = ids[:-1]
        labels = labels[1:]
        return ids, labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids, labels = self.samples[idx]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


# ---------------------------------------------------------------------------
# 報酬関数（official は ch03/09_grpo.py の calculate_reward と同一）
# ---------------------------------------------------------------------------
def calculate_reward(gt: int, response: str, variant: str = "official") -> float:
    try:
        if variant == "official":
            matches = INT_RE.findall(response)
            if matches:
                predicted = int(matches[-1])
                return 1.0 if predicted == gt else 0.0
            return 0.0
        if variant == "strict":
            return 1.0 if response.strip() == str(int(gt)) else 0.0
        if variant == "format_only":
            return 1.0 if INT_RE.search(response) is not None else 0.0
        raise ValueError(f"unknown reward variant: {variant}")
    except Exception:
        return 0.0


def grade_response(gt: int, response: str) -> dict:
    """採点方法（全水準共通）: 最後の整数一致・厳密一致・整数の有無。"""
    matches = INT_RE.findall(response)
    pred = int(matches[-1]) if matches else None
    return {
        "pred": pred,
        "correct": pred == gt,
        "strict_exact": response.strip() == str(int(gt)),
        "has_integer": bool(matches),
    }


# ---------------------------------------------------------------------------
# バッチ生成（公式 codebot.utils.generate と同じ停止条件・サンプリング規則）
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_groups_batched(
    model,
    tokenizer,
    prompts: list[str],
    group_size: int,
    temperature: float,
    max_new_tokens: int,
    generator: torch.Generator | None = None,
    max_context_len: int | None = None,
) -> tuple[list[str], dict]:
    """prompts の各要素を group_size 回生成する。

    返り値: (responses, info)
    - responses は「prompts の順 × group_size」の長さ。各要素はプロンプトより後ろの文字列。
    - 公式 generate と同じく end_token_id を生成したらその系列を終了し、EOS は文字列に含めない。
    - 全プロンプトのトークン列長が等しいことを前提にする（GRPO の学習プロンプトは全て 22 トークン）。
    """
    if max_context_len is None:
        max_context_len = model.max_context_len
    model.eval()
    device = next(model.parameters()).device
    encoded = [tokenizer.encode(p) for p in prompts]
    lengths = {len(x) for x in encoded}
    if len(lengths) != 1:
        raise ValueError(f"all prompts must have equal token length, got {sorted(lengths)}")
    L = encoded[0].__len__()
    if L + max_new_tokens > max_context_len:
        raise ValueError("prompt + max_new_tokens exceeds context length")
    prompt_t = torch.tensor(encoded, dtype=torch.long, device=device)  # (P, L)
    B = len(prompts) * group_size
    ids = prompt_t.repeat_interleave(group_size, dim=0)  # (B, L)
    cur_rows = torch.arange(B, device=device)
    gen_tokens: list[list[int]] = [[] for _ in range(B)]
    hit_eos = [False] * B
    if generator is not None and generator.device != device:
        generator = torch.Generator(device=device).manual_seed(int(generator.seed()))

    for _ in range(max_new_tokens):
        if cur_rows.numel() == 0:
            break
        logits = model(ids)[:, -1, :]
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        next_list = next_id.squeeze(1).tolist()
        row_list = cur_rows.tolist()
        keep_rows, keep_pos, keep_tokens = [], [], []
        for pos, (row, tokid) in enumerate(zip(row_list, next_list)):
            if tokid == tokenizer.end_token_id:
                hit_eos[row] = True
            else:
                gen_tokens[row].append(tokid)
                keep_rows.append(row)
                keep_pos.append(pos)   # 現在の ids（アクティブ行のみ）内の位置
                keep_tokens.append(tokid)
        if not keep_rows:
            break
        cur_rows = torch.tensor(keep_rows, dtype=torch.long, device=device)
        sel = torch.tensor(keep_pos, dtype=torch.long, device=device)
        ids = torch.cat([ids[sel], torch.tensor(keep_tokens, dtype=torch.long, device=device).unsqueeze(1)], dim=1)

    responses = []
    n_new = [len(x) for x in gen_tokens]
    for row in range(B):
        p_idx = row // group_size
        full_ids = encoded[p_idx] + gen_tokens[row]
        text = tokenizer.decode(full_ids)
        prompt = prompts[p_idx]
        if not text.startswith(prompt):
            raise AssertionError("decoded text does not start with prompt")
        responses.append(text[len(prompt):])
    truncated = sum(1 for i in range(B) if not hit_eos[i])
    info = {
        "batch_size": B,
        "hit_eos": hit_eos,
        "n_new_tokens": n_new,
        "max_new_tokens_hit": truncated,
        "mean_new_tokens": float(np.mean(n_new)) if n_new else 0.0,
    }
    return responses, info


# ---------------------------------------------------------------------------
# GRPO（ch03/09_grpo.py と同一の前処理・損失）
# ---------------------------------------------------------------------------
def grpo_get_batch(tokenizer, prompts: list[str], responses: list[str], device: str):
    all_ids, all_masks = [], []
    for prompt, response in zip(prompts, responses):
        prompt_ids = tokenizer.encode(prompt)
        response_ids = tokenizer.encode(response)
        ids = prompt_ids + response_ids
        mask = [0] * len(prompt_ids) + [1] * len(response_ids)
        all_ids.append(ids)
        all_masks.append(mask)
    max_len = max(len(ids) for ids in all_ids)
    padded_ids, padded_masks = [], []
    for ids, mask in zip(all_ids, all_masks):
        pad_len = max_len - len(ids)
        padded_ids.append(ids + [0] * pad_len)
        padded_masks.append(mask + [0] * pad_len)
    ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
    mask = torch.tensor(padded_masks, dtype=torch.float, device=device)
    return ids, mask


def compute_probs(model, ids):
    logits = model(ids)
    probs = F.softmax(logits[:, :-1, :], dim=-1)
    labels = ids[:, 1:]
    token_probs = torch.gather(probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return token_probs


def grpo_loss(model, old_model, ids, mask, advantages, epsilon: float = 0.2):
    probs = compute_probs(model, ids)
    with torch.no_grad():
        old_probs = compute_probs(old_model, ids)
    ratio = probs / (old_probs + 1e-8)
    advantages = advantages.unsqueeze(-1)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
    mask = mask[:, 1:]
    token_objective = torch.min(unclipped, clipped) * mask
    n_samples = ids.size(0)
    return -token_objective.sum() / n_samples


# ---------------------------------------------------------------------------
# 環境・設定の記録
# ---------------------------------------------------------------------------
def collect_env() -> dict:
    def git(args):
        try:
            out = subprocess.run(["git", "-c", f"safe.directory={ROOT}", *args], cwd=ROOT,
                                 capture_output=True, text=True, timeout=30)
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

    env = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
        "numpy_version": np.__version__,
        "git_commit_base": git(["rev-parse", "HEAD"]),
        "git_branch": git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty_files": (git(["status", "--porcelain"]) or "").splitlines(),
        "model_sha256": {k: C.sha256_file(C.CODEBOT_DIR / f) for k, f in C.MODEL_FILES.items()},
        "split_sha256": C.sha256_file(SPLIT_PATH),
        "script_sha256": {p.name: C.sha256_file(p) for p in sorted((ROOT / "experiments" / "experiment2" / "src").glob("*.py"))},
    }
    return env


def make_run_dir(group: str, run_id: str) -> Path:
    run_dir = RESULTS_ROOT / group / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


# ---------------------------------------------------------------------------
# SFT 実行
# ---------------------------------------------------------------------------
def run_sft(args, run_dir: Path, split: dict, env: dict) -> None:
    tok = BPETokenizer.load_from(str(C.TOKENIZER_PATH))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    sft_items = json.loads(C.SFT_JSON_PATH.read_text(encoding="utf-8"))
    eval_ins = eval_instruction_set(split)
    ds = SFTDatasetSplit(sft_items, eval_ins, tok, context_len=256)
    assert len(ds.removed_instructions) == 15 and len(ds) == 1077
    g = torch.Generator()
    g.manual_seed(args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, generator=g)
    data_iter = cycle(loader)
    model = GPT.load_from(str(C.CODEBOT_DIR / "model_pretrain.pt"), device=device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.sft_lr)

    config = {
        "task": "experiment2_sft", "run_id": args.run_id, "group": args.group,
        "seed": args.seed, "sft_iters": args.sft_iters, "batch_size": args.batch_size,
        "context_len": 256, "learning_rate": args.sft_lr, "optimizer": "AdamW",
        "init_model": "codebot/model_pretrain.pt",
        "sft_data": "tiny_codes_sft.json minus 15 eval additions -> 1077 items",
        "prompt_template": C.PROMPT_TEMPLATE,
        "removed_eval_instructions": sorted(eval_ins),
        "kept_indices_count": len(ds.kept_indices),
        "created_at": datetime.now().astimezone().isoformat(),
    }
    C.write_json(run_dir / "config.json", config)
    C.write_json(run_dir / "env.json", env)
    print(f"[SFT] run_dir={run_dir} device={device} seed={args.seed} items={len(ds)}", flush=True)

    losses = []
    t0 = time.time()
    for it in range(args.sft_iters):
        bx, by = next(data_iter)
        bx, by = bx.to(device), by.to(device)
        logits = model(bx)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), by.view(-1), ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        if it % 50 == 0 or it == args.sft_iters - 1:
            print(f"[SFT] iter {it:4d} loss={loss.item():.4f} elapsed={time.time()-t0:.1f}s", flush=True)
    ckpt = run_dir / "model_sft_split.pt"
    model.save(str(ckpt))
    elapsed = time.time() - t0
    with open(run_dir / "sft_losses.jsonl", "w", encoding="utf-8") as f:
        for i, l in enumerate(losses):
            f.write(json.dumps({"iteration": i, "loss": l}) + "\n")
    C.write_json(run_dir / "summary.json", {
        "task": "sft", "seed": args.seed, "iters": args.sft_iters, "elapsed_sec": elapsed,
        "first_loss": losses[0], "last50_mean_loss": float(np.mean(losses[-50:])),
        "checkpoint": str(ckpt.relative_to(ROOT)), "checkpoint_sha256": C.sha256_file(ckpt),
    })
    print(f"[SFT] done in {elapsed:.1f}s -> {ckpt}", flush=True)


# ---------------------------------------------------------------------------
# GRPO 実行
# ---------------------------------------------------------------------------
def run_grpo(args, run_dir: Path, split: dict, env: dict) -> None:
    tok = BPETokenizer.load_from(str(C.TOKENIZER_PATH))
    device = args.device
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    sft_ckpt = Path(args.sft_checkpoint)
    if not sft_ckpt.is_absolute():
        sft_ckpt = ROOT / sft_ckpt
    train_pairs = split["train"]
    eval_pairs = split["eval"]
    assert len(train_pairs) == 66 and len(eval_pairs) == 15
    assert all(len(tok.encode(x["prompt"])) == 22 for x in train_pairs)

    model = GPT.load_from(str(sft_ckpt), device=device)
    old_model = GPT.load_from(str(sft_ckpt), device=device)
    old_model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr)

    class GRPODataset(Dataset):
        def __len__(self):
            return len(train_pairs)

        def __getitem__(self, idx):
            x = train_pairs[idx]
            return x["prompt"], x["answer"]

    dataset = GRPODataset()
    g_loader = torch.Generator()
    g_loader.manual_seed(args.seed)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=g_loader)
    data_iter = cycle(dataloader)
    sample_gen = torch.Generator(device=device)

    config = {
        "task": "experiment2_grpo", "run_id": args.run_id, "group": args.group,
        "seed": args.seed, "reward_variant": args.reward, "group_size": args.group_size,
        "sampling_temperature": args.grpo_temperature, "grpo_iters": args.grpo_iters,
        "batch_size": args.batch_size, "learning_rate": args.grpo_lr,
        "n_update_per_generation": args.n_update_per_generation, "epsilon": args.epsilon,
        "max_new_tokens_generation": args.max_new_tokens_gen,
        "generation_seed_rule": "torch.Generator(cuda).manual_seed(seed * 100000 + iteration)",
        "loader_seed": args.seed,
        "sft_checkpoint": str(sft_ckpt.relative_to(ROOT)),
        "sft_checkpoint_sha256": C.sha256_file(sft_ckpt),
        "train_split": "66 additions (all except 15 eval)", "eval_split": "15 additions",
        "grad_clip_norm": 1.0, "optimizer": "AdamW",
        "created_at": datetime.now().astimezone().isoformat(),
    }
    C.write_json(run_dir / "config.json", config)
    C.write_json(run_dir / "env.json", env)
    print(f"[GRPO] run_dir={run_dir} device={device} seed={args.seed} reward={args.reward} "
          f"group={args.group_size} temp={args.grpo_temperature} iters={args.grpo_iters}", flush=True)

    @torch.no_grad()
    def eval_accuracy_greedy(prompts_pairs) -> dict:
        prompts = [x["prompt"] for x in prompts_pairs]
        gts = [x["answer"] for x in prompts_pairs]
        responses, _ = generate_groups_batched(model, tok, prompts, 1, 0.0, 16, None)
        correct = sum(1 for gt, r in zip(gts, responses) if grade_response(gt, r)["correct"])
        strict = sum(1 for gt, r in zip(gts, responses) if grade_response(gt, r)["strict_exact"])
        return {"correct": correct, "n": len(gts), "accuracy": correct / len(gts), "strict": strict}

    log_path = run_dir / "train_log.jsonl"
    hist_path = run_dir / "eval_history.jsonl"
    t_start = time.time()
    model.train()
    last_eval = None
    for it in range(args.grpo_iters):
        prompts, gts = next(data_iter)
        prompts = list(prompts)
        gts = [int(x) for x in gts]
        old_model.load_state_dict(model.state_dict())
        old_model.eval()
        sample_gen.manual_seed(args.seed * 100000 + it)
        responses, info = generate_groups_batched(
            old_model, tok, prompts, args.group_size, args.grpo_temperature,
            args.max_new_tokens_gen, sample_gen,
        )
        all_prompts, all_rewards, all_advantages = [], [], []
        for pi, (prompt, gt) in enumerate(zip(prompts, gts)):
            rs = [calculate_reward(gt, r, args.reward) for r in responses[pi * args.group_size:(pi + 1) * args.group_size]]
            r_t = torch.tensor(rs, dtype=torch.float)
            adv = r_t - r_t.mean()
            for r, a in zip(rs, adv.tolist()):
                all_prompts.append(prompt)
                all_rewards.append(r)
                all_advantages.append(a)
        advantages = torch.tensor(all_advantages, dtype=torch.float, device=device)
        ids, mask = grpo_get_batch(tok, all_prompts, responses, device)
        model.train()
        losses = []
        for _ in range(args.n_update_per_generation):
            optimizer.zero_grad()
            loss = grpo_loss(model, old_model, ids, mask, advantages, args.epsilon)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        # 精度（採点は全水準共通の grade_response）
        grades = [grade_response(gt, r) for gt, r in zip([gt for gt in gts for _ in range(args.group_size)], responses)]
        rec = {
            "iteration": it,
            "loss_mean": float(np.mean(losses)),
            "train_batch_reward_mean": float(np.mean(all_rewards)),
            "rollout_accuracy": float(np.mean([g["correct"] for g in grades])),
            "rollout_strict_exact": float(np.mean([g["strict_exact"] for g in grades])),
            "rollout_integer_rate": float(np.mean([g["has_integer"] for g in grades])),
            "rollout_zero_advantage_groups": int(sum(1 for pi in range(len(prompts))
                                                      if len(set(all_rewards[pi * args.group_size:(pi + 1) * args.group_size])) == 1)),
            "mean_new_tokens": info["mean_new_tokens"],
            "max_tokens_hit": info["max_new_tokens_hit"],
            "max_response_tokens_batch": int(max(info["n_new_tokens"]) if info["n_new_tokens"] else 0),
            "elapsed_sec": time.time() - t_start,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if it % 25 == 0 or it == args.grpo_iters - 1:
            print(f"[GRPO {args.run_id}] it={it:3d} loss={rec['loss_mean']:+.4f} reward={rec['train_batch_reward_mean']:.3f} "
                  f"rollout_acc={rec['rollout_accuracy']:.3f} strict={rec['rollout_strict_exact']:.3f} "
                  f"toks={rec['mean_new_tokens']:.1f} elapsed={rec['elapsed_sec']:.1f}s", flush=True)
        if it % args.eval_interval == 0:
            model.eval()
            ev = eval_accuracy_greedy(eval_pairs)
            tr = eval_accuracy_greedy(train_pairs)
            last_eval = {"iteration": it, "eval15": ev, "train66": tr}
            with open(hist_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(last_eval) + "\n")
            model.train()

    ckpt = run_dir / "model_grpo_split.pt"
    model.save(str(ckpt))
    elapsed = time.time() - t_start
    # 最終反復のあと必ず評価
    model.eval()
    final_eval = {"iteration": args.grpo_iters - 1, "eval15": eval_accuracy_greedy(eval_pairs),
                  "train66": eval_accuracy_greedy(train_pairs)}
    with open(hist_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(final_eval) + "\n")
    C.write_json(run_dir / "summary.json", {
        "task": "grpo", "seed": args.seed, "reward_variant": args.reward, "group_size": args.group_size,
        "sampling_temperature": args.grpo_temperature, "iters": args.grpo_iters, "elapsed_sec": elapsed,
        "final_eval_greedy": final_eval,
        "checkpoint": str(ckpt.relative_to(ROOT)), "checkpoint_sha256": C.sha256_file(ckpt),
        "zero_max_tokens_hits_in_rollouts": None,
    })
    print(f"[GRPO {args.run_id}] done in {elapsed:.1f}s -> {ckpt} | final {final_eval}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sft", "grpo"], required=True)
    ap.add_argument("--group", default="main")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split", default=str(SPLIT_PATH))
    # SFT
    ap.add_argument("--sft-iters", type=int, default=500)
    ap.add_argument("--sft-lr", type=float, default=3e-4)
    # GRPO
    ap.add_argument("--sft-checkpoint", default=None)
    ap.add_argument("--reward", choices=["official", "strict", "format_only"], default="official")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--grpo-temperature", type=float, default=1.0)
    ap.add_argument("--grpo-iters", type=int, default=500)
    ap.add_argument("--grpo-lr", type=float, default=7e-6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-update-per-generation", type=int, default=2)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--max-new-tokens-gen", type=int, default=64)
    ap.add_argument("--eval-interval", type=int, default=10)
    args = ap.parse_args()
    split = load_split(Path(args.split))
    run_dir = make_run_dir(args.group, args.run_id)
    env = collect_env()
    if args.mode == "sft":
        run_sft(args, run_dir, split, env)
    else:
        if not args.sft_checkpoint:
            raise SystemExit("--sft-checkpoint is required for grpo")
        run_grpo(args, run_dir, split, env)


if __name__ == "__main__":
    main()
