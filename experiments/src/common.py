"""評価実験の共通ユーティリティ（モデル読み込み・生成・指標・統計）。

すべての評価スクリプトはこのモジュールの関数を使い、設定値を 1 か所で管理する。
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CODEBOT_DIR = ROOT / "codebot"
TOKENIZER_PATH = CODEBOT_DIR / "merge_rules.pkl"
TINY_BIN_PATH = CODEBOT_DIR / "tiny_codes.bin"
SFT_JSON_PATH = CODEBOT_DIR / "tiny_codes_sft.json"
DATA_DIR = ROOT / "experiments" / "data"
RESULTS_DIR = ROOT / "experiments" / "results"

# ---- 実験設定（すべてのスクリプトで共有し、config.json に記録する） ----
GLOBAL_SEED = 20261217
SAMPLE_SEEDS = [20261217, 20261218, 20261219, 20261220, 20261221]
TEMPERATURE_SAMPLE = 1.0
GREEDY_TEMPERATURE = 0.0
PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"
MAX_NEW_TOKENS = {"addition": 16, "code": 128}
LOSS_BATCH_SIZE = 32
TINY_CONTEXT_LEN = 256
MODEL_FILES = {
    "pretrain": "model_pretrain.pt",
    "sft": "model_sft.pt",
    "grpo": "model_grpo.pt",
}
MODEL_LABELS = {
    "pretrain": "事前学習 (pretrain)",
    "sft": "SFT",
    "grpo": "GRPO",
}

INT_RE = re.compile(r"-?\d+")
FENCE_RE = re.compile(r"```(?:[A-Za-z0-9_+-]+)?[ \t]*\r?\n?(.*?)```", re.DOTALL)


# ---------------------------------------------------------------------------
# 基本ユーティリティ
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def set_global_seed(seed: int) -> None:
    """Python / NumPy / PyTorch の乱数シードを固定する。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def format_prompt(instruction: str) -> str:
    return PROMPT_TEMPLATE.format(instruction=instruction)


def load_tokenizer():
    from codebot.tokenizer import BPETokenizer

    return BPETokenizer.load_from(str(TOKENIZER_PATH))


def load_model(model_key: str, device: str = "cpu"):
    from codebot.model import GPT

    path = CODEBOT_DIR / MODEL_FILES[model_key]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} がありません。codebot/download.sh（修正版）を実行してください。"
        )
    model = GPT.load_from(str(path), device=device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 応答の解析・評価指標
# ---------------------------------------------------------------------------
def parse_answer(response: str) -> int | None:
    """応答中の最後の整数を返す（GRPO の報酬関数と同じ抽出規則）。整数がなければ None。"""
    if response is None:
        return None
    matches = INT_RE.findall(response)
    return int(matches[-1]) if matches else None


def is_correct_answer(response: str, answer: int) -> bool:
    return parse_answer(response) == int(answer)


def is_strict_answer(response: str, answer: int) -> bool:
    """応答全体が答えの数字のみ（前後の空白を除く）か。"""
    return response is not None and response.strip() == str(int(answer))


def extract_code(response: str) -> tuple[str, bool]:
    """応答からコード文字列を取り出す。戻り値は (code, fenced)。

    規則: マークダウンのコードフェンス（```...```）が含まれていれば最初のフェンスの中身、
    なければ応答全文（前後の空白のみ除去）をコードとみなす。
    """
    if response is None:
        return "", False
    text = response.strip()
    m = FENCE_RE.search(text)
    if m is not None:
        return m.group(1).strip(), True
    return text, False


def is_valid_python(code: str) -> bool:
    """Python の構文として正しいか（compile が成功するか）。空文字は False。

    ast.parse ではなく compile を使うことで、関数外の return など
    構文解析後の検査で弾かれる不正なコードも「不正」と判定する。
    """
    if code is None or not code.strip():
        return False
    try:
        compile(code, "<generated>", "exec")
        return True
    except (SyntaxError, ValueError, OverflowError, RecursionError, MemoryError):
        return False


# ---------------------------------------------------------------------------
# 生成（codebot/utils.py の generate と同じ手順に、シード設定と終了理由の記録を足したもの）
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_with_info(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    seed: int | None = None,
) -> dict:
    model.eval()
    if seed is not None:
        torch.manual_seed(seed)
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt)
    prompt_token_len = len(ids)
    ids = torch.tensor([ids], dtype=torch.long, device=device)
    generated_ids = ids.clone()

    hit_eos = False
    n_new = 0
    for _ in range(max_new_tokens):
        if ids.size(1) > model.max_context_len:
            ids = ids[:, -model.max_context_len:]
        logits = model(ids)[:, -1, :]
        if temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        if next_id.item() == tokenizer.end_token_id:
            hit_eos = True
            break
        ids = torch.cat((ids, next_id), dim=1)
        generated_ids = torch.cat((generated_ids, next_id), dim=1)
        n_new += 1

    text = tokenizer.decode(generated_ids[0].tolist())
    if not text.startswith(prompt):
        raise AssertionError("デコード結果がプロンプトで始まっていません（トークナイザ不整合）")
    return {
        "text": text,
        "response": text[len(prompt):],
        "prompt_tokens": prompt_token_len,
        "n_new_tokens": n_new,
        "hit_eos": hit_eos,
        "stopped_by": "eos" if hit_eos else "max_new_tokens",
    }


# ---------------------------------------------------------------------------
# 損失（教師強制）
# ---------------------------------------------------------------------------
def encode_sft_example(tokenizer, prompt: str, response: str) -> tuple[list[int], list[int]]:
    """ch03/03_sft.py の SFTDataset._create_sample と同じ形式で ids, labels を作る。"""
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(f"{response}<|endoftext|>")
    ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids
    ids = ids[:-1]
    labels = labels[1:]
    return ids, labels


def response_token_losses(
    model,
    tokenizer,
    items: list[dict],
    batch_size: int = LOSS_BATCH_SIZE,
    max_context_len: int | None = None,
) -> list[dict]:
    """各項目のプロンプト＋正解応答を教師強制し、応答トークン（EOS 含む）の損失を返す。

    items: {"id": str, "prompt": str, "response": str} のリスト。
    戻り値: [{"id", "n_tokens", "sum_nll", "mean_nll", "truncated"}, ...]
    """
    if max_context_len is None:
        max_context_len = model.max_context_len
    model.eval()
    encoded = []
    for it in items:
        ids, labels = encode_sft_example(tokenizer, it["prompt"], it["response"])
        truncated = False
        if len(ids) > max_context_len:
            ids = ids[:max_context_len]
            labels = labels[:max_context_len]
            truncated = True
        encoded.append((it["id"], ids, labels, truncated))

    out = []
    with torch.no_grad():
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start:start + batch_size]
            max_len = max(len(ids) for _, ids, _, _ in batch)
            device = next(model.parameters()).device
            x = torch.zeros((len(batch), max_len), dtype=torch.long)
            y = torch.full((len(batch), max_len), -100, dtype=torch.long)
            for row, (_, ids, labels, _) in enumerate(batch):
                x[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                y[row, :len(labels)] = torch.tensor(labels, dtype=torch.long)
            logits = model(x.to(device))
            per_tok = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).cpu(),
                y.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(len(batch), max_len)
            mask = y != -100
            for row, (item_id, _, _, truncated) in enumerate(batch):
                sel = per_tok[row][mask[row]]
                n_tok = int(sel.numel())
                total = float(sel.sum().item())
                out.append({
                    "id": item_id,
                    "n_tokens": n_tok,
                    "sum_nll": total,
                    "mean_nll": total / n_tok if n_tok else float("nan"),
                    "truncated": truncated,
                })
    return out


def tinycodes_window_losses(model, tokens: np.ndarray, batch_size: int = LOSS_BATCH_SIZE) -> tuple[np.ndarray, int]:
    """TinyCodes の非重複 256 トークン窓ごとの平均 NLL（nats/token）を返す。

    窓 i は入力 tokens[s:s+256]、正解 tokens[s+1:s+257]（s = 0, 256, 512, ...）。
    戻り値: (窓ごとの平均 NLL 配列, 1 窓あたりのトークン数)
    """
    if tokens.dtype != np.int64:
        tokens = tokens.astype(np.int64)
    n = len(tokens)
    C = TINY_CONTEXT_LEN
    starts = list(range(0, n - C, C))  # s+1+C <= n を満たす範囲
    model.eval()
    device = next(model.parameters()).device
    window_losses = []
    with torch.no_grad():
        for b0 in range(0, len(starts), batch_size):
            bs = starts[b0:b0 + batch_size]
            x = torch.stack([torch.from_numpy(tokens[s:s + C]) for s in bs])
            y = torch.stack([torch.from_numpy(tokens[s + 1:s + C + 1]) for s in bs])
            logits = model(x.to(device))
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).cpu(),
                y.reshape(-1),
                reduction="sum",
            )
            mean = float(loss_sum.item()) / (len(bs) * C)
            window_losses.extend([mean] * len(bs))
    return np.array(window_losses, dtype=np.float64), C


# ---------------------------------------------------------------------------
# 統計
# ---------------------------------------------------------------------------
def mean_std(values) -> tuple[float, float]:
    """平均と不偏標準偏差（ddof=1、要素数 1 なら 0）。"""
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    m = float(arr.mean())
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return m, sd


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二項比率の Wilson 信頼区間。"""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci_mean(values, n_boot: int = 2000, seed: int = GLOBAL_SEED, alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot = arr[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def summarize_window_losses(losses: np.ndarray, tokens_per_window: int) -> dict:
    m, sd = mean_std(losses)
    lo, hi = bootstrap_ci_mean(losses)
    return {
        "n_windows": int(losses.size),
        "n_tokens": int(losses.size * tokens_per_window),
        "nll_nats_per_token": m,
        "ppl": float(math.exp(m)),
        "window_sd": sd,
        "window_median": float(np.median(losses)),
        "window_min": float(losses.min()),
        "window_max": float(losses.max()),
        "ci95_boot_low": lo,
        "ci95_boot_high": hi,
    }


def summarize_item_losses(items: list[dict]) -> dict:
    n_items = len(items)
    n_tokens = int(sum(x["n_tokens"] for x in items))
    sum_nll = float(sum(x["sum_nll"] for x in items))
    pooled = sum_nll / n_tokens if n_tokens else float("nan")
    token_weighted = sum_nll / n_tokens if n_tokens else float("nan")
    item_means = [x["mean_nll"] for x in items]
    item_mean, item_sd = mean_std(item_means)
    lo, hi = bootstrap_ci_mean(item_means)
    # トークン重み付き平均の bootstrap CI（項目を再標本化）
    rng = np.random.default_rng(GLOBAL_SEED)
    if n_items > 1:
        sums = np.array([x["sum_nll"] for x in items])
        toks = np.array([x["n_tokens"] for x in items], dtype=np.float64)
        idx = rng.integers(0, n_items, size=(2000, n_items))
        pooled_boot = sums[idx].sum(axis=1) / toks[idx].sum(axis=1)
        plo, phi = np.quantile(pooled_boot, [0.025, 0.975])
        plo, phi = float(plo), float(phi)
    else:
        plo, phi = pooled, pooled
    return {
        "n_items": n_items,
        "n_tokens": n_tokens,
        "pooled_nll_nats_per_token": pooled,
        "pooled_ppl": float(math.exp(pooled)) if not math.isnan(pooled) else float("nan"),
        "item_mean_nll": item_mean,
        "item_sd_nll": item_sd,
        "item_median_nll": float(np.median(item_means)) if item_means else float("nan"),
        "ci95_item_mean_low": lo,
        "ci95_item_mean_high": hi,
        "ci95_pooled_low": plo,
        "ci95_pooled_high": phi,
        "n_truncated": int(sum(1 for x in items if x.get("truncated", False))),
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
