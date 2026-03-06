"""
Joint Truth, Stance, And Controversy Reasoning Challenge
Solution: Zero-shot classification via direct Anthropic REST API (no external packages needed)
Writes working/submission.csv with predictions for all test rows.
"""

import csv
import json
import os
import time
import urllib.request
import urllib.error

# ── Paths ─────────────────────────────────────────────────────────────────────
TRAIN_PATH = "dataset/public/train.csv"
TEST_PATH  = "dataset/public/test.csv"
OUT_PATH   = "working/submission.csv"

# ── API Key ───────────────────────────────────────────────────────────────────
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
API_URL = "https://api.anthropic.com/v1/messages"

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert annotator for a conversational thread classification task.

Each thread has 4 snippets about a PERSON and a TARGET (policy, product, etc.):
- f1: Central claim, often phrased as "people say", "rumor has it", "on the news they were saying"
- f2: Supporting/attacking commentary or meta-comment about the person-target pair
- f3: Further context - often reveals contradictions, changes of opinion, or hidden truth
- f4: Additional snippet - may be relevant stance evidence OR completely off-topic noise (ignore if off-topic)

Predict exactly THREE labels:

1. truth (0 or 1):
   Is the central claim in f1 factually correct given the person's ACTUAL stance?
   Read f2, f3, f4 to figure out what the person REALLY thinks, then judge if f1 describes that accurately.
   1 = f1 is correct, 0 = f1 is wrong or misleading

2. stance (0, 1, or 2):
   What is the OVERALL stance across all relevant snippets toward the target?
   0 = predominantly OPPOSING (against / negative)
   1 = MIXED or ambiguous (both sides, undecided, or unclear)
   2 = predominantly SUPPORTING (in favor / positive)
   NOTE: If f4 is clearly off-topic (e.g. talking about a different product/topic), ignore it.

3. controversial (0 or 1):
   Does the thread contain GENUINELY CONFLICTING views?
   1 = yes, clear internal conflict (some snippets support, others oppose)
   0 = no, largely one-sided or just noisy but consistent

Key reasoning tips:
- Noise words like "smh", "tbh", "ngl", "idk", "lol", "kinda", "fr" are filler - ignore them
- Watch for f3 explicitly reversing the claim in f1
- "Controversial" requires REAL conflict, not just noise

Respond ONLY with valid JSON, no markdown, no explanation:
{"truth": <0 or 1>, "stance": <0, 1, or 2>, "controversial": <0 or 1>}"""


def call_api(f1, f2, f3, f4, retries=4):
    """Call Anthropic API directly via urllib. Returns (truth, stance, controversial)."""
    user_msg = f"f1: {f1}\nf2: {f2}\nf3: {f3}\nf4: {f4}\n\nPredict truth, stance, and controversial. Return ONLY the JSON object."

    payload = json.dumps({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 80,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_msg}]
    }).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01"
    }

    for attempt in range(retries):
        try:
            req = urllib.request.Request(API_URL, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = "".join(b.get("text", "") for b in data.get("content", [])).strip()
            text = text.replace("```json", "").replace("```", "").strip()
            result = json.loads(text)
            truth         = max(0, min(1, int(result["truth"])))
            stance        = max(0, min(2, int(result["stance"])))
            controversial = max(0, min(1, int(result["controversial"])))
            return truth, stance, controversial

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            print(f"    Parse error attempt {attempt+1}: {e}")
            time.sleep(1)
        except urllib.error.HTTPError as e:
            print(f"    HTTP error attempt {attempt+1}: {e.code} {e.reason}")
            time.sleep(2 ** attempt)
        except Exception as e:
            print(f"    Error attempt {attempt+1}: {e}")
            time.sleep(2 ** attempt)

    print("    All retries failed - using fallback (0, 1, 0)")
    return 0, 1, 0


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def hdp_f1_simple(y_true, y_pred):
    """Simplified HDP-F1 for validation reporting."""
    ALPHA, BETA, GAMMA = 0.7, 0.3, 0.2
    n = len(y_true)
    if n == 0:
        return 0.0

    def macro_f1(trues, preds, labels):
        scores = []
        for lbl in labels:
            tp = sum(1 for t, p in zip(trues, preds) if t == lbl and p == lbl)
            fp = sum(1 for t, p in zip(trues, preds) if t != lbl and p == lbl)
            fn = sum(1 for t, p in zip(trues, preds) if t == lbl and p != lbl)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            scores.append(f1)
        return sum(scores) / len(scores) if scores else 0

    t_true = [r[0] for r in y_true]; t_pred = [r[0] for r in y_pred]
    s_true = [r[1] for r in y_true]; s_pred = [r[1] for r in y_pred]
    c_true = [r[2] for r in y_true]; c_pred = [r[2] for r in y_pred]

    Ft   = macro_f1(t_true, t_pred, [0, 1])
    Fs   = macro_f1(s_true, s_pred, [0, 1, 2])
    Fc   = macro_f1(c_true, c_pred, [0, 1])
    base = (Ft + Fs + Fc) / 3.0

    full_correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / n

    incoh = 0
    for (tt, _, __), (_, ss, cc) in zip(y_true, y_pred):
        if cc == 0 and ss in (0, 2):
            if (tt == 1 and ss == 0) or (tt == 0 and ss == 2):
                incoh += 1
    incoherent_rate = incoh / n

    score = ALPHA * base + BETA * full_correct - GAMMA * incoherent_rate
    return max(0.0, min(1.0, score))


def main():
    print("=" * 60)
    print("Joint Truth, Stance & Controversy Reasoning - Solution")
    print("=" * 60)

    if not API_KEY:
        print("WARNING: ANTHROPIC_API_KEY not set in environment!")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\nLoading data...")
    train_rows = read_csv(TRAIN_PATH)
    test_rows  = read_csv(TEST_PATH)
    print(f"  Train: {len(train_rows)} rows | Test: {len(test_rows)} rows")

    # ── Quick validation on 20 training samples ───────────────────────────────
    print("\n--- Validation on 20 training samples ---")
    import random
    random.seed(42)
    val_rows = random.sample(train_rows, min(20, len(train_rows)))

    y_true_val, y_pred_val = [], []
    for i, row in enumerate(val_rows):
        print(f"  VAL {i+1}/20...")
        t, s, c = call_api(row["f1"], row["f2"], row["f3"], row["f4"])
        y_pred_val.append((t, s, c))
        y_true_val.append((int(row["truth"]), int(row["stance"]), int(row["controversial"])))
        time.sleep(0.25)

    val_score = hdp_f1_simple(y_true_val, y_pred_val)
    print(f"\n  Validation HDP-F1: {val_score:.4f}")

    # ── Full test inference ───────────────────────────────────────────────────
    print(f"\n--- Running inference on {len(test_rows)} test rows ---")
    predictions = []
    for i, row in enumerate(test_rows):
        if i % 20 == 0:
            print(f"  TEST {i+1}/{len(test_rows)}...")
        t, s, c = call_api(row["f1"], row["f2"], row["f3"], row["f4"])
        predictions.append((row["id"], t, s, c))
        time.sleep(0.25)

    # ── Save submission ───────────────────────────────────────────────────────
    os.makedirs("working", exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "truth", "stance", "controversial"])
        for row in predictions:
            writer.writerow(row)

    print(f"\n  Saved {len(predictions)} rows to {OUT_PATH}")
    t_vals = [p[1] for p in predictions]
    s_vals = [p[2] for p in predictions]
    c_vals = [p[3] for p in predictions]
    print(f"  truth:         0={t_vals.count(0)}, 1={t_vals.count(1)}")
    print(f"  stance:        0={s_vals.count(0)}, 1={s_vals.count(1)}, 2={s_vals.count(2)}")
    print(f"  controversial: 0={c_vals.count(0)}, 1={c_vals.count(1)}")
    print("\nFirst 10 predictions:")
    for p in predictions[:10]:
        print(f"  id={p[0]}  truth={p[1]}  stance={p[2]}  controversial={p[3]}")
    print("\n" + "=" * 60)
    print("Done! Submit working/submission.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
