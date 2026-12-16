from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from app.local_llm import LocalLLM, MODEL_ID
from app.ticket_triage import ALLOWED_LABELS, classify_ticket_with_prompt_text, load_prompt, parse_label, render_prompt

DATA_PATH = ROOT / "data" / "tickets.csv"
ZERO_PROMPT_PATH = ROOT / "prompts" / "triage_zero_shot.txt"
FEW_PROMPT_PATH = ROOT / "prompts" / "triage_few_shot.txt"
RESULTS_PATH = ROOT / "experiments" / "partD_triage_results.jsonl"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
SMOKE_PATH = ROOT / "experiments" / "partD_triage_smoke.json"
PROMPT_META_PATH = ROOT / "experiments" / "partD_triage_prompt_meta.json"

SAMPLE_N = 100
SAMPLE_SEED = 42
MAX_NEW_TOKENS = 48
SMOKE_N = 3


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tickets() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def get_eval_sample(df: pd.DataFrame) -> pd.DataFrame:
    # preserve original dataset order before sampling (sample selects rows but we keep original index; for evaluation we keep sampled rows)
    # The instruction says "Preserve original dataset order before sampling." then sample exactly tickets.sample(100, random_state=42)
    # pandas sample preserves original index/row identity; we will keep that sample as-is (it is the exact specified sample).
    sample = df.sample(SAMPLE_N, random_state=SAMPLE_SEED)
    return sample


def select_few_shot_examples(df: pd.DataFrame, eval_sample: pd.DataFrame) -> list[dict[str, str]]:
    eval_texts = set(eval_sample["text"].astype(str))
    examples = []
    for label in ALLOWED_LABELS:
        candidates = df[df["category"] == label].copy()
        # choose from rows whose text is not anywhere in eval sample texts
        candidates = candidates[~candidates["text"].astype(str).isin(eval_texts)]
        # keep first occurrence per distinct text
        seen = set()
        chosen = None
        for _, r in candidates.iterrows():
            t = str(r["text"])
            if t in seen:
                continue
            seen.add(t)
            chosen = {"category": label, "text": t, "ticket_id": int(r["ticket_id"])}
            break
        if chosen is None:
            raise ValueError(f"No text-disjoint example available for label {label}")
        examples.append(chosen)
    # assert text disjointness
    for ex in examples:
        assert ex["text"] not in eval_texts
        assert ex["category"] in ALLOWED_LABELS
    # also assert at least 11 distinct unused texts exist in every category (as assignment states)
    for label in ALLOWED_LABELS:
        outside = set(df[df["category"] == label]["text"].astype(str)) - set(eval_sample["text"].astype(str))
        if len(outside) < 11:
            raise ValueError(f"Category {label} has only {len(outside)} distinct texts outside eval sample; need >=11")
    return examples


def prompt_meta(df: pd.DataFrame, eval_sample: pd.DataFrame, examples: list[dict[str, str]], zero_template: str, few_template: str) -> dict:
    return {
        "model_id": MODEL_ID,
        "sample_n": SAMPLE_N,
        "sample_seed": SAMPLE_SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "dataset_sha256": sha256_file(DATA_PATH),
        "zero_prompt_sha256": sha256_text(zero_template),
        "few_prompt_sha256": sha256_text(few_template),
        "eval_ticket_ids": [int(x) for x in eval_sample["ticket_id"].tolist()],
        "eval_text_sha256": sha256_text("\n".join(eval_sample["text"].astype(str).tolist())),
        "few_shot_examples": examples,
        "labels": ALLOWED_LABELS,
    }


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def result_key(row: dict[str, Any]) -> tuple:
    return (row["prompt_name"], int(row["ticket_id"]), row["dataset_sha256"], row["prompt_sha256"], row["model_id"], int(row["max_new_tokens"]))


def append_result(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compute_metrics(records: list[dict[str, Any]], prompt_name: str) -> dict[str, Any]:
    rows = [r for r in records if r["prompt_name"] == prompt_name]
    if len(rows) != SAMPLE_N:
        raise ValueError(f"Expected {SAMPLE_N} rows for {prompt_name}, got {len(rows)}")
    y_true = [r["true_label"] for r in rows]
    y_pred = [r["predicted_label"] for r in rows]  # None for invalid
    valid = [bool(r["is_valid"]) for r in rows]
    invalid_count = sum(1 for v in valid if not v)
    correct = sum(1 for t, p, v in zip(y_true, y_pred, valid) if v and p == t)
    accuracy = correct / len(rows)

    labels = ALLOWED_LABELS
    # confusion matrix over valid predictions only in matrix cells? No: need 6x6 confusion matrix and invalid outputs per true class separately, so valid matrix counts plus invalid counts sum to 100.
    cm = {t: {p: 0 for p in labels} for t in labels}
    invalid_by_true = {t: 0 for t in labels}
    for t, p, v in zip(y_true, y_pred, valid):
        if not v or p not in set(labels):
            invalid_by_true[t] += 1
        else:
            cm[t][p] += 1
    # check sums
    for t in labels:
        row_sum = sum(cm[t][p] for p in labels) + invalid_by_true[t]
        true_count = sum(1 for x in y_true if x == t)
        assert row_sum == true_count

    per_class = {}
    for c in labels:
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in labels if t != c)  # invalid preds are not assigned to class c
        fn = sum(cm[c][p] for p in labels if p != c) + invalid_by_true[c]  # missed true class includes invalid
        support = sum(1 for t in y_true if t == c)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class[c] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "invalid": invalid_by_true[c],
        }

    total = len(rows)
    assert sum(sum(cm[t][p] for p in labels) for t in labels) + sum(invalid_by_true.values()) == total
    return {
        "prompt_name": prompt_name,
        "n": total,
        "correct": correct,
        "accuracy": accuracy,
        "invalid_count": invalid_count,
        "invalid_rate": invalid_count / total,
        "confusion_matrix": cm,
        "invalid_by_true_class": invalid_by_true,
        "per_class": per_class,
        "labels": labels,
    }


def render_report(meta: dict, smoke: dict, metrics_zero: dict, metrics_few: dict, examples: list[dict[str,str]], eval_sample: pd.DataFrame) -> str:
    lines = []
    lines.append("# Part D - Support assistant")
    lines.append("")
    lines.append("## Task 1 - Prompt-engineered ticket triage")
    lines.append("")
    lines.append("### Hardware preflight (actual)")
    lines.append("")
    hw = meta["hardware"]
    lines.append(f"- CPU: {hw['cpu_name']}")
    lines.append(f"- Logical processors: {hw['logical_processors']}; Physical cores: {hw['physical_cores']}")
    lines.append(f"- OS: {hw['os']}")
    ram_total = hw.get('ram_installed_gb')
    ram_avail = hw.get('ram_available_gb')
    ram_total_s = f"{ram_total:.2f} GB" if isinstance(ram_total,(int,float)) else 'unknown'
    ram_avail_s = f"{ram_avail:.2f} GB" if isinstance(ram_avail,(int,float)) else 'unknown'
    lines.append(f"- Installed RAM: {ram_total_s}; Available RAM at check: {ram_avail_s}")
    lines.append(f"- Free disk on working drive: {hw['disk_free_gb']:.2f} GB")
    lines.append(f"- Python: {hw['python_version']}; Torch: {hw['torch_version']}; Transformers: {hw['transformers_version']}")
    lines.append("- GPU/CUDA used: no (CPU-only inference).")
    lines.append("")
    lines.append("### Local LLM backend")
    lines.append("")
    lines.append(f"- Model: `{meta['model_id']}` (Hugging Face Transformers, local cached weights)")
    lines.append(f"- Model revision: `{meta.get('model_revision')}`")
    lines.append(f"- Dtype/device: `{meta['dtype']}` / `{meta['device']}`; threads set: {meta['cpu_threads']}")
    lines.append(f"- Load time: {meta['load_seconds']:.2f}s; approx parameter memory: {meta['approx_parameter_memory_mb']:.2f} MB")
    lines.append("- Inference: `model.eval()` + `torch.inference_mode()`, deterministic greedy decoding (`do_sample=False`), `max_new_tokens={}`; no temperature passed; generated tokens decoded excluding prompt tokens.".format(meta["max_new_tokens"]))
    lines.append("")
    lines.append("### Smoke benchmark (non-evaluation tickets)")
    lines.append("")
    if smoke:
        lines.append(f"- Tickets: {smoke['n']} (held out from the 100-ticket evaluation sample)")
        lines.append(f"- Mean generation time: {smoke['mean_elapsed_seconds']:.3f}s; min/max: {smoke['min_elapsed_seconds']:.3f}s / {smoke['max_elapsed_seconds']:.3f}s")
        lines.append(f"- Mean generated tokens: {smoke['mean_generated_tokens']:.2f}")
        lines.append(f"- Valid JSON outputs: {smoke['valid_count']}/{smoke['n']}")
    else:
        lines.append("- Smoke benchmark was not executed in this report rebuild run; see `experiments/partD_triage_smoke.json` for the recorded smoke result.")
    lines.append("")
    lines.append("### Evaluation protocol")
    lines.append("")
    lines.append("- Dataset: `data/tickets.csv` (600 tickets, 6 categories).")
    lines.append(f"- Evaluation sample: `tickets.sample({SAMPLE_N}, random_state={SAMPLE_SEED})` on original dataset order; same 100 tickets used for both prompts (200 logical evaluations).")
    lines.append("- Invalid outputs (malformed JSON / extra keys / invalid label) counted as errors/incorrect and excluded from predicted-class confusion-matrix cells; invalid predictions also count as missed true-class predictions (false negatives) for recall.")
    lines.append(f"- Dataset SHA-256: `{meta['dataset_sha256']}`")
    lines.append(f"- Zero-shot prompt SHA-256: `{meta['zero_prompt_sha256']}`")
    lines.append(f"- Few-shot prompt SHA-256: `{meta['few_prompt_sha256']}`")
    lines.append("")
    lines.append("### Few-shot example text-disjointness evidence")
    lines.append("")
    lines.append("The six worked examples (one per category) were selected from rows whose exact `text` does not appear anywhere in the 100-ticket evaluation sample. Asserted by string comparison.")
    lines.append("")
    lines.append("| Category | Example ticket_id | Exact text in evaluation sample? | Distinct unused texts available in category (outside eval texts) |")
    lines.append("| --- | ---: | --- | ---: |")
    eval_texts = set(eval_sample["text"].astype(str))
    df = load_tickets()
    for ex in examples:
        outside = len(set(df[df["category"]==ex["category"]]["text"].astype(str)) - eval_texts)
        lines.append(f"| {ex['category']} | {ex['ticket_id']} | {'YES' if ex['text'] in eval_texts else 'NO'} | {outside} |")
    lines.append("")
    lines.append("### Metrics")
    lines.append("")
    for m in [metrics_zero, metrics_few]:
        lines.append(f"#### {m['prompt_name']}")
        lines.append("")
        lines.append(f"- Accuracy (all 100 tickets; invalid counted incorrect): **{m['accuracy']:.4f}** ({m['correct']}/{m['n']})")
        lines.append(f"- Invalid output count/rate: **{m['invalid_count']} / {m['invalid_rate']:.4f}**")
        lines.append("")
        lines.append("Per-class precision/recall (support = true-class count in 100-ticket sample; invalid predictions count toward FN/recall miss):")
        lines.append("")
        lines.append("| Class | Support | TP | FP | FN | Precision | Recall | Invalid (true class) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for c in ALLOWED_LABELS:
            pc = m["per_class"][c]
            lines.append(f"| {c} | {pc['support']} | {pc['tp']} | {pc['fp']} | {pc['fn']} | {pc['precision']:.6f} | {pc['recall']:.6f} | {pc['invalid']} |")
        lines.append("")
        lines.append("Confusion matrix (rows=true class, cols=predicted class; valid predictions only in cells). Invalid outputs shown separately so row cells + invalid = support.")
        lines.append("")
        header = "| true \\ predicted | " + " | ".join(ALLOWED_LABELS) + " | invalid |"
        sep = "| --- | " + " | ".join(["---:"] * len(ALLOWED_LABELS)) + " | ---: |"
        lines.append(header)
        lines.append(sep)
        for t in ALLOWED_LABELS:
            row = [str(m["confusion_matrix"][t][p]) for p in ALLOWED_LABELS]
            lines.append(f"| {t} | " + " | ".join(row) + f" | {m['invalid_by_true_class'][t]} |")
        lines.append("")
    # interpretation
    lines.append("### Few-shot effect (evidence-based)")
    lines.append("")
    z = metrics_zero; f = metrics_few
    delta_acc = f['accuracy'] - z['accuracy']
    delta_inv = f['invalid_count'] - z['invalid_count']
    # class-level changes
    better = []
    worse = []
    for c in ALLOWED_LABELS:
        dz = f['per_class'][c]['recall'] - z['per_class'][c]['recall']
        if dz > 0.0001: better.append(f"{c} recall +{dz:.3f}")
        elif dz < -0.0001: worse.append(f"{c} recall {dz:.3f}")
    lines.append(
        f"Few-shot changed accuracy by {delta_acc:+.4f} ({z['accuracy']:.4f} -> {f['accuracy']:.4f}) and invalid outputs by {delta_inv:+d} ({z['invalid_count']} -> {f['invalid_count']}). "
        f"Per-class recall changes: {', '.join(better) if better else 'no recall gains'}" + (f"; declines: {', '.join(worse)}." if worse else ". ")
        + "Both prompts were evaluated on the identical 100-ticket sample with the same deterministic decoding settings; differences are attributable to prompt format/examples rather than sampling or decoding randomness."
    )
    lines.append("")
    lines.append("### Reproducibility")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts\partD_ticket_triage.py")
    lines.append(r".\.venv\Scripts\python.exe tests\test_ticket_triage.py")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def upsert_task1_report(report_path: Path, content: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # task1 is whole file for now (only Task 1 implemented)
    marker = "## Task 1 - Prompt-engineered ticket triage"
    if report_path.exists():
        existing = report_path.read_text(encoding="utf-8")
        if marker in existing:
            start = existing.index(marker)
            # keep before marker (title) and replace from marker onward until Task 2
            before = existing[:start]
            rest = existing[start:]
            t2 = "\n## Task 2"
            idx = rest.find(t2)
            if idx != -1:
                new = before + content[content.index(marker):].rstrip() + "\n\n" + rest[idx:].lstrip("\n")
            else:
                new = before + content[content.index(marker):].rstrip() + "\n"
            report_path.write_text(new, encoding="utf-8")
            return
    report_path.write_text(content.rstrip() + "\n", encoding="utf-8")


def run_smoke(backend: LocalLLM, df: pd.DataFrame, eval_sample: pd.DataFrame, zero_template: str, n: int = SMOKE_N) -> dict:
    eval_ids = set(eval_sample["ticket_id"].astype(int))
    candidates = df[~df["ticket_id"].astype(int).isin(eval_ids)].head(n)
    rows = []
    for _, row in candidates.iterrows():
        prompt = render_prompt(zero_template, str(row["text"]))
        t0 = time.perf_counter()
        result = backend.generate_text(prompt, max_new_tokens=MAX_NEW_TOKENS)
        elapsed = time.perf_counter() - t0
        parsed = parse_label(result.text)
        rows.append({
            "ticket_id": int(row["ticket_id"]),
            "true_label": str(row["category"]),
            "raw_output": result.text,
            "predicted_label": parsed.predicted_label,
            "is_valid": parsed.is_valid,
            "elapsed_seconds": result.elapsed_seconds,
            "generated_tokens": result.generated_tokens,
        })
    return {
        "n": len(rows),
        "rows": rows,
        "mean_elapsed_seconds": float(np.mean([r["elapsed_seconds"] for r in rows])) if rows else 0.0,
        "min_elapsed_seconds": float(np.min([r["elapsed_seconds"] for r in rows])) if rows else 0.0,
        "max_elapsed_seconds": float(np.max([r["elapsed_seconds"] for r in rows])) if rows else 0.0,
        "mean_generated_tokens": float(np.mean([r["generated_tokens"] for r in rows])) if rows else 0.0,
        "valid_count": int(sum(1 for r in rows if r["is_valid"])),
    }


def collect_hardware() -> dict:
    import shutil, subprocess
    cpu_name = platform.processor() or platform.machine()
    physical = None
    logical = os.cpu_count()
    ram_total_gb = None
    ram_avail_gb = None
    try:
        # Windows-specific
        out = subprocess.check_output(['powershell','-NoProfile','-Command',
            "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name) + '||' + (Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty NumberOfCores) + '||' + (Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty NumberOfLogicalProcessors) + '||' + (Get-CimInstance Win32_ComputerSystem | Select-Object -ExpandProperty TotalPhysicalMemory) + '||' + (Get-CimInstance Win32_OperatingSystem | Select-Object -ExpandProperty FreePhysicalMemory)"],
            text=True, stderr=subprocess.DEVNULL, timeout=30).strip()
        parts = out.split('||')
        if len(parts) >= 5:
            cpu_name = parts[0].strip() or cpu_name
            physical = int(parts[1].strip())
            logical = int(parts[2].strip())
            ram_total_gb = int(parts[3].strip()) / (1024**3)
            ram_avail_gb = int(parts[4].strip()) * 1024 / (1024**3)  # KB
    except Exception:
        pass
    disk_free_gb = shutil.disk_usage(str(ROOT)).free / (1024**3)
    return {
        "cpu_name": cpu_name,
        "logical_processors": logical,
        "physical_cores": physical,
        "os": platform.platform(),
        "ram_installed_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "disk_free_gb": disk_free_gb,
        "python_version": platform.python_version(),
        "torch_version": __import__("torch").__version__,
        "transformers_version": __import__("transformers").__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    df = load_tickets()
    eval_sample = get_eval_sample(df)
    zero_template = load_prompt(ZERO_PROMPT_PATH)
    few_template = load_prompt(FEW_PROMPT_PATH)
    examples = select_few_shot_examples(df, eval_sample)

    meta = prompt_meta(df, eval_sample, examples, zero_template, few_template)
    meta["hardware"] = collect_hardware()

    # persist prompt meta
    PROMPT_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROMPT_META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    backend = LocalLLM(model_id=MODEL_ID, max_new_tokens=MAX_NEW_TOKENS)
    load_info = backend.load()
    meta.update(load_info)

    smoke = {}
    if not args.skip_smoke:
        smoke = run_smoke(backend, df, eval_sample, zero_template, n=SMOKE_N)
        SMOKE_PATH.write_text(json.dumps({"meta": {k:v for k,v in meta.items() if k != 'hardware' or True}, "smoke": smoke}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"smoke n={smoke['n']} valid={smoke['valid_count']}/{smoke['n']} mean_s={smoke['mean_elapsed_seconds']:.3f} mean_tokens={smoke['mean_generated_tokens']:.2f}")
    if args.smoke_only:
        return

    # resume support
    existing = load_results(RESULTS_PATH)
    existing_keys = {result_key(r) for r in existing}

    # build work items
    work = []
    for prompt_name, template, prompt_path in [
        ("zero_shot", zero_template, ZERO_PROMPT_PATH),
        ("few_shot", few_template, FEW_PROMPT_PATH),
    ]:
        prompt_sha = sha256_text(template)
        for _, row in eval_sample.iterrows():
            work.append({
                "prompt_name": prompt_name,
                "template": template,
                "prompt_sha256": prompt_sha,
                "ticket_id": int(row["ticket_id"]),
                "text": str(row["text"]),
                "true_label": str(row["category"]),
            })

    # run missing
    completed = 0
    for item in work:
        key = (item["prompt_name"], item["ticket_id"], meta["dataset_sha256"], item["prompt_sha256"], MODEL_ID, MAX_NEW_TOKENS)
        if key in existing_keys:
            continue
        rendered = render_prompt(item["template"], item["text"], examples=examples if item["prompt_name"] == "few_shot" else None)
        gen = backend.generate_text(rendered, max_new_tokens=MAX_NEW_TOKENS)
        parsed = parse_label(gen.text)
        rec = {
            "prompt_name": item["prompt_name"],
            "ticket_id": item["ticket_id"],
            "text": item["text"],
            "true_label": item["true_label"],
            "predicted_label": parsed.predicted_label,
            "is_valid": parsed.is_valid,
            "error": parsed.error,
            "raw_output": gen.text,
            "generated_tokens": gen.generated_tokens,
            "elapsed_seconds": gen.elapsed_seconds,
            "model_id": MODEL_ID,
            "model_revision": meta.get("model_revision"),
            "max_new_tokens": MAX_NEW_TOKENS,
            "dataset_sha256": meta["dataset_sha256"],
            "prompt_sha256": item["prompt_sha256"],
            "sample_n": SAMPLE_N,
            "sample_seed": SAMPLE_SEED,
        }
        append_result(RESULTS_PATH, rec)
        existing.append(rec)
        existing_keys.add(key)
        completed += 1
        if completed % 10 == 0 or completed == 1:
            print(f"progress {completed} new records, total={len(existing)}")

    # compute metrics
    metrics_zero = compute_metrics(existing, "zero_shot")
    metrics_few = compute_metrics(existing, "few_shot")

    # save summary
    summary = {
        "meta": meta,
        "smoke": smoke,
        "metrics_zero_shot": metrics_zero,
        "metrics_few_shot": metrics_few,
        "examples": examples,
    }
    (ROOT / "experiments" / "partD_triage_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    report = render_report(meta, smoke, metrics_zero, metrics_few, examples, eval_sample)
    upsert_task1_report(REPORT_PATH, report)
    print("report_written", REPORT_PATH)
    print(json.dumps({"zero_accuracy": metrics_zero["accuracy"], "zero_invalid": metrics_zero["invalid_count"], "few_accuracy": metrics_few["accuracy"], "few_invalid": metrics_few["invalid_count"]}))


if __name__ == "__main__":
    main()
