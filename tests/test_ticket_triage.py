from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ticket_triage import ALLOWED_LABELS, parse_label, render_prompt
from scripts.partD_ticket_triage import (
    DATA_PATH,
    PROMPT_META_PATH,
    RESULTS_PATH,
    SAMPLE_N,
    SAMPLE_SEED,
    compute_metrics,
    get_eval_sample,
    load_results,
    load_tickets,
    render_report,
    select_few_shot_examples,
    upsert_task1_report,
)


def assert_true(name, cond):
    if not cond:
        raise AssertionError(name)


def main():
    df = load_tickets()
    eval_sample = get_eval_sample(df)
    assert_true('sample size', len(eval_sample) == SAMPLE_N)
    # reproducibility
    eval2 = get_eval_sample(df)
    assert_true('same ids', eval_sample['ticket_id'].tolist() == eval2['ticket_id'].tolist())
    assert_true('same texts', eval_sample['text'].astype(str).tolist() == eval2['text'].astype(str).tolist())

    # labels
    assert_true('six labels', sorted(df['category'].unique().tolist()) == sorted(ALLOWED_LABELS))
    assert_true('allowed count', len(ALLOWED_LABELS) == 6)

    # few-shot examples
    examples = select_few_shot_examples(df, eval_sample)
    assert_true('six examples', len(examples) == 6)
    cats = [e['category'] for e in examples]
    assert_true('one per category', sorted(cats) == sorted(ALLOWED_LABELS))
    eval_texts = set(eval_sample['text'].astype(str))
    for ex in examples:
        assert_true(f"text disjoint {ex['category']}", ex['text'] not in eval_texts)
    # at least 11 distinct unused texts exist per category
    for label in ALLOWED_LABELS:
        outside = set(df[df['category']==label]['text'].astype(str)) - eval_texts
        assert_true(f'outside>=11 {label}', len(outside) >= 11)

    # prompt requirements
    zero = (ROOT/'prompts/triage_zero_shot.txt').read_text(encoding='utf-8')
    few = (ROOT/'prompts/triage_few_shot.txt').read_text(encoding='utf-8')
    for name, p in [('zero', zero), ('few', few)]:
        for label in ALLOWED_LABELS:
            assert_true(f'{name} has {label}', label in p)
        assert_true(f'{name} has role', 'support-ticket triage assistant' in p.lower() or 'You are' in p)
        assert_true(f'{name} has exactly one', 'exactly one' in p.lower())
        assert_true(f'{name} has json/category', '"category"' in p)
    # few shot has worked examples
    assert_true('few has examples', 'Worked examples' in few)
    for ex in examples:
        # template has placeholders; rendered should contain example text
        pass
    rendered = render_prompt(few, 'hello', examples=examples)
    for ex in examples:
        assert_true('rendered has example text', ex['text'] in rendered)
        assert_true('rendered has example label', f'"category": "{ex["category"]}"' in rendered)
    assert_true('rendered has ticket', 'hello' in rendered)

    # parse valid/invalid
    ok = parse_label('{"category": "refund"}')
    assert_true('valid', ok.is_valid and ok.predicted_label=='refund' and ok.error is None)
    bad_json = parse_label('{not json}')
    assert_true('bad json invalid', (not bad_json.is_valid) and bad_json.predicted_label is None)
    extra = parse_label('{"category":"refund","x":1}')
    assert_true('extra key invalid', (not extra.is_valid) and extra.error=='invalid_keys')
    bad_label = parse_label('{"category":"other"}')
    assert_true('bad label invalid', (not bad_label.is_valid) and bad_label.error=='invalid_label')
    empty = parse_label('')
    assert_true('empty invalid', not empty.is_valid)
    not_obj = parse_label('["refund"]')
    assert_true('not obj invalid', not not_obj.is_valid)

    # metric accounting including invalid
    fake = []
    # create 100 fake rows
    labels = list(eval_sample['category'].astype(str))
    ids = list(eval_sample['ticket_id'].astype(int))
    texts = list(eval_sample['text'].astype(str))
    # 90 correct valid, 10 invalid
    for i in range(SAMPLE_N):
        true = labels[i]
        if i < 90:
            pred = true
            valid=True
            err=None
        else:
            pred = None
            valid=False
            err='json_parse_error'
        fake.append({'prompt_name':'zero_shot','ticket_id':ids[i],'text':texts[i],'true_label':true,'predicted_label':pred,'is_valid':valid,'error':err,'raw_output':'x','dataset_sha256':'d','prompt_sha256':'p','model_id':'m','max_new_tokens':48})
    m = compute_metrics(fake,'zero_shot')
    assert_true('n', m['n']==100)
    assert_true('correct', m['correct']==90)
    assert_true('acc', abs(m['accuracy']-0.9)<1e-12)
    assert_true('invalid count', m['invalid_count']==10)
    assert_true('invalid rate', abs(m['invalid_rate']-0.1)<1e-12)
    # invalid counted in FN/recall miss
    total_invalid = sum(m['invalid_by_true_class'].values())
    assert_true('invalid total', total_invalid==10)
    # sums
    for c in ALLOWED_LABELS:
        pc=m['per_class'][c]
        row_sum = sum(m['confusion_matrix'][c][p] for p in ALLOWED_LABELS) + m['invalid_by_true_class'][c]
        assert_true(f'sum {c}', row_sum==pc['support'])
        assert_true(f'fn includes invalid {c}', pc['fn'] == sum(m['confusion_matrix'][c][p] for p in ALLOWED_LABELS if p!=c) + pc['invalid'])
    assert_true('matrix+invalid=100', sum(sum(m['confusion_matrix'][t][p] for p in ALLOWED_LABELS) for t in ALLOWED_LABELS) + total_invalid == 100)

    # persistence/resume artifacts exist from actual run
    assert_true('results exist', RESULTS_PATH.exists())
    results = load_results(RESULTS_PATH)
    assert_true('200 records', len(results) == 200)
    zs = [r for r in results if r['prompt_name']=='zero_shot']
    fs = [r for r in results if r['prompt_name']=='few_shot']
    assert_true('100 zero', len(zs)==100)
    assert_true('100 few', len(fs)==100)
    # same ids
    assert_true('same eval ids', sorted([r['ticket_id'] for r in zs]) == sorted([r['ticket_id'] for r in fs]))
    assert_true('ids match sample', sorted([r['ticket_id'] for r in zs]) == sorted(eval_sample['ticket_id'].astype(int).tolist()))
    # resume safety fields present
    for r in results[:3]:
        for k in ['dataset_sha256','prompt_sha256','model_id','max_new_tokens','raw_output','is_valid','true_label','predicted_label']:
            assert_true(f'field {k}', k in r)

    # report exists and has key sections
    report = (ROOT/'reports/partD_support_assistant.md').read_text(encoding='utf-8')
    for marker in ['## Task 1 - Prompt-engineered ticket triage','### Hardware preflight','### Metrics','#### zero_shot','#### few_shot','Confusion matrix','Few-shot effect','text-disjointness']:
        assert_true(f'report has {marker}', marker.lower() in report.lower())
    # idempotent upsert
    upsert_task1_report(ROOT/'reports/_tmp_task1.md', report)
    t1 = (ROOT/'reports/_tmp_task1.md').read_text(encoding='utf-8')
    upsert_task1_report(ROOT/'reports/_tmp_task1.md', t1)
    t2 = (ROOT/'reports/_tmp_task1.md').read_text(encoding='utf-8')
    assert_true('idempotent', t1==t2)
    (ROOT/'reports/_tmp_task1.md').unlink(missing_ok=True)

    print('PASS test_ticket_triage')
    print('eval_ids=', len(eval_sample))
    print('examples=', [(e['category'], e['ticket_id']) for e in examples])
    print('results=', len(results), 'zero=', len(zs), 'few=', len(fs))

if __name__ == '__main__':
    main()
