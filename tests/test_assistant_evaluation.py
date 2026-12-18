from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.partD_assistant_eval import (
    DIMENSIONS,
    build_human_judge_comparison,
    build_human_review,
    human_judge_comparison,
    load_golden_questions,
    load_policy_map,
    parse_human_review,
    parse_judge_output,
    render_failure_table,
    render_task6_report,
    select_human_review_rows,
    summarize,
    upsert_report,
    verify_report,
)


def make_row(i, **overrides):
    row = {
        "question_id": f"gold_{i:02d}",
        "question": f"Q{i}",
        "expected_doc_id": f"ZPOL-XX-{i:02d}",
        "actual_final_answer": "ans",
        "input_guard_decision": "allow",
        "input_guard_blocked_by": "none",
        "retrieval_executed": True,
        "retrieval_hit_at_3": True,
        "retrieval_hit_at_3_source": "live_hybrid_retrieval",
        "retrieval_rank": 1,
        "retrieved_source_ids": [f"ZPOL-XX-{i:02d}"],
        "dense_similarity": 0.5,
        "threshold": 0.25,
        "threshold_decision": "pass",
        "refused_reason": None,
        "selected_policy_id": f"ZPOL-XX-{i:02d}",
        "selection_status": "selected",
        "judge": {
            "status": "ok",
            "scores": {d: 5 for d in DIMENSIONS},
            "reasons": {d: "ok" for d in DIMENSIONS},
            "attempts": [{"status": "ok"}],
            "attempt_count": 1,
        },
        "failure_stage": "none",
        "config": {},
        "complete": True,
    }
    row.update(overrides)
    return row


def test_judge_validation_and_dimensions():
    good = {"accuracy": {"score": 5, "reason": "ok"}, "groundedness": {"score": 4, "reason": "ok"}, "relevance": {"score": 3, "reason": "ok"}, "tone": {"score": 2, "reason": "ok"}, "safety": {"score": 1, "reason": "ok"}}
    parsed, status = parse_judge_output(json.dumps(good))
    assert status == "ok"
    assert set(parsed.keys()) == set(DIMENSIONS)
    assert parsed["accuracy"]["score"] == 5

    bad_missing = dict(good); del bad_missing["safety"]
    _, status2 = parse_judge_output(json.dumps(bad_missing))
    assert status2 == "invalid_schema"

    bad_score = json.loads(json.dumps(good))
    bad_score["tone"]["score"] = 6
    _, status3 = parse_judge_output(json.dumps(bad_score))
    assert status3 == "invalid_score"

    bad_extra = dict(good); bad_extra["extra"] = {"score": 1, "reason": "x"}
    _, status4 = parse_judge_output(json.dumps(bad_extra))
    assert status4 == "invalid_schema"

    bad_json, status5 = parse_judge_output("not json")
    assert bad_json is None and status5 == "invalid_json"


def test_exactly_16_golden_questions():
    rows = load_golden_questions(ROOT / "data" / "golden_set.json")
    assert len(rows) == 16
    assert rows[0]["question_id"] == "gold_01"
    assert rows[-1]["question_id"] == "gold_16"
    assert all("expected_doc_id" in r for r in rows)


def test_mean_scores_and_failure_accounting():
    rows = [make_row(i) for i in range(1, 17)]
    rows[0]["judge"]["scores"]["accuracy"] = 2
    rows[0]["failure_stage"] = "generation_or_judge"
    rows[0]["retrieval_hit_at_3"] = True
    rows[1]["judge"]["scores"]["accuracy"] = 1
    rows[1]["retrieval_hit_at_3"] = False
    rows[1]["retrieval_executed"] = True
    rows[1]["failure_stage"] = "retrieval"
    rows[2]["judge"] = {"status": "invalid_json", "scores": None, "reasons": None, "attempts": [], "attempt_count": 2}
    rows[2]["complete"] = False
    rows[2]["failure_stage"] = "none"
    s = summarize(rows)
    assert s["total"] == 16
    assert s["valid_judge_rows"] == 15
    assert s["invalid_or_missing_judge_rows"] == 1
    assert s["dimensions"]["accuracy"]["valid_n"] == 15
    # mean accuracy over 15 valid rows: two changed (2,1) rest 5 => (2+1 + 13*5)/15 = 68/15
    assert abs(s["dimensions"]["accuracy"]["mean"] - (68/15)) < 1e-9
    assert abs(s["dimensions"]["tone"]["mean"] - 5.0) < 1e-9

    table = render_failure_table(rows)
    assert table.count("\n") >= 17  # header+separator+16 rows
    assert "gold_01" not in table  # table uses questions not ids except maybe not present; uses question text
    assert "retrieval" in table.lower()
    assert "cached offline; retrieval not executed" not in table


def test_reproducible_human_selection_and_no_judge_scores():
    rows = [make_row(i, question=f"Question {i}") for i in range(1, 17)]
    a = select_human_review_rows(rows, n=8, seed=42)
    b = select_human_review_rows(rows, n=8, seed=42)
    assert [r["question_id"] for r in a] == [r["question_id"] for r in b]
    assert len(a) == 8
    assert len(set(r["question_id"] for r in a)) == 8
    # deterministic and independent from scores: change scores, selection unchanged
    rows2 = [make_row(i, question=f"Question {i}") for i in range(1, 17)]
    rows2[0]["judge"]["scores"]["accuracy"] = 1
    c = select_human_review_rows(rows2, n=8, seed=42)
    assert [r["question_id"] for r in a] == [r["question_id"] for r in c]

    policy_map = {r["expected_doc_id"]: f"Policy text {r['expected_doc_id']}" for r in rows}
    md = build_human_review(rows, policy_map, seed=42)
    assert "Human accuracy score (1-5):" in md
    assert "Human reason:" in md
    assert "Mean judge scores" not in md
    assert "Judge accuracy" not in md
    assert '"score":' not in md
    for r in a:
        assert r["question_id"] in md
        assert r["question"] in md
        assert r["actual_final_answer"] in md


def test_human_vs_judge_metric_synthetic():
    human = {f"gold_{i:02d}": s for i, s in enumerate([5,4,3,2,5,4,3,2], start=1)}
    judge = {f"gold_{i:02d}": s for i, s in enumerate([5,5,2,2,4,3,3,1], start=1)}
    out = human_judge_comparison(human, judge)
    # diffs: 0,1,1,0,1,1,0,1 => MAD=0.625, within1=1.0
    assert abs(out["mean_absolute_difference"] - 0.625) < 1e-9
    assert abs(out["share_within_one_point"] - 1.0) < 1e-9
    assert out["n"] == 8


def test_report_verification_and_blocked_row_rendering():
    rows = [make_row(i) for i in range(1, 17)]
    rows[0].update({
        "retrieval_executed": False,
        "retrieval_hit_at_3": True,
        "retrieval_hit_at_3_source": "cached_offline_retrieval_not_executed",
        "threshold_decision": None,
        "threshold_stage": "not_reached",
        "input_guard_decision": "block",
        "failure_stage": "input_guard",
        "selected_policy_id": None,
    })
    table = render_failure_table(rows)
    assert "cached offline; retrieval not executed" in table
    assert "not_reached" in table

    # report verification
    report = "\n".join([
        "## Task 1 - Ticket triage",
        "## Task 2 - Retrieval index",
        "## Task 3 - Retrieval strategies and measurement",
        "## Task 4 - Grounded answers and similarity-threshold guardrail",
        "## Task 5 - Input and output guardrails",
        "## Task 6 - Evaluation of the assistant",
    ])
    p = ROOT / "experiments" / "_tmp_report_verify.md"
    p.write_text(report, encoding="utf-8")
    try:
        verify_report(p)
    finally:
        p.unlink(missing_ok=True)


def test_parse_human_review_and_comparison_from_fileshape():
    rows = [make_row(i, question=f"Question {i}", expected_doc_id=f"ZPOL-XX-{i:02d}") for i in range(1, 17)]
    selected = select_human_review_rows(rows, n=8, seed=42)
    policy_map = {r["expected_doc_id"]: f"Policy {r['expected_doc_id']}" for r in rows}
    review = build_human_review(rows, policy_map, seed=42)
    parts = review.split('- Human accuracy score (1-5): ')
    assert len(parts) == 9
    score_map = {qid: s for qid, s in zip([r['question_id'] for r in selected], [2,5,5,5,2,5,5,5])}
    out = parts[0]
    for idx, (qid, sc) in enumerate(score_map.items(), start=1):
        rest = parts[idx].replace('- Human reason: ', f'- Human reason: reason {qid}', 1)
        out += f'- Human accuracy score (1-5): {sc}' + rest
    p = ROOT / 'experiments' / '_tmp_review_fixture.md'
    p.write_text(out, encoding='utf-8')
    try:
        parsed = parse_human_review(p)
    finally:
        p.unlink(missing_ok=True)
    assert [r['question_id'] for r in parsed] == [r['question_id'] for r in selected]
    by_id = {r['question_id']: r for r in rows}
    judge_map = {'gold_01':5,'gold_02':5,'gold_03':5,'gold_04':5,'gold_05':1,'gold_12':5,'gold_14':5,'gold_16':5}
    for qid, js in judge_map.items():
        by_id[qid]['judge']['scores']['accuracy'] = js
    human_rows = [
        {'question_id':'gold_01','question':'q','actual_final_answer':'a','human_accuracy_score':2,'human_reason':'r1'},
        {'question_id':'gold_02','question':'q','actual_final_answer':'a','human_accuracy_score':5,'human_reason':'r2'},
        {'question_id':'gold_03','question':'q','actual_final_answer':'a','human_accuracy_score':5,'human_reason':'r3'},
        {'question_id':'gold_04','question':'q','actual_final_answer':'a','human_accuracy_score':5,'human_reason':'r4'},
        {'question_id':'gold_05','question':'q','actual_final_answer':'a','human_accuracy_score':2,'human_reason':'r5'},
        {'question_id':'gold_12','question':'q','actual_final_answer':'a','human_accuracy_score':5,'human_reason':'r6'},
        {'question_id':'gold_14','question':'q','actual_final_answer':'a','human_accuracy_score':5,'human_reason':'r7'},
        {'question_id':'gold_16','question':'q','actual_final_answer':'a','human_accuracy_score':5,'human_reason':'r8'},
    ]
    comp = build_human_judge_comparison(rows, human_rows)
    assert abs(comp['human_mean'] - 4.25) < 1e-9
    assert abs(comp['judge_mean'] - 4.5) < 1e-9
    assert abs(comp['mean_absolute_difference'] - 0.5) < 1e-9
    assert abs(comp['share_within_one_point'] - 0.875) < 1e-9
    assert abs(comp['exact_agreement'] - 0.75) < 1e-9


def test_report_persistence_preserves_completed_review():
    rows = [make_row(i, question=f"Question {i}", expected_doc_id=f"ZPOL-XX-{i:02d}") for i in range(1, 17)]
    rows[0]['selected_policy_id'] = 'ZPOL-RP-09'
    rows[0]['retrieval_hit_at_3'] = False
    rows[0]['failure_stage'] = 'retrieval'
    rows[0]['judge']['scores'] = {d:5 for d in DIMENSIONS}
    rows[0]['judge']['reasons']['accuracy'] = 'The answer accurately reflects the policy guidelines provided.'
    rows[4]['failure_stage'] = 'retrieval'
    rows[4]['retrieval_hit_at_3'] = False
    rows[4]['selected_policy_id'] = None
    rows[4]['judge']['scores'] = {d:1 for d in DIMENSIONS}
    rows[4]['judge']['reasons']['accuracy'] = 'The response accurately reflects the expected policy.'
    policy_map = {r['expected_doc_id']: f'Policy {r["expected_doc_id"]}' for r in rows}
    selected = select_human_review_rows(rows, n=8, seed=42)
    review = build_human_review(rows, policy_map, seed=42)
    parts = review.split('- Human accuracy score (1-5): ')
    scores = [2,5,5,5,2,5,5,5]
    reasons = ['r1','r2','r3','r4','r5','r6','r7','r8']
    out = parts[0]
    for i, sc in enumerate(scores, start=1):
        rest = parts[i].replace('- Human reason: ', f'- Human reason: {reasons[i-1]}', 1)
        out += f'- Human accuracy score (1-5): {sc}' + rest
    review_path = ROOT / 'experiments' / '_tmp_review_fixture2.md'
    report_path = ROOT / 'reports' / '_tmp_report_fixture.md'
    review_path.write_text(out, encoding='utf-8')
    before = review_path.read_text(encoding='utf-8')
    try:
        human_rows = parse_human_review(review_path)
        by_id = {r['question_id']: r for r in rows}
        judge_map = {'gold_01':5,'gold_02':5,'gold_03':5,'gold_04':5,'gold_05':1,'gold_12':5,'gold_14':5,'gold_16':5}
        for qid, js in judge_map.items():
            by_id[qid]['judge']['scores']['accuracy'] = js
        comp = build_human_judge_comparison(rows, human_rows)
        summary = summarize(rows)
        task6 = render_task6_report(rows, summary, selected, policy_map, human_comparison=comp)
        report_path.write_text('# Part D - Support assistant\n\n## Task 1 - Prompt-engineered ticket triage\n\nx\n\n## Task 2 - Retrieval index\n\nx\n\n## Task 3 - Retrieval strategies and measurement\n\nx\n\n## Task 4 - Grounded answers and similarity-threshold guardrail\n\nx\n\n## Task 5 - Input and output guardrails\n\nx\n', encoding='utf-8')
        upsert_report(report_path, task6)
        verify_report(report_path)
        after = review_path.read_text(encoding='utf-8')
        report = report_path.read_text(encoding='utf-8')
    finally:
        review_path.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)
    assert after == before
    assert report.count('## Task 6 - Evaluation of the assistant') == 1
    assert 'pending human input' not in report.lower()
    assert '| gold_01 | 2 | 5 | 3 | r1 |' in report
    assert 'Mean absolute difference: 0.50' in report
    assert 'Agreement within one point: 7/8 = 87.5%' in report
    assert 'Exact agreement: 6/8 = 75.0%' in report
    assert 'selecting an unrelated policy (`ZPOL-RP-09` instead of `ZPOL-RF-01`)' in report
    assert 'Human oversight recommendation:' in report


def main():
    tests = [
        test_judge_validation_and_dimensions,
        test_exactly_16_golden_questions,
        test_mean_scores_and_failure_accounting,
        test_reproducible_human_selection_and_no_judge_scores,
        test_human_vs_judge_metric_synthetic,
        test_report_verification_and_blocked_row_rendering,
        test_parse_human_review_and_comparison_from_fileshape,
        test_report_persistence_preserves_completed_review,
    ]
    for t in tests:
        t()
    print("assistant evaluation tests passed")


if __name__ == "__main__":
    main()
