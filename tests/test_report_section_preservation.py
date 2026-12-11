import importlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

MODULES = {
    10: ("partB_cancel_leakage_audit", "## Task 10 - Leakage audit with evidence"),
    11: ("partB_cancel_logistic", "## Task 11 - Logistic regression (leak-free)"),
    12: ("partB_cancel_comparison", "## Task 12 - Resampling inside the validation loop"),
    13: ("partB_cancel_decision_tree", "## Task 13 - Interpretable tree and pruning"),
    14: ("partB_cancel_threshold", "## Task 14 - Threshold tuning by business cost"),
    15: ("partB_cancel_shap", "## Task 15 - Explanation with SHAP (XGBoost explanation model)"),
    16: ("partB_cancel_save_model", "## Task 16 - Final classifier artefact"),
}


def test_each_writer_replaces_only_its_own_section_and_is_idempotent():
    for task, (module_name, marker) in MODULES.items():
        module = importlib.import_module(module_name)
        original = (
            "# Part B Stage 2\n\n"
            "## Task 9 - Previous section\n\nkeep-previous\n\n"
            f"{marker}\n\nold-body\n\n"
            "## Task 17 - Later section\n\nkeep-later\n"
        )
        replacement = f"{marker}\n\nnew-body"
        once = module._replace_task_section(original, marker, replacement)
        twice = module._replace_task_section(once, marker, replacement)
        assert once == twice, f"Task {task} writer is not byte-idempotent"
        assert once.count(marker) == 1, f"Task {task} marker duplicated"
        assert "keep-previous" in once, f"Task {task} lost preceding section"
        assert "keep-later" in once, f"Task {task} lost later section"
        assert "old-body" not in once, f"Task {task} kept stale body"
        assert "new-body" in once, f"Task {task} missing new body"
        assert (
            once.index("## Task 9")
            < once.index(marker)
            < once.index("## Task 17")
        ), f"Task {task} section moved out of order"


def test_actual_report_has_tasks_9_to_16_once_in_order():
    text = (REPO_ROOT / "reports" / "partB_cancel_risk.md").read_text(encoding="utf-8")
    positions = []
    for task in range(9, 17):
        matches = re.findall(rf"^## Task {task}\b", text, re.MULTILINE)
        assert len(matches) == 1, f"Task {task} appears {len(matches)} times"
        positions.append(text.index(f"## Task {task} "))
    assert positions == sorted(positions), "Task headings are out of order"


if __name__ == "__main__":
    test_each_writer_replaces_only_its_own_section_and_is_idempotent()
    print("PASS test_each_writer_replaces_only_its_own_section_and_is_idempotent")
    test_actual_report_has_tasks_9_to_16_once_in_order()
    print("PASS test_actual_report_has_tasks_9_to_16_once_in_order")
    print("2/2 tests passed")
