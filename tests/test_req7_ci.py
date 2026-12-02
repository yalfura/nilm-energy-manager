"""Requirement 7: tests run automatically with GitHub Actions on main."""

from pathlib import Path

WORKFLOW = (Path(__file__).resolve().parent.parent / ".github" / "workflows"
            / "tests.yml")


def test_workflow_runs_pytest_on_push_to_main():
    text = WORKFLOW.read_text()
    assert "push:" in text and "main" in text
    assert "pytest" in text
