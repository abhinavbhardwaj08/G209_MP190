"""Ops checks for the retrain split, CI workflow, and Kubernetes files.

These tests read the manifests already in the repo. They do not call a cluster
and they do not need train.csv.
"""

from pathlib import Path

import yaml

from src.retrain import split_later_data
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def test_later_split_is_chronological_and_seventy_thirty():
    later = pd.DataFrame(
        {
            "date": [
                "2026-07-10",
                "2026-07-01",
                "2026-07-05",
                "2026-07-02",
                "2026-07-03",
                "2026-07-04",
                "2026-07-06",
                "2026-07-07",
                "2026-07-08",
                "2026-07-09",
            ],
            "pm25_today": list(range(10)),
        }
    )
    train_part, check_part = split_later_data(later, date_col="date", train_ratio=0.70)
    assert len(train_part) == 7
    assert len(check_part) == 3
    assert list(train_part["date"]) == [
        "2026-07-01",
        "2026-07-02",
        "2026-07-03",
        "2026-07-04",
        "2026-07-05",
        "2026-07-06",
        "2026-07-07",
    ]
    assert list(check_part["date"]) == ["2026-07-08", "2026-07-09", "2026-07-10"]


def test_ci_workflow_runs_pytest_on_push():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert text.startswith("on:")
    workflow = yaml.safe_load(text)
    # PyYAML  reads the key on: as boolean True. The file itself must keep the key on:.
    trigger = workflow.get("on", workflow.get(True))
    assert "push" in trigger
    steps = workflow["jobs"]["test"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    assert "pip install -r requirements.txt" in commands
    assert "pytest tests/ -v" in commands
    python_step = next(step for step in steps if step.get("uses", "").startswith("actions/setup-python"))
    assert python_step["with"]["python-version"] == "3.12"


def test_kubernetes_deployment_matches_the_problem_spec():
    deployment = yaml.safe_load((ROOT / "k8s" / "deployment.yaml").read_text(encoding="utf-8"))
    assert deployment["metadata"]["name"] == "mp190-api"
    assert deployment["spec"]["replicas"] == 4
    assert deployment["spec"]["selector"]["matchLabels"]["app"] == "mp190-api"
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == "mp190-api:1.0"
    assert container["ports"][0]["containerPort"] == 8000
    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"
    assert (
        container["livenessProbe"]["initialDelaySeconds"]
        > container["readinessProbe"]["initialDelaySeconds"]
    )
    assert deployment["spec"]["template"]["metadata"]["labels"]["app"] == "mp190-api"


def test_kubernetes_service_selects_the_deployment():
    service = yaml.safe_load((ROOT / "k8s" / "service.yaml").read_text(encoding="utf-8"))
    assert service["metadata"]["name"] == "mp190-svc"
    assert service["spec"]["selector"]["app"] == "mp190-api"
    port = service["spec"]["ports"][0]
    assert port["port"] == 80
    assert port["targetPort"] == 8000
