import uuid

import pandas as pd
import pytest

from app import models
from app.services.project_service import create_checkpoint
from app.services.transformation_service import apply_logged_transformation, group_by, pivot_table

GROUPBY = {
    "operation_type": "groupby",
    "groupby_params": {"columns": ["region"], "agg_column": "amount", "agg_function": "sum"},
}
PIVOT = {"operation_type": "pivotTables", "pivot_query": {"index": "region", "value": "amount", "aggfun": "sum"}}
KEPT = [["North", 150], ["South", 600], [None, 450]]
DROPPED = [["North", 150], ["South", 600]]


@pytest.fixture
def sales():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "region": ["North", "South", None, "North", None, "South"],
            "quarter": ["Q1", "Q1", "Q1", "Q2", "Q2", None],
            "amount": [100, 200, 300, 50, 150, 400],
        }
    )


@pytest.fixture
def project_id(client, sales, tmp_path):
    path = tmp_path / "sales.csv"
    sales.to_csv(path, index=False)
    with open(path, "rb") as f:
        response = client.post(
            "/projects/upload",
            files={"file": ("sales.csv", f, "text/csv")},
            data={"projectName": "Sales", "projectDescription": "empty groups"},
        )
    assert response.status_code == 200, response.text
    return response.json()["project_id"]


def _save_and_revert(client, project_id):
    assert client.post(f"/projects/{project_id}/save", params={"commit_message": "saved"}).status_code == 200
    checkpoints = client.get(f"/logs/checkpoints/{project_id}").json()
    checkpoint = checkpoints[0] if isinstance(checkpoints, list) else checkpoints
    response = client.post(f"/projects/{project_id}/revert", params={"checkpoint_id": checkpoint["id"]})
    assert response.status_code == 200, response.text
    return response.json()["rows"]


def test_group_by_keeps_empty_group(sales):
    result = group_by(sales, ["region"], "amount", "sum")
    assert result["amount"].tolist() == [150, 600, 450]
    assert pd.isna(result["region"].iloc[2])


def test_pivot_keeps_empty_index_and_empty_pivot_column(sales):
    result = pivot_table(sales, "region", "amount", "quarter", "sum")
    assert result.columns.tolist() == ["region", "Q1", "Q2", "(blank)"]
    assert result[["Q1", "Q2", "(blank)"]].sum().sum() == sales["amount"].sum()


def test_pivot_does_not_add_combinations_missing_from_the_data(sales):
    sales["team"] = ["a", "b", "a", "a", "c", "b"]
    result = pivot_table(sales, "region,team", "amount", None, "sum")
    assert result["amount"].tolist() == [150, 600, 300, 150]


@pytest.mark.parametrize("column", [None, "quarter"])
@pytest.mark.parametrize("aggfunc", ["sum", "mean", "count", "min", "max", "median"])
def test_pivot_is_unchanged_without_empty_cells(sales, column, aggfunc):
    full = sales.dropna()
    old = pivot_table(full, "region", "amount", column, aggfunc, None, validate_new_input=False)
    pd.testing.assert_frame_equal(pivot_table(full, "region", "amount", column, aggfunc), old)


@pytest.mark.parametrize("payload", [GROUPBY, PIVOT])
def test_new_step_restores_the_empty_group(client, project_id, payload):
    applied = client.post(f"/projects/{project_id}/transform", json=payload)
    assert applied.json()["rows"] == KEPT
    assert _save_and_revert(client, project_id) == KEPT


@pytest.mark.parametrize("payload", [GROUPBY, PIVOT])
def test_pipeline_run_restores_the_empty_group(client, project_id, payload):
    details = {**payload}
    if "pivot_query" in details:
        details["pivot_query"] = {**details["pivot_query"], "column": None}
    steps = [{"action_type": payload["operation_type"], "action_details": details}]
    created = client.post("/pipelines", json={"name": "p", "project_id": project_id, "steps": steps})
    applied = client.post(f"/pipelines/{created.json()['id']}/apply", json={"project_id": project_id})
    assert applied.json()["rows"] == KEPT
    assert _save_and_revert(client, project_id) == KEPT


@pytest.mark.parametrize("payload", [GROUPBY, PIVOT])
def test_step_recorded_before_the_fix_restores_as_recorded(client, db, project_id, payload):
    details = {**payload}
    if "pivot_query" in details:
        details["pivot_query"] = {**details["pivot_query"], "column": None}
    pid = uuid.UUID(project_id)
    db.add(models.ProjectChangeLog(project_id=pid, action_type=payload["operation_type"], action_details=details))
    db.commit()
    checkpoint = create_checkpoint(db, pid, "old")
    response = client.post(f"/projects/{project_id}/revert", params={"checkpoint_id": str(checkpoint.id)})
    assert response.status_code == 200, response.text
    assert response.json()["rows"] == DROPPED


def test_old_group_by_step_replays_without_the_empty_group(sales):
    replayed = apply_logged_transformation(sales, "groupby", GROUPBY, replay=True)
    assert replayed["amount"].tolist() == [150, 600]
