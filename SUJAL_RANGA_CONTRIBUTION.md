# Individual Contribution – Sujal Ranga

## Project Information

- Project: Tomorrow's Air Quality Prediction – MP190
- Group: G209
- Course: SCSE3040 – MLOps Mini Project
- Student Name: Sujal Ranga
- Enrollment Number: S24CSEU1065
- Designation: Ops Lead

## 1. Role and Responsibilities

I am the Ops Lead for group G209 on problem MP190 (Kochi Clean Air Cell).

The README assigns me GitHub Actions, the Kubernetes manifests, structured JSON logging, drift (PSI), and retraining. I do not own data cleaning, model training and MLflow registration, or the FastAPI request rules and Dockerfile. Those stay with the Data, Model, and Service leads.

What I own:

- GitHub Actions workflow that runs pytest on every push
- Kubernetes Deployment and Service
- JSON logs written to stdout
- PSI drift between train and later data
- Chronological v2 retrain and the 10% promotion rule

## 2. GitHub Actions

File: `.github/workflows/ci.yml`

The workflow file starts with the key `on:`. It runs on `push` and on `pull_request` for the `main` and `master` branches.

Job `test` runs on `ubuntu-latest`:

1. Check out the repository with `actions/checkout@v4`.
2. Set up Python 3.12 with `actions/setup-python@v5` and pip cache.
3. Upgrade pip and install the pinned `requirements.txt`.
4. Run `pytest tests/ -v`.

The tests build their own small inputs. The workflow does not need `train.csv` in git.

Local command that matches CI:

```
pytest tests/ -v
```

## 3. Kubernetes

The names and counts match `PROBLEM.md` section 6 and README section 8.

**`k8s/deployment.yaml`**

- Kind: Deployment, name `mp190-api`
- Labels include `app: mp190-api`, `group: G209`, `problem: MP190`
- Replicas: 4
- Selector and pod label both use `app: mp190-api`
- Container name `mp190-api`, image `mp190-api:1.0`, `imagePullPolicy: IfNotPresent`
- Container port 8000, named `http`
- Readiness probe: HTTP GET `/health` on port 8000, initial delay 5 seconds, period 10 seconds
- Liveness probe: HTTP GET `/health` on port 8000, initial delay 15 seconds, period 15 seconds
- Liveness waits longer than readiness
- Resource request 100m CPU and 128Mi memory; limit 500m CPU and 512Mi memory

**`k8s/service.yaml`**

- Kind: Service, name `mp190-svc`, type `ClusterIP`
- Selector `app: mp190-api`, which matches the pod label
- Port 80 forwards to target port 8000, protocol TCP

No cluster is required. These files are what is marked.

## 4. Structured JSON Logging

File: `src/logging_config.py`

`JSONFormatter` writes one JSON object per line. Each line has `timestamp` (UTC ISO), `level`, `logger`, and `message`. Extra fields passed in `extra_fields` are merged in. Keys whose names contain `password`, `secret`, `token`, `personal`, `name`, or `email` are dropped.

`setup_logger` attaches a `StreamHandler` on `sys.stdout` only. It does not open a log file. If the logger already has a handler, it does not add another. `propagate` is false.

The API calls `setup_logger("mp190-api")`. After a successful prediction, `app/main.py` logs the message “Prediction generated” with `event`, `model_version`, `prediction`, `station_zone`, `day_type`, and `status`. That is the log line described in README section 7.

## 5. Drift (PSI)

File: `src/drift.py`

Settings in `params.yaml`: `psi_bins: 10`.

`calculate_psi` compares a reference series (train) with a current series (later):

1. Drop NaN values. Empty input returns 0.
2. Build bin edges from the reference percentiles (10 bins by default).
3. Open the first edge to negative infinity and the last edge to positive infinity.
4. Histogram both series, turn counts into proportions, and add a small epsilon (`1e-4`) so a bin is never zero.
5. Renormalise so the proportions sum to 1.
6. PSI is the sum of `(current - reference) * ln(current / reference)`.

`calculate_all_psi` runs that for every numeric column present in both frames. `find_most_drifted_feature` returns the column with the largest PSI.

That is the check in README section 9 and `PROBLEM.md` section 7: which numeric column moved the most between cleaned train and `later.csv`.

## 6. Retraining and the promotion rule

Files: `src/retrain.py`, `src/run_retraining.py`

`params.yaml` sets `retrain_split_ratio: 0.70` and `promotion_threshold: 0.10`.

`split_later_data` sorts `later.csv` by `date` and cuts it at 70%. The first part is added to training. The last 30% is the check set.

`evaluate_promotion_rule` computes:

```
relative_improvement = (mae_v1 - mae_v2) / mae_v1
```

Decision is `promote` when that value is at least 0.10. Otherwise the decision is `keep`. If `mae_v1` is not positive, the decision is `keep`.

This is the client rule in README section 9: promote v2 only when its MAE on the last 30% is at least 10% lower than v1’s. MAE of 10 versus 8.5 is a 15% improvement, so promote. MAE of 10 versus 9.5 is a 5% improvement, so keep.

`src/run_retraining.py` is the script that applies this on the project files:

1. Read cleaned train from `data/processed/train_cleaned.csv` and later data from `later.csv`.
2. Split later data with `split_later_data`.
3. Train v2 on cleaned train plus the first 70%, using the same features and the RandomForest settings from `params.yaml`.
4. Score the saved v1 (`models/model.joblib`) and the new v2 on the last 30% with `calculate_mae`.
5. Print both MAEs, the relative improvement, and the decision.
6. Save v2 to `models/model_v2.joblib`.

Group MAE uses `evaluate_by_group` in `src/evaluate.py`. It computes MAE separately for each value of `station_zone` (`Central`, `Residential`, `Industrial`). The zone with the highest MAE is the worst-served group.

## 7. Tests that cover this work

In `tests/test_model.py`:

- `test_evaluate_by_group` checks zone MAE. On the sample rows, Central is 2.0 and Industrial is 5.0.
- `test_evaluate_promotion_rule_promote` uses v1 MAE 10 and v2 MAE 8.5 and expects `promote` and relative improvement 0.15.
- `test_evaluate_promotion_rule_keep` uses v1 MAE 10 and v2 MAE 9.5 and expects `keep`.

CI runs this file together with the rest of `tests/`.

## 8. Files I am responsible for

| File | What it does |
|---|---|
| `.github/workflows/ci.yml` | Pytest on push and pull request, Python 3.12 |
| `k8s/deployment.yaml` | Deployment `mp190-api`, 4 replicas, probes on `/health` |
| `k8s/service.yaml` | Service `mp190-svc`, port 80 to 8000 |
| `src/logging_config.py` | One JSON line per log record, stdout only |
| `src/drift.py` | 10-bin PSI and the most drifted column |
| `src/retrain.py` | 70/30 date split and the 10% promotion decision |
| `src/run_retraining.py` | Runs the v2 retrain and writes `models/model_v2.joblib` |
| `src/drift.py` | Also `build_drift_report`: PSI per column and the most drifted feature |
| `tests/test_drift.py` | PSI on synthetic columns, including a shifted `temp_c` |
| `tests/test_logging.py` | JSON line shape, secret fields dropped, stdout handler |
| `tests/test_ops.py` | 70/30 date split, CI `on:` plus pytest, Kubernetes names and probes |

`evaluate_by_group` in `src/evaluate.py` is the station-zone MAE used for the worst-served group. The FastAPI app, Pydantic rules, and Dockerfile are the Service Lead’s files. I use the logger from the API. I do not change those files in this note.

## 9. What I can explain in the viva

- Why the workflow key is `on:` and why CI runs `pytest tests/ -v` after installing `requirements.txt`.
- Why the Service selector `app: mp190-api` must match the pod label, and why liveness starts later than readiness.
- Why logs go to stdout as one JSON object, and which field names are stripped.
- How PSI is computed from 10 reference bins, and how the most drifted column is chosen.
- Why later data is sorted by date before the 70/30 cut.
- Why v2 is promoted only when `(mae_v1 - mae_v2) / mae_v1` is at least 0.10.

## 10. Conclusion

My contribution is the operations layer already in the repository: the CI workflow, the Kubernetes files, stdout JSON logging, PSI drift, and the retrain-and-promote path. This note only describes those files. It does not change them.
