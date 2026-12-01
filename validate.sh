#!/usr/bin/env bash
cd "$HOME/northstar-churn-mlops" || exit 1
source .venv/bin/activate

PASS=0
FAIL=0

check() {
    local description="$1"
    shift
    if "$@" >/dev/null 2>&1; then
        echo "[PASS] $description"
        PASS=$((PASS+1))
    else
        echo "[FAIL] $description"
        FAIL=$((FAIL+1))
    fi
}

check "Setup: scikit-learn 1.4.2" \
python -c "import sklearn; assert sklearn.__version__ == '1.4.2'"

check "Task 1: raw dataset has 8060 records" \
bash -c '[ "$(($(wc -l < data/raw/customers.csv)-1))" -eq 8060 ]'

check "Task 1: clean dataset has 8000 unique rows" \
python -c "import pandas as pd; d=pd.read_csv('data/processed/customers_clean.csv'); assert len(d)==8000 and d.duplicated().sum()==0"

check "Task 2: preprocessing produces 17 dense features" \
env PYTHONPATH=src python -c "import pandas as pd; from features import build_preprocessor,ALL_FEATURES; d=pd.read_csv('data/processed/train.csv'); assert build_preprocessor().fit_transform(d[ALL_FEATURES]).shape==(6400,17)"

check "Task 2: leakage demonstrated" \
python -c "import json; r={x['model']:x for x in json.load(open('reports/baseline.json'))}; assert r['logreg_WITH_LEAK']['roc_auc']>0.95>r['logreg']['roc_auc']>0.70"

check "Task 3: five models compared" \
python -c "import pandas as pd; d=pd.read_csv('reports/model_comparison.csv'); assert len(d)==5 and 'knn' in set(d.model.str.lower())"

check "Task 4: tuned threshold beats naive policies" \
python -c "import json; t=json.load(open('reports/tuning.json')); o=t['optimal_threshold']; assert 0<o['threshold']<0.5 and o['total_cost']<min(t['threshold_0_50']['total_cost'],t['contact_everybody']['total_cost'],t['contact_nobody']['total_cost'])"

check "Task 5: model, metadata and model card exist" \
test -f models/churn_model.joblib -a -f models/metadata.json -a -f reports/model_card.md

check "Task 5: holdout quality gate and leakage exclusion" \
python -c "import json; m=json.load(open('models/metadata.json')); assert m['test_metrics']['roc_auc']>=0.75 and 'retention_call_made' not in m['feature_order']"

check "Task 6: API validates contract categories" \
grep -Eq 'contract: *Literal' serve/app.py

check "Task 7: Docker container healthy" \
bash -c '[ "$(sudo docker inspect -f "{{.State.Health.Status}}" churn-api)" = healthy ]'

check "Task 7: Docker container runs non-root" \
bash -c '[ "$(sudo docker exec churn-api id -u)" != 0 ]'

check "Task 7: API returns two predictions" \
python -c "import json,urllib.request; p=json.load(open('run/sample_payload.json')); r=urllib.request.Request('http://127.0.0.1:8001/predict',data=json.dumps(p).encode(),headers={'Content-Type':'application/json'}); x=json.load(urllib.request.urlopen(r)); assert len(x['predictions'])==2"

check "Task 7: invalid categories rejected with HTTP 422" \
bash -c '[ "$(curl -s -o /dev/null -w "%{http_code}" -X POST http://127.0.0.1:8001/predict -H "Content-Type: application/json" -d @run/invalid_payload.json)" = 422 ]'

check "Task 8: major drift detected" \
python -c "import json; r=json.load(open('reports/drift_report.json')); assert r['features']['monthly_charges']['status']=='MAJOR' and r['features']['support_calls']['status']=='MAJOR'"

check "Task 8: retraining recommended" \
python -c "import json; assert json.load(open('reports/drift_report.json'))['recommendation']=='RETRAIN_RECOMMENDED'"

check "Task 8: 2000 batch records scored" \
bash -c '[ "$(($(wc -l < data/incoming/batch_2024_07_scored.csv)-1))" -eq 2000 ]'

echo
echo "Passed: $PASS  Failed: $FAIL"
[ "$FAIL" -eq 0 ]
