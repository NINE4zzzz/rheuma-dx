#!/usr/bin/env bash
# End-to-end smoke test against a running API instance.
# Usage: bash scripts/smoke_test.sh   (API_URL overrides the default)
set -euo pipefail

API_URL="${API_URL:-http://127.0.0.1:8000}"
PAYLOAD_FILE="${PAYLOAD_FILE:-data/samples/patient_example.json}"
SMOKE_DIR=".smoke"
mkdir -p "$SMOKE_DIR"

PY="python"
if [ -x ".venv/Scripts/python.exe" ]; then
  PY=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
fi

echo "[1/6] health"
curl -fsS "$API_URL/health"

echo
echo "[2/6] model info"
curl -fsS "$API_URL/model/info" > .smoke/rheuma_model_info.json
"$PY" - <<'PY'
import json
info = json.load(open(".smoke/rheuma_model_info.json", encoding="utf-8"))
assert info["model_version"], "model_version is missing"
assert len(info["class_order"]) == 7, "expected 7 classes"
print("OK model_version=%s classes=%d" % (info["model_version"], len(info["class_order"])))
PY

echo "[3/6] single prediction"
curl -fsS -X POST "$API_URL/predict" \
  -H "Content-Type: application/json" \
  --data-binary "@$PAYLOAD_FILE" > .smoke/rheuma_prediction.json
"$PY" - <<'PY'
import json
r = json.load(open(".smoke/rheuma_prediction.json", encoding="utf-8"))
assert len(r["top3"]) == 3, "top3 must contain three diagnoses"
assert r["latency_ms"] < 300, "latency target violated for this request: %s ms" % r["latency_ms"]
assert r["shap_top_features"], "SHAP contributions missing"
assert r["request_id"], "request_id missing"
print("OK predicted=%s top1=%.3f latency=%.1f ms" % (r["predicted_class"], r["top3"][0]["probability"], r["latency_ms"]))
PY

echo "[4/6] batch prediction"
"$PY" - "$PAYLOAD_FILE" <<'PY' > .smoke/rheuma_batch.json
import json, sys
patient = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps({"patients": [patient, patient]}))
PY
curl -fsS -X POST "$API_URL/predict/batch" \
  -H "Content-Type: application/json" \
  --data-binary @.smoke/rheuma_batch.json > .smoke/rheuma_batch_out.json
"$PY" - <<'PY'
import json
rows = json.load(open(".smoke/rheuma_batch_out.json", encoding="utf-8"))
assert len(rows) == 2
print("OK batch_size=%d" % len(rows))
PY

echo "[5/6] validation guard (age=5 must be rejected)"
STATUS=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$API_URL/predict" \
  -H "Content-Type: application/json" \
  -d '{"age": 5, "gender": "Male"}')
if [ "$STATUS" != "422" ]; then
  echo "FAIL: expected 422, got $STATUS"
  exit 1
fi
echo "OK 422 for invalid payload"

echo "[6/6] prometheus metrics"
curl -fsS "$API_URL/metrics" | grep -q "rheuma_predictions_total"
echo "OK metrics exposed"

echo
echo "SMOKE TEST PASSED"
