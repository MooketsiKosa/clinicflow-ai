.PHONY: data train test serve monitor
train:    ; PYTHONPATH=src python -m clinicflow.pipeline
test:     ; python -m pytest -q
serve:    ; PYTHONPATH=src uvicorn api.main:app --reload
monitor:  ; PYTHONPATH=src python -m clinicflow.monitoring
