.PHONY: data train_gen sample eval test

data:
	uv run python pipelines/01_prepare_data.py --config configs/data/mitbih.yaml

train_gen:
	uv run python pipelines/02_train_generator.py --config $(CFG)

sample:
	uv run python pipelines/03_generate_synthetic.py --run_dir $(RUN)

eval:
	uv run python pipelines/05_evaluate_all.py --run_dir $(RUN)

test:
	uv run pytest tests/test_record_leakage.py tests/test_metric_correctness.py
