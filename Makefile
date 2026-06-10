.PHONY: style quality compile evaluate

export PYTHONPATH = src

check_dirs := src

style:
	black --line-length 119 --target-version py310 $(check_dirs) scripts
	isort $(check_dirs) scripts

quality:
	black --check --line-length 119 --target-version py310 $(check_dirs) scripts
	isort --check-only $(check_dirs) scripts
	flake8 --max-line-length 119 $(check_dirs) scripts

compile:
	python -m compileall -q src scripts

evaluate:
	bash scripts/evaluation/run_benchmark_evaluation.sh
