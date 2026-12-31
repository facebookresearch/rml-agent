# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

PYTHON  ?= python
RESULTS ?= results

.PHONY: help test smoke verify clean

help:
	@echo "make test     unit tests, offline, no LLM required"
	@echo "make smoke    one 30-episode DEC-MEM stream without an LLM"
	@echo "make verify   one stream against your endpoint (configs/experiments/repro_check.yaml)"
	@echo "make clean    remove __pycache__ directories"

test:
	$(PYTHON) -m unittest discover -s tests -v

smoke:
	$(PYTHON) scripts/run_controlled.py --config configs/experiments/smoke.yaml --offline --results $(RESULTS)

verify:
	$(PYTHON) scripts/run_controlled.py --config configs/experiments/repro_check.yaml --results $(RESULTS)

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
