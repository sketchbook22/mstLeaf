PYTHON ?= python3

.PHONY: build test bench bench-frontier bench-large charts llm-files

build: csrc/libmstleaf.so csrc/libexact_tsp.so csrc/liblarge_bench.so

csrc/libmstleaf.so: csrc/mstleaf.c
	gcc -O3 -shared -fPIC -Wall -Wextra -o $@ $< -lm

csrc/libexact_tsp.so: csrc/exact_tsp_bb.c
	gcc -O3 -shared -fPIC -Wall -Wextra -o $@ $< -lm

csrc/liblarge_bench.so: csrc/large_scale_bench.c
	gcc -O3 -shared -fPIC -Wall -Wextra -o $@ $< -lm

test: build
	$(PYTHON) -m unittest discover -s tests -v

bench: build
	$(PYTHON) benchmarks/bench_optimal_edges.py --json-out benchmarks/optimal_edges_results.json

bench-frontier: build
	$(PYTHON) benchmarks/bench_frontier.py

bench-large: build
	$(PYTHON) benchmarks/bench_large_scale.py --json-out benchmarks/large_scale_results.json

charts: bench
	$(PYTHON) benchmarks/plot_pareto.py benchmarks/optimal_edges_results.json --out-dir figures

llm-files:
	$(PYTHON) generate_llm_files.py
