ENV ?= $(HOME)/.local/share/venvs/attention
PY = $(ENV)/bin/python
JUPYTER = $(ENV)/bin/jupyter
JOBS ?= 4
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: help lab baseline core all verify notebooks report clean
help:
	@echo "make lab | baseline | core | all | verify | notebooks | report | clean"

lab:
	$(JUPYTER) lab attention.ipynb

baseline:
	$(PY) run.py baseline --jobs $(JOBS)

core:
	$(PY) run.py core --jobs $(JOBS)
	$(PY) check.py

all:
	$(PY) run.py all --jobs $(JOBS)
	$(PY) check.py --extensions
	$(MAKE) notebooks report

verify:
	$(PY) -m pip check
	$(PY) check.py --extensions --replay

notebooks:
	$(JUPYTER) nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=attention attention.ipynb

report:
	latexmk -pdf -silent -halt-on-error -interaction=nonstopmode report.tex
	latexmk -silent -c report.tex

clean:
	latexmk -silent -C report.tex 2>/dev/null || true
	rm -f report.aux report.log report.out report.fls report.fdb_latexmk report.synctex.gz
