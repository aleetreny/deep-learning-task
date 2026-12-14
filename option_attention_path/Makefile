ENV ?= $(HOME)/.local/share/venvs/attention
PY = $(ENV)/bin/python
JUPYTER = $(ENV)/bin/jupyter
JOBS ?= 4
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: help lab baseline core all verify notebooks clean
help:
	@echo "make lab | baseline | core | all | verify | notebooks | clean"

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
	$(MAKE) notebooks

verify:
	$(PY) -m pip check
	$(PY) check.py --extensions --replay

notebooks:
	$(JUPYTER) nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=attention attention.ipynb

clean:
	rm -f *.aux *.log *.out *.fls *.fdb_latexmk *.synctex.gz
