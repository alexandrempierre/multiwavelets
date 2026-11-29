LOC = .venv
PYTHON = $(LOC)/bin/python
PIP = $(LOC)/bin/pip
TESTS = tests


run: $(LOC)/bin/activate
	cd .. && $(CURDIR)/$(PYTHON) -m $(notdir $(CURDIR)).experiments --out $(CURDIR)/results


test: $(LOC)/bin/activate
	$(LOC)/bin/pytest $(TESTS)/step_*.py $(TESTS)/test_*.py


$(LOC)/bin/activate: requirements.txt
	python3 -m venv $(LOC)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt


clean:
	rm -rf __pycache__
	rm -rf .venv