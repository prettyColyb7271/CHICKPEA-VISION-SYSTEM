# Verification & Development Scripts

This folder contains **development and quality assurance scripts** used during the project's validation phase. These scripts are **not required** for normal usage of the Chickpea AI project.

---

## Purpose

These scripts were created to:
1. Validate that all code, notebooks, and dependencies are correct
2. Ensure the project is production-ready before GitHub upload
3. Provide tools for developers to verify system integrity after installation

---

## Scripts

### 1. `validation_check.py`
**Purpose:** System-wide validation check

Validates:
- All Python imports and dependencies
- Utils module functionality
- Flask application imports
- Dataset file structure
- CSV file for duplicates
- Path configurations

**Usage:**
```bash
python verification/validation_check.py
```

**Expected Output:**
```
[1/6] Utils Import: ✓ PASSED
[2/6] Library Availability: ✓ PASSED
[3/6] Flask App: ✓ PASSED
[4/6] Notebook Structures: ✓ PASSED
[5/6] Dataset Paths: ✓ PASSED
[6/6] CSV Files: ✓ PASSED
Status: PROJECT READY
```

---

### 2. `validate_notebooks.py`
**Purpose:** Notebook structure and syntax validation

Validates:
- Notebook JSON structure integrity
- Code cell Python syntax
- Critical imports in notebooks
- Notebook cell count and organization

**Usage:**
```bash
python verification/validate_notebooks.py
```

**Expected Output:**
```
Notebook: 01_complete_code.ipynb
  ✓ Valid JSON structure
  ✓ All code cells compile
  ✓ Critical imports present
  Status: VALID

Notebook: 02_code_explained.ipynb
  ✓ Valid JSON structure
  ✓ All code cells compile
  ✓ Critical imports present
  Status: VALID
```

---

### 3. `run_kfold.py`
**Purpose:** K-Fold cross-validation testing

Runs 5-fold stratified cross-validation on the Chickpea model to:
- Test model stability across different data splits
- Generate cross-validation metrics
- Verify reproducibility of results

**Usage:**
```bash
python verification/run_kfold.py
```

---

### 4. `01_complete_code_script.py` & `02_code_explained_script.py`
**Purpose:** Standalone Python exports of the Jupyter notebooks

These are extracted versions of the complete Jupyter notebooks for:
- Running as pure Python scripts without Jupyter
- CI/CD pipeline integration
- Batch processing

---

## When to Use These Scripts

### ✅ Use These Scripts If:
- You want to verify the installation is correct
- You're setting up the project in a new environment
- You want to ensure all dependencies are working
- You're developing or extending the project
- You need to debug import issues

### ❌ Don't Need These Scripts If:
- You're just running `python app.py` to use the web interface
- You've already verified the installation once
- You're only using the pre-trained models
- You're not modifying any code or notebooks

---

## Quick Verification Checklist

After installing the project, run this to verify everything works:

```bash
# 1. Install dependencies (from project root)
pip install -r requirements.txt

# 2. Run validation checks
python verification/validation_check.py

# 3. Check notebooks
python verification/validate_notebooks.py

# 4. Try the web app
python app.py
```

If all scripts pass, your installation is correct and you're ready to use the project.

---

## Output Files in This Folder

- `VALIDATION_REPORT.md` — Final validation report generated during QA phase
- `01_output.txt` — Output from 01_complete_code_script.py

These files document the validation results and can be safely ignored unless you need to review historical validation data.

---

## For Developers

If you're extending or modifying the project:

1. Run `validation_check.py` after making changes to verify nothing broke
2. Update notebooks in `chickpea-ai/notebooks/`
3. Re-run `validate_notebooks.py` to ensure syntax is correct
4. Test the web app with `python app.py`

---

## Questions?

Refer to the main `README.md` in the project root for general project information.
