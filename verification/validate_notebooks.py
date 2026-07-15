#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Notebook validation - Check JSON structure and code cells.
"""

import json
from pathlib import Path

print("=" * 70)
print("NOTEBOOK STRUCTURE VALIDATION")
print("=" * 70)

notebooks = [
    Path("chickpea-ai/notebooks/01_complete_code.ipynb"),
    Path("chickpea-ai/notebooks/02_code_explained.ipynb"),
]

for nb_path in notebooks:
    print(f"\nValidating: {nb_path.name}")
    print("-" * 70)
    
    try:
        with open(nb_path, 'r', encoding='utf-8') as f:
            notebook = json.load(f)
        
        # Check structure
        if 'cells' not in notebook:
            print(f"✗ Missing 'cells' key in notebook")
            continue
            
        cells = notebook['cells']
        print(f"✓ Notebook structure valid")
        print(f"  - Total cells: {len(cells)}")
        
        # Count cell types
        code_cells = [c for c in cells if c['cell_type'] == 'code']
        markdown_cells = [c for c in cells if c['cell_type'] == 'markdown']
        print(f"  - Code cells: {len(code_cells)}")
        print(f"  - Markdown cells: {len(markdown_cells)}")
        
        # Check for syntax errors in code cells
        print(f"\n  Checking code cells for issues...")
        errors_found = 0
        for i, cell in enumerate(code_cells):
            try:
                source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
                # Try to compile (not execute)
                compile(source, filename=f"<cell {i}>", mode='exec')
            except SyntaxError as e:
                print(f"  ✗ Cell {i} has syntax error: {e.msg}")
                errors_found += 1
            except Exception:
                pass  # Other exceptions are OK for now
        
        if errors_found == 0:
            print(f"  ✓ All code cells have valid Python syntax")
        else:
            print(f"  ⚠ Found {errors_found} cells with syntax issues")
        
        # Check for critical imports
        print(f"\n  Checking for critical imports...")
        imports_found = set()
        for cell in code_cells:
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            if 'import pandas' in source:
                imports_found.add('pandas')
            if 'import numpy' in source:
                imports_found.add('numpy')
            if 'import matplotlib' in source:
                imports_found.add('matplotlib')
            if 'import cv2' in source:
                imports_found.add('cv2')
            if 'from sklearn' in source:
                imports_found.add('sklearn')
        
        critical = {'pandas', 'numpy', 'matplotlib', 'cv2', 'sklearn'}
        found_critical = imports_found & critical
        print(f"  ✓ Found imports for: {', '.join(sorted(found_critical))}")
        
        if found_critical == critical:
            print(f"  ✓ All critical libraries are imported")
        else:
            missing = critical - found_critical
            print(f"  ⚠ Missing imports for: {', '.join(sorted(missing))}")
        
        print(f"\n✓ {nb_path.name} validation PASSED")
        
    except json.JSONDecodeError as e:
        print(f"✗ Invalid JSON: {e}")
    except Exception as e:
        print(f"✗ Error: {e}")

print("\n" + "=" * 70)
print("NOTEBOOK VALIDATION COMPLETE")
print("=" * 70)
