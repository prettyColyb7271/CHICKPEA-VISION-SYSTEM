#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# COMPLETE CODES

#### SUBJECT:
*INTELLIGENT CONTROL*

#### TEACHER:
*VICTOR HUGO BENITEZ BALTAZAR*

#### TEAM:
*Linda Alessandra López Bay*

### JUPYTER NOTE FILE:
*Complete Codes*

# # COMPLETE CODES
# 
# #### SUBJECT:
# *INTELLIGENT CONTROL*
# 
# #### TEACHER:
# *VICTOR HUGO BENITEZ BALTAZAR*
# 
# #### TEAM:
# *Linda Alessandra López Bay*
# 
# ### JUPYTER NOTE FILE:
# *Complete Codes*

# ### Configuration the Python Path
# 
# This notebook is located in the `chickpea-ai/notebooks/` directory, but it needs to import shared utility functions from `chickpea-ai/src/utils/`. 
# 
# When you run a Jupyter notebook, Python looks for imports in the current directory and the default system paths. However, `../src/` (the parent-parent directory) is **not** automatically included in Python's search path.
# 
# By explicitly adding `chickpea-ai/src/` to `sys.path`, we ensure that Python can find and import the `utils` module containing:
# - **Path definitions**: Dataset folders, figures, results directories
# - **Constants**: Valid category labels (Damaged, Healthy, Humidity, Rocks, Training)
# - **Helper functions**: Data validation and directory management
# 
# This approach keeps shared code centralized in one location, making it easy to maintain and update utilities without duplicating code in each notebook.

# In[ ]:


# Setup: Add chickpea-ai/src to path to import from shared utils
import sys
from pathlib import Path

notebook_dir = Path(".").resolve()
project_root = notebook_dir.parent.parent  # notebooks/.. = chickpea-ai, ../.. = CHICKPEA PROJECT
src_dir = project_root / "chickpea-ai" / "src"
sys.path.insert(0, str(src_dir))

# Import shared utilities (paths, constants, helper functions)
from utils import (
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    VALID_LABELS,
    ensure_processed_dir,
)

# This notebook contains the full end-to-end workflow: dataset generation, feature extraction, model training, evaluation, and validation on the holdout folder. The code below is left unchanged, but the comments and section labels are kept in English for easier documentation and article writing.

# In[ ]:


# ==========================================================
# PHASE A: LIBRARY IMPORT
# ==========================================================
# Import the libraries needed for data handling,
# image processing, and visualization

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pathlib
import cv2
import numpy as np  # IMPORTANT for mathematical calculations

output_folder = "translate_english"
os.makedirs(output_folder, exist_ok=True)

# ### K-Fold Cross-Validation (Gemini Route)
# To confirm stability of results, **StratifiedKFold** (5 folds) is applied on the same feature set.
# StratifiedKFold is preferred over plain KFold because it preserves class proportions in each fold.
# This answers the reviewer question: *"Are these results stable or seed-dependent?"*
# 

# In[ ]:


def generate_chickpea_sensor_dataset(base_path, csv_name="dataset_chickpea.csv"):

# ### Feature Importance Analysis — CART (Gemini Route)
# 
# Which color channel (R, G, B) and which statistic (mean, std, RMS) is most discriminative for classifying chickpea images?

# In[ ]:


# ==========================================================
# PHASE C.2 — FEATURE IMPORTANCE ANALYSIS (Gemini Route)
# ==========================================================
# Determine which color channel & statistic
# contributes most to CART classification.

# Extract feature importances from the Gemini CART model
# clf was trained in the Gemini block (max_depth=4).
# feature_importances_ gives the weighted Gini reduction for
# each feature across all tree nodes.

importances_g = clf.feature_importances_
feat_names_g  = X.columns

df_imp_g = pd.DataFrame({
    'feature': feat_names_g,
    'importance': importances_g
}).sort_values('importance', ascending=False).reset_index(drop=True)

# ── Build styled figure ────────────────────────────────────
fig_g, ax_g = plt.subplots(figsize=(9, 5))
fig_g.patch.set_facecolor('#0d3d36')
ax_g.set_facecolor('#0d3d36')

palette_g = ['#f0c040' if i == 0 else ('#5ccea0' if i < 4 else '#3aab78')
             for i in range(len(df_imp_g))]
bars_g = ax_g.barh(df_imp_g['feature'], df_imp_g['importance'],
                   color=palette_g, edgecolor='none', height=0.6)
ax_g.invert_yaxis()

ax_g.set_xlabel('Gini Importance', color='#c8e6d4', fontsize=11)
ax_g.set_title('Feature Importance — CART Decision Tree (Gemini Route)',
               color='#f0c040', fontsize=13, fontweight='bold', pad=14)

ax_g.tick_params(colors='#c8e6d4', labelsize=9)
ax_g.spines['left'].set_color('#c8e6d4')
ax_g.spines['bottom'].set_color('#c8e6d4')
ax_g.spines['top'].set_visible(False)
ax_g.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(output_folder, 'feature_importance_gemini.png'), dpi=150, facecolor='#0d3d36')
plt.show()

print("\n✓ Feature importance chart saved: feature_importance_gemini.png")

# #### Interpretation — Color channels & statistics (Gemini Route)
# 
# The CART model assigns importance via **Gini impurity reduction** at each split node.
# The 9 features combine three statistics × three color channels (B = Blue, G = Green, R = Red):
# 
# | Statistic | What it captures |
# |---|---|
# | **mean** | Average pixel intensity → overall hue/color tone of the chickpea |
# | **std** | Pixel spread / texture roughness → surface irregularities, mold spots |
# | **RMS** | Signal energy → brightness level, sensitive to specular reflections & moisture |
# 
# **Discriminative hierarchy (from training photos):**
# - The **mean** is typically the dominant statistic because healthy chickpeas, damaged ones, and rocks differ primarily in overall color tone (beige/cream vs. brownish vs. gray).
# - The **R (red)** channel carries the most information for warm organic categories: healthy and humid chickpeas have a characteristic warm hue that stands out clearly in the red band.
# - The **B (blue)** channel helps separate rocks and inorganic material (flatter, grayer spectral response with lower blue absorption).
# - The **std** becomes critical for the *Humedad* class: moisture creates uneven dark patches that sharply raise pixel variance.
# - The **RMS** closely tracks the mean for uniform surfaces but diverges when specular highlights appear (wet, shiny, or broken chickpeas).
# 
# > As you capture and add more training photos via the ESP32 camera, re-running this cell will automatically update the importance chart and ranking—no manual changes needed.
# 

# In[ ]:


def generate_chickpea_sensor_dataset(base_path, csv_name="dataset_chickpea.csv"):

# ### K-Fold Cross-Validation (ChatGPT Route)
# Same StratifiedKFold procedure for the ChatGPT model (9 features, max_depth=5).
# Compare the k-fold mean with the 70/30 split accuracy to verify result stability.
# 

# In[ ]:


# ==========================================================
# PHASE E.1 — K-FOLD CROSS-VALIDATION (ChatGPT Route)
# ==========================================================

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring='accuracy')

split_acc_c = accuracy_score(y_test, y_pred)

print("=" * 55)
print("  K-FOLD CROSS-VALIDATION — ChatGPT Route")
print("=" * 55)
print(f"  Per-fold scores : {[round(s, 3) for s in scores]}")
print(f"  K-Fold Accuracy : {scores.mean():.3f} \u00b1 {scores.std():.3f}")
print(f"  70/30 split     : {split_acc_c:.3f}")
diff = abs(scores.mean() - split_acc_c)
label = "CONSISTENT" if diff < 0.06 else "CHECK — possible variance"
print(f"  Consistency     : {label} (diff = {diff:.3f})")
print("=" * 55)


# ### Feature Importance Analysis — CART (ChatGPT Route)
# 
# Which color channel (R, G, B) and which statistic (mean, std, RMS) is most discriminative for classifying chickpea images?

# In[ ]:


# ==========================================================
# PHASE E.2 — FEATURE IMPORTANCE ANALYSIS (ChatGPT Route)
# ==========================================================
# Task 3.3 — Determine which color channel & statistic
# contributes most to CART classification.

importances_c = clf.feature_importances_
feat_names_c  = X.columns

df_imp_c = pd.DataFrame({
    'feature': feat_names_c,
    'importance': importances_c
}).sort_values('importance', ascending=False).reset_index(drop=True)

# ── Styled figure (matches K-Fold card palette) ────────────
fig_c, ax_c = plt.subplots(figsize=(9, 5))
fig_c.patch.set_facecolor('#0d3d36')
ax_c.set_facecolor('#0d3d36')

palette_c = ['#f0c040' if i == 0 else ('#5ccea0' if i < 4 else '#3aab78')
             for i in range(len(df_imp_c))]
bars_c = ax_c.barh(df_imp_c['feature'], df_imp_c['importance'],
                   color=palette_c, edgecolor='none', height=0.6)
ax_c.invert_yaxis()

ax_c.set_xlabel('Gini Importance', color='#c8e6d4', fontsize=11)
ax_c.set_title('Feature Importance — CART Decision Tree  (ChatGPT Route)',
               color='#f0c040', fontsize=13, fontweight='bold', pad=14)
ax_c.tick_params(colors='#c8e6d4', labelsize=10)
for sp in ax_c.spines.values():
    sp.set_edgecolor('#2a6e5a')

for bar, val in zip(bars_c, df_imp_c['importance']):
    ax_c.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
              f'{val:.3f}', va='center', color='#c8e6d4', fontsize=9)

plt.tight_layout()

# ── Auto-save at 300 dpi for article ──────────────────────
save_path_imp_c = os.path.join(output_folder, 'feature_importance_ChatGPT.png')
plt.savefig(save_path_imp_c, dpi=300, bbox_inches='tight',
            facecolor=fig_c.get_facecolor())
plt.show()
print(f"  Chart saved at 300 dpi  →  {save_path_imp_c}")

# ── Ranked table ───────────────────────────────────────────
print("\n  FEATURE IMPORTANCE RANKING — ChatGPT Route")
print("  " + "=" * 48)
for _, row in df_imp_c.iterrows():
    bar_len = int(row['importance'] * 30)
    print(f"  {row['feature']:<12} {'█' * bar_len:<30}  {row['importance']:.4f}")
print("  " + "=" * 48)
top1_c = df_imp_c.iloc[0]
print(f"\n  Most discriminative feature : {top1_c['feature']}  ({top1_c['importance']:.4f})")


# #### Interpretation — Color channels & statistics (ChatGPT Route)
# 
# The CART model assigns importance via **Gini impurity reduction** at each split node.
# The 9 features combine three statistics × three color channels (B = Blue, G = Green, R = Red):
# 
# | Statistic | What it captures |
# |---|---|
# | **mean** | Average pixel intensity → overall hue/color tone of the chickpea |
# | **std** | Pixel spread / texture roughness → surface irregularities, mold spots |
# | **RMS** | Signal energy → brightness level, sensitive to specular reflections & moisture |
# 
# **Discriminative hierarchy (from training photos):**
# - The **mean** is typically the dominant statistic because healthy chickpeas, damaged ones, and rocks differ primarily in overall color tone (beige/cream vs. brownish vs. gray).
# - The **R (red)** channel carries the most information for warm organic categories: healthy and humid chickpeas have a characteristic warm hue that stands out clearly in the red band.
# - The **B (blue)** channel helps separate rocks and inorganic material (flatter, grayer spectral response with lower blue absorption).
# - The **std** becomes critical for the *Humedad* class: moisture creates uneven dark patches that sharply raise pixel variance.
# - The **RMS** closely tracks the mean for uniform surfaces but diverges when specular highlights appear (wet, shiny, or broken chickpeas).
# 
# > As you capture and add more training photos via the ESP32 camera, re-running this cell will automatically update the importance chart and ranking—no manual changes needed.
# 

# ## BLIND VALIDATION (Entrenamiento Folder - Unseen Images)
# 
# **Protocol B** — Validation with completely new images never seen during training.
# The "Entrenamiento" folder (~60 images labeled by filename: `Sanos_001.png`, `Humedad_042.png`, etc.)
# serves as a rigorous hold-out test. Results typically differ from 70/30 split, demonstrating real-world robustness.
# 
# **Two evaluation protocols in this work:**
# - **Protocol A:** 70/30 stratified split (accuracy ≈ 97%, reported in confusion matrix)
# - **Protocol B:** Hold-out blind validation (accuracy varies by capture conditions, reported in results table below)
# The difference is expected and reflects true generalization capability.
# 

# In[ ]:


# ==========================================================
# BLIND VALIDATION WITH TRAINING FOLDER
# ==========================================================

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

df_blind = df[df['Class'] == 'Training'].copy()

if not df_blind.empty:
    # Extract ground truth from filename prefix
    df_blind['filename_base'] = df_blind['filename'].str.split('_').str[0]
    df_blind['ground_truth_label'] = df_blind['filename_base']
    
    # Prepare and predict
    X_blind = df_blind.drop(columns=['Class', 'filename', 'read_path', 'filename_base', 'ground_truth_label'], errors='ignore')
    y_blind_pred = clf.predict(X_blind)
    df_blind['ai_prediction'] = y_blind_pred
    
    # Calculate metrics
    y_blind_true = df_blind['ground_truth_label']
    acc_blind = accuracy_score(y_blind_true, y_blind_pred)
    prec_blind = precision_score(y_blind_true, y_blind_pred, average='weighted', zero_division=0)
    rec_blind = recall_score(y_blind_true, y_blind_pred, average='weighted', zero_division=0)
    f1_blind = f1_score(y_blind_true, y_blind_pred, average='weighted', zero_division=0)
    
    print("\n" + "=" * 60)
    print("  PROTOCOL B: BLIND VALIDATION (Training Folder)")
    print("=" * 60)
    print(f"  Total unseen images:       {len(df_blind)}")
    print(f"  Accuracy (weighted):       {acc_blind:.4f}  ({acc_blind*100:.2f}%)")
    print(f"  Precision (weighted):      {prec_blind:.4f}  ({prec_blind*100:.2f}%)")
    print(f"  Recall (weighted):         {rec_blind:.4f}  ({rec_blind*100:.2f}%)")
    print(f"  F1-Score (weighted):       {f1_blind:.4f}")
    print("=" * 60)
    print(classification_report(y_blind_true, y_blind_pred, digits=3, zero_division=0))
    
    # Save results
    df_blind_results = df_blind[['filename', 'ground_truth_label', 'ai_prediction']].copy()
    df_blind_results['result'] = (df_blind_results['ground_truth_label'] == df_blind_results['ai_prediction']).map(
        {True: 'CORRECT', False: 'ERROR'}
    )
    
    df_blind_results.to_csv(os.path.join(output_folder, 'blind_validation_results.csv'), index=False)
    
    df_summary = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Total Samples'],
        'Value': [f'{acc_blind:.4f}', f'{prec_blind:.4f}', f'{rec_blind:.4f}', f'{f1_blind:.4f}', str(len(df_blind))]
    })
    df_summary.to_csv(os.path.join(output_folder, 'blind_validation_summary.csv'), index=False)
    print("\n✓ Blind validation results saved to CSVs")
else:
    print("  ✗ No Training folder found.")

# ### Interpretation: Why Blind Validation Matters
# 
# This Protocol B experiment differentiates this work from typical machine learning projects.
# The blind validation set (Entrenamiento folder) was never seen during training or model selection.
# Its images were captured independently, likely under different lighting or seasonal conditions.
# 
# **Expected outcome:** Accuracy typically **≤ Protocol A** (70/30 split). This is normal and healthy.
# If accuracy remains above 90%, the model generalizes well. If it drops below 85%, consider:
# - Retraining on augmented data (synthetic lighting shifts, rotations, etc.)
# - Collecting more Entrenamiento images with diverse conditions
# - Adjusting max_depth or feature normalization
# 
# For the article: Report both protocols in Section 7 (Validation). Emphasize that the blind validation
# demonstrates the model's robustness to real-world capture variability and not artificial train/test splits.
# 

# In[ ]:



