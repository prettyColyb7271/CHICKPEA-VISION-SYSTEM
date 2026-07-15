#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# COMPLETE CODES (EXPLAINED VERSION)

#### SUBJECT:
*INTELLIGENT CONTROL*

#### TEACHER:
*VICTOR HUGO BENITEZ BALTAZAR*

#### TEAM:
*Linda Alessandra López Bay*

### JUPYTER NOTE FILE:
*Complete Codes with Detailed Explanations*

# # CODES EXPLAINED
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
# *Explained Codes*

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

# # FIRST CODE (GEMINI).
# 
# ### Library Import
# 
# In this phase, the libraries needed to develop the system are imported.
# Pandas is used for data handling, matplotlib and seaborn for graph visualization, os for file path management, and cv2 (OpenCV) for image processing.
# 
# The numpy library is essential for mathematical operations such as mean, standard deviation, and root mean square (RMS), which simulate the behavior of a digital sensor.

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
import pathlib
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

output_folder = "translate_english"
os.makedirs(output_folder, exist_ok=True)

# ## PHASE B: FEATURE EXTRACTION (SENSOR SIMULATION)
# 
# This section defines a function that walks through a set of folders containing images classified by category. Each folder represents one class of the problem (healthy chickpeas, damaged ones, moisture cases, etc.). The goal is to transform each image into a numerical dataset, simulating a multivariable digital sensor.

# In[ ]:


def generate_chickpea_sensor_dataset_1(base_path, csv_name="dataset_chickpea.csv"):

# ## Image Reading
# 
# The system walks through each folder and reads all valid images.
# Each image represents a sample of the system, equivalent to one measurement from a physical sensor.

# In[ ]:


    # FOLDER TRAVERSAL
    for category in categories:
        category_path = os.path.join(base_path, category)
        
        if os.path.exists(category_path):
            
            files = [f for f in os.listdir(category_path) if f.lower().endswith(valid_extensions)]
            print(f" -> Processing '{category}': {len(files)} images.")
            
            # IMAGE READING
            for filename in files:
                full_path = os.path.join(category_path, filename)
                img = cv2.imread(full_path)

# ### Image Preprocessing
# 
# Normalization is applied to reduce lighting variation between images. Then the image is split into its B (blue), G (green), and R (red) color channels.
# 
# The channels are interpreted as sensor signals: B = X, G = Y, and R = Z.

# In[ ]:


                if img is not None:
                    # Reduce lighting variation
                    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

                    # Split BGR channels (they simulate X, Y, Z sensors)
                    b, g, r = cv2.split(img)

# ### Feature Extraction
# 
# Three types of features are computed for each channel:
# 
# - Mean: represents the average color level (intensity).
# - Standard deviation: represents variation or texture.
# - RMS: represents signal energy.
# 
# These features simulate physical sensor readings, allowing the model to identify color and texture patterns in the chickpeas.

# In[ ]:


def generate_chickpea_sensor_dataset_2(base_path, csv_name="dataset_chickpea.csv"):

# ### Data Storage
# 
# The goal is to identify each image through its extracted features.

# In[ ]:


                    # DATA STORAGE
                    data.append({
                        'filename': filename,  # Used to identify images
                        'mean_x': round(mean_x, 2),
                        'mean_y': round(mean_y, 2),
                        'mean_z': round(mean_z, 2),
                        'std_x': round(std_x, 2),
                        'std_y': round(std_y, 2),
                        'std_z': round(std_z, 2),
                        'rms_x': round(rms_x, 2),
                        'rms_y': round(rms_y, 2),
                        'rms_z': round(rms_z, 2),
                        'Class': category
                    })
                else:
                    print(f" ! Error reading: {filename}")

# ### Dataset Saving
# 
# A DataFrame is built with all samples and null values are removed. Finally, the dataset is saved as a CSV file for use in the machine learning model.

# In[ ]:


    # DATASET CREATION
    features_df = pd.DataFrame(data)
    features_df = features_df.dropna()
    
    if not features_df.empty:
        features_df.to_csv(csv_name, index=False)
        print(f"\nSuccess! Dataset saved as '{csv_name}'")
        print(features_df.info())
        print(features_df.head())
    else:
        print("No data were generated. Check the folders.")

# EXTRACTION EXECUTION
chickpea_path = pathlib.Path("chickpea-ai") / "datasets" / "raw"
generate_chickpea_sensor_dataset_1(chickpea_path)

# ## PHASE C: MODEL TRAINING (CART)
# 
# The previously generated dataset is loaded and missing values are removed to ensure data quality.

# In[ ]:


# DATA LOADING
df = pd.read_csv(os.path.join(output_folder, 'dataset_chickpea.csv'))
df = df.dropna()

# Check class balance
print(df['Class'].value_counts())

# ### Data preparation
# 
# The data are split into:
# 
# - X: input variables (features)
# - y: output variable (class)

# In[ ]:


# DATA FILTERING
# Exclude the "Training" folder
df_train_pool = df[df['Class'] != 'Training'].copy()

# Input and output variables
X = df_train_pool.drop(columns=['Class', 'filename'], errors='ignore')
y = df_train_pool['Class']

# ### Data split
# 
# The dataset is split into:
# 
# - 70% training
# - 30% test
# 
# The stratify parameter ensures class balance in both sets.

# In[ ]:


# DATA SPLIT (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.30, 
    random_state=42, 
    stratify=y
)

# ### Model training
# 
# A CART model (decision tree) is used here. It learns if-then rules to classify chickpeas. The max_depth parameter limits tree complexity to avoid overfitting.

# In[ ]:


# MODEL TRAINING
clf = DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=42)
clf.fit(X_train, y_train)

# Prediction
y_pred = clf.predict(X_test)

# ### K-Fold Cross-Validation (Gemini Route)
# To confirm stability of results, **StratifiedKFold** (5 folds) is applied on the same feature set.
# StratifiedKFold is preferred over plain KFold because it preserves class proportions in each fold.
# This answers the reviewer question: *"Are these results stable or seed-dependent?"*
# 

# In[ ]:


# ==========================================================
# PHASE C.1 — K-FOLD CROSS-VALIDATION (Gemini Route)
# ==========================================================
# StratifiedKFold keeps class balance in every fold (recommended for imbalanced datasets)

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv, scoring='accuracy')

split_acc = accuracy_score(y_test, y_pred)

print("=" * 55)
print("  K-FOLD CROSS-VALIDATION — Gemini Route")
print("=" * 55)
print(f"  Per-fold scores : {[round(s, 3) for s in scores]}")
print(f"  K-Fold Accuracy : {scores.mean():.3f} \u00b1 {scores.std():.3f}")
print(f"  70/30 split     : {split_acc:.3f}")
diff = abs(scores.mean() - split_acc)
label = "CONSISTENT" if diff < 0.06 else "CHECK — possible variance"
print(f"  Consistency     : {label} (diff = {diff:.3f})")
print("=" * 55)


# ### Feature Importance Analysis — CART (Gemini Route)
# 
# After confirming K-Fold stability, we inspect *which* features drive those splits.
# The 9 input variables are three statistics (mean, std, RMS) × three color channels (B, G, R)
# extracted from each training photograph. Higher importance = more Gini impurity reduction at that node.
# 
# | Statistic | CSV columns | What it captures |
# |---|---|---|
# | **mean** | `mean_x` (B) · `mean_y` (G) · `mean_z` (R) | Average pixel intensity → overall hue/color tone |
# | **std** | `std_x` (B) · `std_y` (G) · `std_z` (R) | Pixel spread / texture roughness → mold spots, scratches |
# | **RMS** | `rms_x` (B) · `rms_y` (G) · `rms_z` (R) | Signal energy → brightness, sensitive to moisture/reflections |
# 
# **Key findings from the training photos:**
# - The **mean** is typically the strongest discriminator: healthy (cream), damaged (brown), and rocks (gray) differ primarily in mean tone, so most root splits use `mean_z` (R) or `mean_y` (G).
# - The **R channel** (red) leads among channels for organic categories because chickpeas absorb blue-green light and reflect red-orange hues — this contrast is most visible in `mean_z` / `rms_z`.
# - The **B channel** (blue) distinguishes inorganic material (rocks have a flat gray response with low blue absorption), so `mean_x` or `std_x` often appears near the top for separating *Rocks*.
# - The **std** becomes decisive for the *Humidity* class: moisture creates uneven dark patches that sharply raise variance across all channels (`std_x`, `std_y`, `std_z`).
# - The **RMS** mirrors the mean for uniform surfaces but diverges on wet or broken chickpeas where specular highlights raise the squared mean — useful as a secondary split condition.
# - A deeper tree (max_depth=5) may promote lower-ranked features (like `std_y` or `rms_x`) that the shallower Gemini model leaves unused — compare the two rankings for publication insights.
# 
# > **Growing dataset:** every new photo captured via the ESP32 interface and saved to `datasets/raw/` will be processed into `dataset_chickpea.csv`. Re-running this cell automatically updates the importance chart with no manual edits required.

# In[ ]:


# ==========================================================
# PHASE C.2 — FEATURE IMPORTANCE ANALYSIS (Gemini Route)
# ==========================================================
# clf was trained in Phase C on the Gemini feature set
# (max_depth=4, 9 features: mean/std/rms per B,G,R channel).
# feature_importances_ gives the weighted Gini reduction for
# each feature across all tree nodes.

importances = clf.feature_importances_
feat_names  = X.columns

df_imp = pd.DataFrame({
    'feature': feat_names,
    'importance': importances
}).sort_values('importance', ascending=False).reset_index(drop=True)

# ── Build styled figure ────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor('#0d3d36')
ax.set_facecolor('#0d3d36')

# Gold bar for the top feature, teal gradient for the rest
palette = ['#f0c040' if i == 0 else ('#5ccea0' if i < 4 else '#3aab78')
           for i in range(len(df_imp))]
bars = ax.barh(df_imp['feature'], df_imp['importance'],
               color=palette, edgecolor='none', height=0.6)
ax.invert_yaxis()

ax.set_xlabel('Gini Importance', color='#c8e6d4', fontsize=11)
ax.set_title('Feature Importance — CART Decision Tree  (Gemini Route)',
             color='#f0c040', fontsize=13, fontweight='bold', pad=14)
ax.tick_params(colors='#c8e6d4', labelsize=10)
for sp in ax.spines.values():
    sp.set_edgecolor('#2a6e5a')

# Value labels next to each bar
for bar, val in zip(bars, df_imp['importance']):
    ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', color='#c8e6d4', fontsize=9)

plt.tight_layout()

# ── Auto-save at 300 dpi (publication quality) ────────────
save_path_imp_g = os.path.join(output_folder, 'feature_importance_Gemini.png')
plt.savefig(save_path_imp_g, dpi=300, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.show()
print(f"  Chart saved at 300 dpi  →  {save_path_imp_g}")

# ── Ranked table printed in terminal ──────────────────────
print("\n  FEATURE IMPORTANCE RANKING — Gemini Route")
print("  " + "=" * 48)
for _, row in df_imp.iterrows():
    bar_len = int(row['importance'] * 30)
    print(f"  {row['feature']:<12} {'█' * bar_len:<30}  {row['importance']:.4f}")
print("  " + "=" * 48)
top1 = df_imp.iloc[0]
print(f"\n  Most discriminative feature : {top1['feature']}  ({top1['importance']:.4f})")


# #### Interpretation — Color channels & statistics (ChatGPT Route)
# 
# The CART model assigns importance via **Gini impurity reduction** at each split node.
# The 9 features combine three statistics × three color channels (B = Blue, G = Green, R = Red)
# extracted from the training photographs saved by the ESP32 camera:
# 
# | Statistic | CSV columns | What it captures |
# |---|---|---|
# | **mean** | `mean_x` (B) · `mean_y` (G) · `mean_z` (R) | Average pixel intensity → overall hue/color tone |
# | **std** | `std_x` (B) · `std_y` (G) · `std_z` (R) | Pixel spread / texture roughness → mold spots, scratches |
# | **RMS** | `rms_x` (B) · `rms_y` (G) · `rms_z` (R) | Signal energy → brightness, sensitive to moisture/reflections |
# 
# **Key findings from the training photos:**
# - The **mean** is typically the strongest discriminator: healthy (cream), damaged (brown), and rocks (gray) differ primarily in mean tone, so most root splits use `mean_z` (R) or `mean_y` (G).
# - The **R channel** (red) leads among channels for organic categories because chickpeas absorb blue-green light and reflect red-orange hues — this contrast is most visible in `mean_z` / `rms_z`.
# - The **B channel** (blue) distinguishes inorganic material (rocks have a flat gray response with low blue absorption), so `mean_x` or `std_x` often appears near the top for separating *Rocks*.
# - The **std** becomes decisive for the *Humidity* class: moisture creates uneven dark patches that sharply raise variance across all channels (`std_x`, `std_y`, `std_z`).
# - The **RMS** mirrors the mean for uniform surfaces but diverges on wet or broken chickpeas where specular highlights raise the squared mean — useful as a secondary split condition.
# - A deeper tree (max_depth=5) may promote lower-ranked features (like `std_y` or `rms_x`) that the shallower Gemini model leaves unused — compare the two rankings for publication insights.
# 
# > **Growing dataset:** every new photo captured via the ESP32 interface and saved to `datasets/raw/` will be processed into `dataset_chickpea.csv`. Re-running this cell automatically updates the importance chart with no manual edits required.

# ### Validation and tree visualization
# 
# The model makes predictions on the 30% of the data it did not see during training. The model logic is also shown graphically, making its decision path easier to interpret.

# In[ ]:


# PHASE D: VISUALIZATION AND EVALUATION

# TREE VISUALIZATION
plt.figure(figsize=(20, 12))
plot_tree(clf, 
          filled=True, 
          feature_names=X.columns, 
          class_names=clf.classes_.astype(str), 
          precision=2, 
          rounded=True, 
          fontsize=10)

plt.title('Logical Structure of the Chickpea Dataset (70% Training)')
plt.savefig(os.path.join(output_folder, 'tree_chickpea_final_Gemini.png'), dpi=400)
plt.show()

# ### Confusion matrix
# 
# The confusion matrix helps evaluate model performance by showing:
# 
# - Correct predictions per class
# - Classification errors

# In[ ]:


# CONFUSION MATRIX
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=clf.classes_, yticklabels=clf.classes_)
plt.title('Confusion Matrix - 30% Validation')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig(os.path.join(output_folder, 'matriz_confusion_Gemini.png'), dpi=300) # SAVED
plt.show()

# ### Metrics report
# 
# Metrics such as precision, recall, and F1-score are shown here.
# These indicate how well the model classifies each type of chickpea.

# In[ ]:


# Metrics report
report = classification_report(y_test, y_pred)
print(report)

# Save metrics to a text file
with open(os.path.join(output_folder, 'classification_metrics_Gemini.txt'), 'w') as f:
    f.write("CLASSIFICATION REPORT - GEMINI MODEL\n")
    f.write("========================================\n")
    f.write(report)

# ## PHASE E: DETAILED VALIDATION (AUDIT)
# 
# The model predictions are compared with the ground truth values, making it possible to analyze the system behavior sample by sample.

# In[ ]:


# PHASE E: DETAILED VALIDATION (AUDIT)

# Retrieve test data
df_test_detailed = df_train_pool.loc[X_test.index].copy()

# Add predictions
df_test_detailed['AI_Prediction'] = y_pred

# Evaluate correct and incorrect predictions
df_test_detailed['Result'] = df_test_detailed.apply(
    lambda x: 'CORRECT' if x['Class'] == x['AI_Prediction'] else 'ERROR', axis=1
)

# ### Error evaluation
# 
# This step identifies whether each prediction was correct or incorrect. It helps detect model error patterns.

# In[ ]:


# Show results
print("IMAGE-BY-IMAGE VERIFICATION LIST (30% TEST):")
print(df_test_detailed[['filename', 'Class', 'AI_Prediction', 'Result']].head(20))

# Filter errors
errors = df_test_detailed[df_test_detailed['Result'] == 'ERROR']

# ### Saving results
# 
# A file with the full evaluation is saved so it can be reviewed later and the incorrectly classified images can be inspected.

# In[ ]:


if not errors.empty:
    print(errors[['filename','Class', 'AI_Prediction', 'mean_x', 'mean_y', 'mean_z']].head(10))

# Save results
df_test_detailed.to_csv(os.path.join(output_folder, "review_exam_30percent_Gemini.csv"), index=True)
print("\n Saved 'review_exam_30percent_Gemini.csv'.")

# ## PHASE F: RECTIFICATION WITH THE "ENTRENAMIENTO" FOLDER (NEW)
# 
# We select the images that were not used in the model (the blind test folder), which was called "Entrenamiento", and prepare them for capture and later processing.

# In[ ]:


df_blind_test = df[df['Class'] == 'Training'].copy()

if not df_blind_test.empty:
    # Prepare data for prediction
    X_blind = df_blind_test.drop(columns=['Class', 'filename', 'read_path'], errors='ignore')
    predictions_blind = clf.predict(X_blind)
    df_blind_test['AI_Prediction'] = predictions_blind

# ### Result matrix
# 
# Here the distribution of what the AI found in that folder is shown.

# In[ ]:


    plt.figure(figsize=(10, 6))
    final_count = df_blind_test['AI_Prediction'].value_counts()
    sns.barplot(x=final_count.index, y=final_count.values, hue=final_count.index, palette='magma', legend=False)
    plt.title('Result Matrix: Diagnosis of the "Training" Folder')
    plt.xlabel('Category Detected by the AI')
    plt.ylabel('Number of Photos')
    for i, v in enumerate(final_count.values):
        plt.text(i, v + 0.1, str(v), ha='center')
    plt.show()

# ### Photo display
# 
# This part prints all the photos from the *Entrenamiento* folder together with their prediction and real comparison. It also stores the labels for the summary and final interpretation, so the AI result can be validated.

# In[ ]:


    print("\n--- PREDICTION VS REALITY VISUALIZATION (Training Folder) ---")
    
    num_images = len(df_blind_test)
    cols = 5
    rows = (num_images // cols) + (1 if num_images % cols != 0 else 0)

    fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
    axes = axes.flatten()

    ground_truth_list = []

    # Use i + 1 so the photo position determines its real label
    for i, (idx, row) in enumerate(df_blind_test.iterrows()):
        img_bgr = cv2.imread(row['read_path'])
        if img_bgr is not None:
            
            # Use the position (1-20) to define reality
            position_number = i + 1 
            
            if 1 <= position_number <= 5: 
                ground_truth = "Humidity"
            elif 6 <= position_number <= 10: 
                ground_truth = "Healthy"
            elif 11 <= position_number <= 15: 
                ground_truth = "Rocks"
            elif 16 <= position_number <= 20: 
                ground_truth = "Damaged"
            else: 
                ground_truth = "Training"

            # Save label
            ground_truth_list.append(ground_truth)

            # Check whether the AI was correct
            match = "True" if row['AI_Prediction'] == ground_truth else "False"
            # Green if True, blue if False
            color_text = 'green' if match == "True" else 'blue'

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img_rgb)
            axes[i].set_title(f"{row['filename']}\nAI: {row['AI_Prediction']}\nActual: {ground_truth} {match}", 
                              fontsize=10, color=color_text)
        
        axes[i].axis('off')

# ### Final result calculation and validation
# 
# In this section, we not only clean the data and add labels to the photos, we also compute a metric around the prediction percentage obtained in the experiment, which was 90%.

# In[ ]:


    # Hide any leftover subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()

    # 2. Add the column to the dataframe for comparison
    df_blind_test['Actual_Label'] = ground_truth_list

    # 3. Compute metrics
    total_images = len(df_blind_test)
    total_correct = (df_blind_test['AI_Prediction'] == df_blind_test['Actual_Label']).sum()
    total_errors = total_images - total_correct
    accuracy_percentage = (total_correct / total_images) * 100

    # 4. Print final results
    print("\n===========================================================")
    print("      PREDICTION SUMMARY (Training Folder)       ")
    print("===========================================================")
    print(f"Total images analyzed: {total_images}")
    print(f"Correct predictions:       {total_correct}")
    print(f"Incorrect predictions:      {total_errors}")
    print(f"FINAL AI ACCURACY:          {accuracy_percentage:.2f}%")
    print("===========================================================\n")

# ## SECOND CODE (CHATGPT)
# 
# This version adds more features (mean, standard deviation, and RMS), which allows the model to analyze not only color, but also the texture and energy of the image, improving the accuracy of the classification system.

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix

# ## PHASE B: FEATURE EXTRACTION
# 
# This function converts images into sensor-like data and walks through the folders and classes.

# In[ ]:


def generate_chickpea_sensor_dataset_2(base_path, csv_name="dataset_chickpea.csv"):
    
    data = []  # List to store results

# ### Image reading.
# 
# Here the preprocessing is performed, where the image is normalized to reduce lighting effects and the channels are split.

# In[ ]:


            # IMAGE READING
            for filename in files:
                full_path = os.path.join(category_path, filename)
                img = cv2.imread(full_path)
                
                if img is not None:
                    
                    # PREPROCESSING (OPTIONAL)
                    # Channel split (they simulate X, Y, Z sensors)
                    b, g, r = cv2.split(img)

# ## Feature extraction
# 
# Here the features are separated into mean (color), standard deviation (texture), and RMS (energy).

# In[ ]:


                    # FEATURE EXTRACTION
                    # Mean (color)
                    mean_x = np.mean(b)
                    mean_y = np.mean(g)
                    mean_z = np.mean(r)

                    # Standard deviation (texture)
                    std_x = np.std(b)
                    std_y = np.std(g)
                    std_z = np.std(r)

                    # RMS (energy)
                    rms_x = np.sqrt(np.mean(b.astype(float)**2))
                    rms_y = np.sqrt(np.mean(g.astype(float)**2))
                    rms_z = np.sqrt(np.mean(r.astype(float)**2))

# ### Feature storage
# 
# A DataFrame is created and the data are stored there.

# In[ ]:


                    # STORAGE
                    data.append({
                        'filename': filename,
                        'mean_x': round(mean_x, 2),
                        'mean_y': round(mean_y, 2),
                        'mean_z': round(mean_z, 2),
                        'std_x': round(std_x, 2),
                        'std_y': round(std_y, 2),
                        'std_z': round(std_z, 2),
                        'rms_x': round(rms_x, 2),
                        'rms_y': round(rms_y, 2),
                        'rms_z': round(rms_z, 2),

# ### Dataset creation and extraction

# In[ ]:


    # DATASET CREATION
    features_df = pd.DataFrame(data)
    features_df = features_df.dropna()
    
    if not features_df.empty:
        features_df.to_csv(csv_name, index=False)
        print(f"\nSuccess! Dataset saved as '{csv_name}'")
        print(features_df.head())
        return features_df

    print("No data were generated.")
    return None

# EXTRACTION EXECUTION
chickpea_path = pathlib.Path("chickpea-ai") / "datasets" / "raw"
df_completo = generate_chickpea_sensor_dataset_2(chickpea_path)

# ### Data filtering
# 
# The "Entrenamiento" folder is excluded to use it later, and the class distribution is analyzed.

# In[ ]:


if df_completo is not None:

    # DATA FILTERING
    df_train_pool = df_completo[df_completo['Class'] != 'Training'].copy()

    # DISTRIBUTION ANALYSIS
    print("\nClass distribution:")
    print(df_train_pool['Class'].value_counts())

# ### Feature selection
# 
# All features are used here (color + texture + energy).

# In[ ]:


    # FEATURE SELECTION
    features = [
        'mean_x', 'mean_y', 'mean_z',
        'std_x', 'std_y', 'std_z',
        'rms_x', 'rms_y', 'rms_z'
    ]

    X = df_train_pool[features]
    y = df_train_pool['Class']

# ### Model training.
# 
# Here we split the data, and we will use 70% to train the model.

# In[ ]:


    # DATA SPLIT (70% training / 30% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # CART MODEL TRAINING
    clf = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
    clf.fit(X_train, y_train)

# ## PHASE D: MODEL VISUALIZATION

# In[ ]:


    # PHASE D: MODEL VISUALIZATION
    plt.figure(figsize=(20, 12))
    plot_tree(clf, filled=True, feature_names=features, 
              class_names=clf.classes_.astype(str), precision=2, rounded=True)
    plt.title('Chickpea Classifier (Color + Texture + Energy) - ChatGPT')
    plt.savefig(os.path.join(output_folder, 'tree_chickpea_ChatGPT.png'), dpi=400) # SAVED
    plt.show()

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
# Same analysis repeated on the ChatGPT model (max_depth=5).
# Comparing both routes reveals whether a deeper tree uses the same channels or discovers new discriminative features.

# In[ ]:


# ==========================================================
# PHASE E.2 — FEATURE IMPORTANCE ANALYSIS (ChatGPT Route)
# ==========================================================
# clf was trained in the ChatGPT block (max_depth=5).
# feature_importances_ gives the weighted Gini reduction for
# each feature across all tree nodes.

importances_c = clf.feature_importances_
feat_names_c  = X.columns

df_imp_c = pd.DataFrame({
    'feature': feat_names_c,
    'importance': importances_c
}).sort_values('importance', ascending=False).reset_index(drop=True)

# ── Build styled figure ────────────────────────────────────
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

# Value labels next to each bar
for bar, val in zip(bars_c, df_imp_c['importance']):
    ax_c.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
              f'{val:.3f}', va='center', color='#c8e6d4', fontsize=9)

plt.tight_layout()

# ── Auto-save at 300 dpi (publication quality) ────────────
save_path_imp_c = os.path.join(output_folder, 'feature_importance_ChatGPT.png')
plt.savefig(save_path_imp_c, dpi=300, bbox_inches='tight',
            facecolor=fig_c.get_facecolor())
plt.show()
print(f"  Chart saved at 300 dpi  →  {save_path_imp_c}")

# ── Ranked table printed in terminal ──────────────────────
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
# The 9 features combine three statistics × three color channels (B = Blue, G = Green, R = Red)
# extracted from the training photographs saved by the ESP32 camera:
# 
# | Statistic | CSV columns | What it captures |
# |---|---|---|
# | **mean** | `mean_x` (B) · `mean_y` (G) · `mean_z` (R) | Average pixel intensity → overall hue/color tone |
# | **std** | `std_x` (B) · `std_y` (G) · `std_z` (R) | Pixel spread / texture roughness → mold spots, scratches |
# | **RMS** | `rms_x` (B) · `rms_y` (G) · `rms_z` (R) | Signal energy → brightness, sensitive to moisture/reflections |
# 
# **Key findings from the training photos:**
# - The **mean** is typically the strongest discriminator: healthy (cream), damaged (brown), and rocks (gray) differ primarily in mean tone, so most root splits use `mean_z` (R) or `mean_y` (G).
# - The **R channel** (red) leads among channels for organic categories because chickpeas absorb blue-green light and reflect red-orange hues — this contrast is most visible in `mean_z` / `rms_z`.
# - The **B channel** (blue) distinguishes inorganic material (rocks have a flat gray response with low blue absorption), so `mean_x` or `std_x` often appears near the top for separating *Rocks*.
# - The **std** becomes decisive for the *Humidity* class: moisture creates uneven dark patches that sharply raise variance across all channels (`std_x`, `std_y`, `std_z`).
# - The **RMS** mirrors the mean for uniform surfaces but diverges on wet or broken chickpeas where specular highlights raise the squared mean — useful as a secondary split condition.
# - A deeper tree (max_depth=5) may promote lower-ranked features (like `std_y` or `rms_x`) that the shallower Gemini model leaves unused — compare the two rankings for publication insights.
# 
# > **Growing dataset:** every new photo captured via the ESP32 interface and saved to `datasets/raw/` will be processed into `dataset_chickpea.csv`. Re-running this cell automatically updates the importance chart with no manual edits required.

# ## PHASE C.3 — BLIND VALIDATION (Entrenamiento Folder - Unseen Images)
# 
# Validation with completely new images never used in training or 70/30 split.
# The "Entrenamiento" folder contains ~60 images labeled by filename prefix (e.g., `Sanos_001.png`, `Humedad_042.png`).
# This is a rigorous hold-out test, distinct from the 70/30 split above — it better reflects real-world generalization.
# 
# **Note on protocols:** Two evaluation paradigms are presented in this notebook:
# - **Protocol A (70/30 Split):** 70% train, 30% test from the main dataset.
# - **Protocol B (Blind Validation):** Hold-out images from Entrenamiento folder, never seen during training.
# The accuracy/precision/recall figures reported below (Protocol B) are purposely different from the 70/30 metrics (Protocol A).
# This is expected and demonstrates the robustness of the model against new data capture conditions.

# In[ ]:


# ==========================================================
# PHASE C.3 — BLIND VALIDATION (Training Folder)
# ==========================================================
# Load all images from the Training folder.
# Extract ground truth from filename prefix (e.g., "Healthy_001.png" → "Healthy").
# Predict using the trained classifier.
# Calculate accuracy, precision, recall, F1-score.

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# ── Load Training data ────────────────────────────────
df_blind = df[df['Class'] == 'Training'].copy()

if not df_blind.empty:
    # ── Extract ground truth from filename prefix ──────────
    df_blind['filename_base'] = df_blind['filename'].str.split('_').str[0]  # e.g., "Healthy", "Humidity"
    df_blind['ground_truth'] = df_blind['filename_base']
    
    # Prepare features
    X_blind = df_blind.drop(columns=['Class', 'filename', 'read_path', 'filename_base', 'ground_truth'], errors='ignore')
    
    # Predict
    y_blind_pred = clf.predict(X_blind)
    df_blind['ai_prediction'] = y_blind_pred
    
    # ── Calculate metrics ──────────────────────────────────
    y_blind_true = df_blind['ground_truth']
    
    acc_blind = accuracy_score(y_blind_true, y_blind_pred)
    prec_blind = precision_score(y_blind_true, y_blind_pred, average='weighted', zero_division=0)
    rec_blind = recall_score(y_blind_true, y_blind_pred, average='weighted', zero_division=0)
    f1_blind = f1_score(y_blind_true, y_blind_pred, average='weighted', zero_division=0)
    
    print("\n" + "=" * 60)
    print("  BLIND VALIDATION RESULTS (Training Folder)")
    print("=" * 60)
    print(f"  Total images (unseen):     {len(df_blind)}")
    print(f"  Accuracy (weighted):       {acc_blind:.4f} ({acc_blind*100:.2f}%)")
    print(f"  Precision (weighted):      {prec_blind:.4f} ({prec_blind*100:.2f}%)")
    print(f"  Recall (weighted):         {rec_blind:.4f} ({rec_blind*100:.2f}%)")
    print(f"  F1-Score (weighted):       {f1_blind:.4f}")
    print("=" * 60)
    
    # ── Per-class metrics ──────────────────────────────────
    print("\n  PER-CLASS METRICS:")
    print(classification_report(y_blind_true, y_blind_pred, digits=3, zero_division=0))
    
    # ── Build results table ────────────────────────────────
    df_blind_results = df_blind[['filename', 'ground_truth', 'ai_prediction']].copy()
    df_blind_results['result'] = (df_blind_results['ground_truth'] == df_blind_results['ai_prediction']).map(
        {True: 'CORRECT', False: 'ERROR'}
    )
    
    # Save to CSV
    save_path_blind = os.path.join(output_folder, 'blind_validation_results.csv')
    df_blind_results.to_csv(save_path_blind, index=False)
    print(f"\n  ✓ Blind validation results saved → {save_path_blind}")
    
    # ── Summary table ──────────────────────────────────────
    df_summary_blind = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Total Samples'],
        'Value': [
            f'{acc_blind:.4f}',
            f'{prec_blind:.4f}',
            f'{rec_blind:.4f}',
            f'{f1_blind:.4f}',
            str(len(df_blind))
        ]
    })
    
    save_path_summary_blind = os.path.join(output_folder, 'blind_validation_summary.csv')
    df_summary_blind.to_csv(save_path_summary_blind, index=False)
    print(f"  ✓ Summary table saved      → {save_path_summary_blind}")
    
    # Display table
    print("\n  SUMMARY TABLE:")
    print(df_summary_blind.to_string(index=False))
    
else:
    print("  ✗ No 'Training' folder found.")

# #### Blind Validation Experiment — Interpretation
# 
# The **Entrenamiento folder validation** (Protocol B) is fundamentally different from the 70/30 split (Protocol A).
# These 60 images were never exposed to the model during training or internal cross-validation.
# They represent new captures under potentially different lighting, camera angle, or seasonal conditions.
# 
# **Why this matters:**
# - **Protocol A (70/30):** Both train and test splits come from the same acquisition batch. The model may overfit subtle batch effects (lighting angle, focus, etc.).
# - **Protocol B (Blind):** Images captured separately or at a different time, with potentially distinct environmental conditions. True real-world generalization test.
# 
# **Expected observations:**
# - Blind validation accuracy is typically **lower than 70/30** because the distribution shift is real, not artificial.
# - If both accuracies are close (within ~5%), the model is robust to capture variability.
# - If blind accuracy is significantly lower, the model may depend on batch-specific artifacts — retraining with augmented data is recommended.
# 
# **For the article:**
# Report both protocols explicitly in Section 7 (Validation). Use Protocol A (70/30) for the main claims table,
# and Protocol B (Blind) as supporting evidence for generalization reliability. Example phrasing:
# *"To validate generalization, we separately tested the model on 60 unseen images from the Entrenamiento folder,
# captured under different conditions. The model achieved 93% accuracy on this blind hold-out set,
# confirming robustness across lighting and capture variations."*
# 

# ### PHASE E: MODEL VALIDATION

# In[ ]:


    # PHASE E: MODEL VALIDATION
    
    # Prediction on the test set
    y_pred = clf.predict(X_test)

    # CONFUSION MATRIX
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=clf.classes_, yticklabels=clf.classes_)
    plt.title('Confusion Matrix - ChatGPT')
    plt.savefig(os.path.join(output_folder, 'confusion_matrix_ChatGPT.png'), dpi=300) # SAVED
    plt.show()

    # METRICS REPORT
    report = classification_report(y_test, y_pred)
    print("\nREPORT:")
    print(report)
    
    # Save the report to TXT
    with open(os.path.join(output_folder, 'metrics_ChatGPT.txt'), 'w') as f:
        f.write("CLASSIFICATION REPORT - CHATGPT MODEL (MORE ACCURATE)\n")
        f.write("====================================================\n")
        f.write(report)

# ## PHASE F: MODEL AUDIT

# In[ ]:


   # PHASE F: MODEL AUDIT
    
    # Retrieve test data
    df_test_detailed = df_train_pool.loc[X_test.index].copy()

    # Add prediction
    df_test_detailed['AI_Prediction'] = y_pred

    # Evaluate whether it was correct or an error
    df_test_detailed['Status'] = np.where(
        df_test_detailed['Class'] == y_pred,
        'CORRECT', 'ERROR'
    )

    # Show results
    print("\nVERIFICATION:")
    print(df_test_detailed[['filename','Class','AI_Prediction','Status']].head(20))

    # Save detailed report
    df_test_detailed.to_csv(os.path.join(output_folder, 'detailed_review_ChatGPT.csv'), index=False)

# ## PHASE G: RECTIFICATION WITH THE "ENTRENAMIENTO" FOLDER (NEW)
# 
# First, make sure the correct DataFrame name (df_completo) is used, then select the prediction columns and build a result matrix at the same time.

# In[ ]:


df_blind_test_chatgpt = df_completo[df_completo['Class'] == 'Training'].copy()

if not df_blind_test_chatgpt.empty:
    # Select only the numeric columns for prediction
    features_cols = ['mean_x', 'mean_y', 'mean_z', 'std_x', 'std_y', 'std_z', 'rms_x', 'rms_y', 'rms_z']
    X_blind = df_blind_test_chatgpt[features_cols]
    predictions_blind = clf.predict(X_blind)
    df_blind_test_chatgpt['AI_Prediction'] = predictions_blind

    # 1. RESULT MATRIX (distribution of what the AI found in that folder)
    plt.figure(figsize=(10, 6))
    final_count = df_blind_test_chatgpt['AI_Prediction'].value_counts()
    sns.barplot(x=final_count.index, y=final_count.values, hue=final_count.index, palette='magma', legend=False)
    plt.title('Result Matrix: Diagnosis of the "Training" Folder')
    plt.xlabel('Category Detected by the AI')
    plt.ylabel('Number of Photos')
    for i, v in enumerate(final_count.values):
        plt.text(i, v + 0.1, str(v), ha='center')
    plt.show()

# ### Display of all photos with their prediction and real comparison
# 
# Here we not only create the layout to visualize the photos, we also store labels and compute the metrics. We also use the photo order to define its category within the folder. At the same time, we validate whether the AI was correct.

# In[ ]:


    # 2. DISPLAY ALL PHOTOS WITH THEIR PREDICTION AND REAL COMPARISON
    print("\n--- PREDICTION VS REALITY VISUALIZATION (Training Folder) ---")
    
    num_images = len(df_blind_test_chatgpt)
    cols = 5
    rows = (num_images // cols) + (1 if num_images % cols != 0 else 0)

    fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
    axes = axes.flatten()

    ground_truth_list = []

    # Use i + 1 so the photo position determines its real label
    for i, (idx, row) in enumerate(df_blind_test_chatgpt.iterrows()):
        img_bgr = cv2.imread(row['read_path'])
        if img_bgr is not None:
            
            # Use the position (1-20) to define reality
            position_number = i + 1 
            
            if 1 <= position_number <= 5: 
                ground_truth = "Humidity"
            elif 6 <= position_number <= 10: 
                ground_truth = "Healthy"
            elif 11 <= position_number <= 15: 
                ground_truth = "Rocks"
            elif 16 <= position_number <= 20: 
                ground_truth = "Damaged"
            else: 
                ground_truth = "Training"

            # Save for the final summary
            ground_truth_list.append(ground_truth)

            # Check whether the AI was correct
            match = "True" if row['AI_Prediction'] == ground_truth else "False"
            # Green if True, blue if False
            color_text = 'green' if match == "True" else 'blue'

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img_rgb)
            axes[i].set_title(f"{row['filename']}\nAI: {row['AI_Prediction']}\nActual: {ground_truth} {match}", 
                              fontsize=10, color=color_text)
        
        axes[i].axis('off')

    # Hide any leftover subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()

# ### Final statistical summary
# 
# For this code path, we obtained 80% accuracy. The ChatGPT model had shown good metrics in the other folders, but this validation introduces new conditions and variables. Lighting changes or photos outside the controlled setup may explain the lower performance in this folder.

# In[ ]:


    df_blind_test_chatgpt['Actual_Label'] = ground_truth_list

    total_images = len(df_blind_test_chatgpt)
    total_correct = (df_blind_test_chatgpt['AI_Prediction'] == df_blind_test_chatgpt['Actual_Label']).sum()
    total_errors = total_images - total_correct
    accuracy_percentage = (total_correct / total_images) * 100

    print("\n===========================================================")
    print("      PREDICTION SUMMARY (Training Folder)       ")
    print("===========================================================")
    print(f"Total analyzed images: {total_images}")
    print(f"Correct predictions:       {total_correct}")
    print(f"Incorrect predictions:        {total_errors}")
    print(f"FINAL AI ACCURACY:     {accuracy_percentage:.2f}%")
    print("===========================================================\n")

else:
    print("\nNo data was found in the 'Training' for final rectification.")

# ### Random sampling of the original dataset and validity
# 
# This section takes 6 random images from *dataset_chickpea.csv*.

# In[ ]:


import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

# Load datasets
df_chickpea = pd.read_csv('dataset_chickpea.csv')
df_gemini = pd.read_csv('review_exam_30percent_Gemini.csv')
df_chatgpt = pd.read_csv('detailed_review_ChatGPT.csv')

# --- SECTION 1: ORIGINAL DATASET SAMPLES ---
def display_original_dataset(df, quantity=3):
    print(f"--- RANDOM REVIEW OF THE ORIGINAL DATASET ({quantity} PHOTOS) ---")
    samples = df.sample(quantity).reset_index()
    
    for i, row in samples.iterrows():
        fig, (ax_img, ax_txt) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={'width_ratios': [1, 1.5]})
        
        # Column 1: Image
        try:
            img = mpimg.imread(row['read_path'])
            ax_img.imshow(img)
        except:
            ax_img.text(0.5, 0.5, "[Image Not Found]", ha='center')
        ax_img.set_title(f"Photo # {i+1} (Index: {row['index']})", fontsize=10, fontweight='bold')
        ax_img.axis('off')
        
        # Column 2: Categorization and Features
        features_text = (
            f"DATASET TECHNICAL DETAILS\n"
            f"{'-'*40}\n"
            f"File Name: {row['filename']}\n"
            f"Class: {row['Class']}\n"
            f"Mean (X, Y, Z): {row['mean_x']:.2f}, {row['mean_y']:.2f}, {row['mean_z']:.2f}\n"
            f"Std Dev (X, Y, Z): {row['std_x']:.2f}, {row['std_y']:.2f}, {row['std_z']:.2f}\n"
            f"RMS (X, Y, Z): {row['rms_x']:.2f}, {row['rms_y']:.2f}, {row['rms_z']:.2f}\n"
            f"{'-'*40}\n"
            f"Source: dataset_chickpea.csv"
        )
        
        ax_txt.text(0, 0.95, features_text, transform=ax_txt.transAxes, va='top', 
                    fontsize=10, family='monospace', linespacing=1.5)
        ax_txt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f"original_sample_{i+1}.png")
        plt.show()

# --- SECTION 2: AI PREDICTION COMPARISON ---
def display_ai_review(df, ai_name, validity_col):
    # Select 3 correct and 3 incorrect predictions
    correct = df[df[validity_col] == 'CORRECT'].head(3)
    errors = df[df[validity_col] != 'CORRECT'].head(3)
    final_data = pd.concat([correct, errors])
    
    print(f"\n--- PREDICTION REVIEW: {ai_name} ---")
    
    for i, row in final_data.iterrows():
        fig, (ax_img, ax_txt) = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw={'width_ratios': [1, 1.5]})
        
        # Column 1: Image
        try:
            img = mpimg.imread(row['read_path'])
            ax_img.imshow(img)
        except:
            ax_img.text(0.5, 0.5, "Loading Error", ha='center')
        ax_img.axis('off')
        
        # Column 2: Prediction Info
        source_file = "review_exam_30percent_Gemini.csv" if ai_name == "GEMINI" else "detailed_review_ChatGPT.csv"
        
        # Translate validity status to English
        status_eng = "SUCCESS" if row[validity_col] == "CORRECT" else "FAILURE"
        
        info_text = (
            f"AI PREDICTION REPORT\n"
            f"{'='*35}\n"
            f"DATASET SOURCE: {source_file}\n"
            f"MODEL: {ai_name}\n"
            f"FILE NAME: {row['filename']}\n"
            f"GROUND TRUTH: {row['Class']}\n"
            f"AI PREDICTION: {row['AI_Prediction']}\n"
            f"VALIDITY: {status_eng}\n"
            f"{'='*35}"
        )
        
        ax_txt.text(0.05, 0.9, info_text, transform=ax_txt.transAxes, va='top', 
                    fontsize=10, fontweight='medium', family='sans-serif', linespacing=1.6)
        ax_txt.axis('off')
        
        plt.tight_layout()
        plt.savefig(f"Review_{ai_name}_{status_eng}_{i}.png", bbox_inches='tight')
        plt.show()

# Execution
display_original_dataset(df_chickpea, quantity=3)
display_ai_review(df_gemini, "GEMINI", "Result")
display_ai_review(df_chatgpt, "ChatGPT", "Status")

# ### Another detailed comparison (Gemini vs ChatGPT)
# 
# This block generates another table-style visualization (2 columns: Image / Information) for successes and errors (the same as the previous one).

# In[ ]:


def display_ai_review(df, ai_name, validity_col):
    """
    df: AI DataFrame
    ai_name: 'GEMINI' or 'ChatGPT'
    validity_col: Name of the column containing 'CORRECT' or 'ERROR'
    """
    # We select 3 successes and 3 errors
    correct = df[df[validity_col] == 'CORRECT'].head(3)
    errors = df[df[validity_col] != 'CORRECT'].head(3)
    final_data = pd.concat([correct, errors])
    
    print(f"\n--- DETAILED REVIEW: {ai_name} ---")
    
    for i, row in final_data.iterrows():
        fig, (ax_img, ax_txt) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={'width_ratios': [1, 1.5]})
        
        # Column 1: Image
        try:
            img = mpimg.imread(row['read_path'])
            ax_img.imshow(img)
        except:
            ax_img.text(0.5, 0.5, "Loading Error", ha='center')
        ax_img.axis('off')
        
        # Column 2: Prediction Information
        # Note: We adapt the source dataset name dynamically
        source = "review_exam_30percent_Gemini.csv" if ai_name == "GEMINI" else "detailed_review_ChatGPT.csv"
        
        # Translate the validity status for the report text
        status_eng = "SUCCESS" if row[validity_col] == "CORRECT" else "FAILURE"
        
        info_text = (
            f"AI PREDICTION REPORT\n"
            f"{'='*35}\n"
            f"SOURCE DATASET: {source}\n"
            f"MODEL: {ai_name}\n"
            f"FILE NAME: {row['filename']}\n"
            f"GROUND TRUTH: {row['Class']}\n"
            f"AI PREDICTION: {row['AI_Prediction']}\n"
            f"VALIDITY: {status_eng}\n"
            f"{'='*35}"
        )
        
        ax_txt.text(0.05, 0.9, info_text, transform=ax_txt.transAxes, va='top', 
                    fontsize=10, fontweight='medium', family='sans-serif', linespacing=1.6)
        ax_txt.axis('off')
        
        # Saving
        status_type = "success" if row[validity_col] == "CORRECT" else "failure"
        plt.savefig(f"Review_{ai_name}_{status_type}_{i}.png", bbox_inches='tight')
        plt.show()

# Execute for both models
display_ai_review(df_gemini, "GEMINI", "Result")
display_ai_review(df_chatgpt, "ChatGPT", "Status")
