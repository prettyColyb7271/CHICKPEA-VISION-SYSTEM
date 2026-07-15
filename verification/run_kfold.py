import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score
import pathlib

df = pd.read_csv('chickpea-ai/datasets/processed/chickpea_dataset.csv')
df_pool = df[df['Class'] != 'Training'].copy()

features_all = ['mean_x', 'mean_y', 'mean_z', 'std_x', 'std_y', 'std_z', 'rms_x', 'rms_y', 'rms_z']
X = df_pool[features_all]
y = df_pool['Class']

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# GEMINI route: max_depth=4
clf_g = DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=42)
X_train_g, X_test_g, y_train_g, y_test_g = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
clf_g.fit(X_train_g, y_train_g)
acc_g = accuracy_score(y_test_g, clf_g.predict(X_test_g))
scores_g = cross_val_score(clf_g, X, y, cv=cv, scoring='accuracy')

print("=== GEMINI ROUTE (max_depth=4, 9 features) ===")
print(f"  70/30 split accuracy : {acc_g:.3f}  ({acc_g*100:.1f}%)")
print(f"  K-Fold per-fold      : {[round(s,3) for s in scores_g]}")
print(f"  K-Fold Accuracy      : {scores_g.mean():.3f} +/- {scores_g.std():.3f}")
diff_g = abs(scores_g.mean() - acc_g)
print(f"  Consistency diff     : {diff_g:.3f} -> {'CONSISTENT' if diff_g < 0.06 else 'CHECK'}")

print()

# CHATGPT route: max_depth=5
clf_c = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
clf_c.fit(X_train_c, y_train_c)
acc_c = accuracy_score(y_test_c, clf_c.predict(X_test_c))
scores_c = cross_val_score(clf_c, X, y, cv=cv, scoring='accuracy')

print("=== CHATGPT ROUTE (max_depth=5, 9 features) ===")
print(f"  70/30 split accuracy : {acc_c:.3f}  ({acc_c*100:.1f}%)")
print(f"  K-Fold per-fold      : {[round(s,3) for s in scores_c]}")
print(f"  K-Fold Accuracy      : {scores_c.mean():.3f} +/- {scores_c.std():.3f}")
diff_c = abs(scores_c.mean() - acc_c)
print(f"  Consistency diff     : {diff_c:.3f} -> {'CONSISTENT' if diff_c < 0.06 else 'CHECK'}")
