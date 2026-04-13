# -----------------------------------------------------------
# File: predictive_model_python.py
# Author: Matt Gesner
# Purpose:
# Build a UFC pre-fight classification model that predicts
# whether Fighter_1 or Fighter_2 will win.
#
# Output:
# - Prints Accuracy and AUC
# - Shows and saves ROC curve
# - Saves trained model as a .pkl file
# -----------------------------------------------------------

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, accuracy_score

# -----------------------------------------------------------
# 1. FILE PATHS
# -----------------------------------------------------------
base_path = r"C:\Users\mgesn\Downloads\archive (6)\data"

fights_path = os.path.join(base_path, "Fights.csv")
fighters_path = os.path.join(base_path, "Fighters.csv")
fighters_stats_path = os.path.join(base_path, "Fighters Stats.csv")
events_path = os.path.join(base_path, "Events.csv")

print("Checking files...\n")
print("Fights.csv exists:", os.path.exists(fights_path))
print("Fighters.csv exists:", os.path.exists(fighters_path))
print("Fighters Stats.csv exists:", os.path.exists(fighters_stats_path))
print("Events.csv exists:", os.path.exists(events_path))

# -----------------------------------------------------------
# 2. LOAD FILES
# -----------------------------------------------------------
df_fights = pd.read_csv(fights_path)
df_fighters = pd.read_csv(fighters_path)
df_fighters_stats = pd.read_csv(fighters_stats_path)
df_events = pd.read_csv(events_path)

print("\nFiles loaded successfully.")
print("\nFights shape:", df_fights.shape)
print("Fighters shape:", df_fighters.shape)
print("Fighters Stats shape:", df_fighters_stats.shape)
print("Events shape:", df_events.shape)

# -----------------------------------------------------------
# 3. MAIN DATASET
# -----------------------------------------------------------
df = df_fights.copy()

# -----------------------------------------------------------
# 4. CREATE TARGET COLUMN
# target = 1 if Fighter_1 won
# target = 0 if Fighter_2 won
# -----------------------------------------------------------
if "Result_1" not in df.columns:
    raise ValueError("Result_1 column not found in Fights.csv")

df["Result_1_clean"] = df["Result_1"].astype(str).str.strip().str.lower()

win_vals = ["win", "w"]
loss_vals = ["loss", "l"]

df = df[df["Result_1_clean"].isin(win_vals + loss_vals)].copy()

df["target"] = df["Result_1_clean"].apply(lambda x: 1 if x in win_vals else 0)

print("\nTarget counts:")
print(df["target"].value_counts())

# -----------------------------------------------------------
# 5. CLEAN NUMERIC COLUMNS IN FIGHTER STATS
# Some columns may contain symbols or text, so convert safely
# -----------------------------------------------------------
feature_cols = [
    "KD", "STR", "TD", "SUB", "Ctrl",
    "Sig. Str. %", "Head %", "Body %",
    "Leg %", "Distance %", "Clinch %",
    "Ground %", "KO Rate", "SUB Rate", "DEC Rate"
]

for col in feature_cols:
    if col in df_fighters_stats.columns:
        df_fighters_stats[col] = pd.to_numeric(df_fighters_stats[col], errors="coerce")

# -----------------------------------------------------------
# 6. MERGE FIGHTER 1 AND FIGHTER 2 STATS
# -----------------------------------------------------------
df_f1 = df_fighters_stats.add_suffix("_f1")
df_f2 = df_fighters_stats.add_suffix("_f2")

df = df.merge(
    df_f1,
    left_on="Fighter_Id_1",
    right_on="Fighter_Id_f1",
    how="left"
)

df = df.merge(
    df_f2,
    left_on="Fighter_Id_2",
    right_on="Fighter_Id_f2",
    how="left"
)

print("\nMerge complete.")
print("Shape after merge:", df.shape)

# -----------------------------------------------------------
# 7. CREATE DIFFERENCE FEATURES
# Example: KD_diff = KD_f1 - KD_f2
# -----------------------------------------------------------
created_features = []

for col in feature_cols:
    col_f1 = col + "_f1"
    col_f2 = col + "_f2"

    if col_f1 in df.columns and col_f2 in df.columns:
        new_col = col + "_diff"
        df[new_col] = df[col_f1] - df[col_f2]
        created_features.append(new_col)

print("\nCreated features:")
print(created_features)

# -----------------------------------------------------------
# 8. FINAL DATASET
# -----------------------------------------------------------
X = df[created_features].copy()
y = df["target"].copy()

print("\nX shape:", X.shape)

if X.shape[1] == 0:
    raise ValueError("No features were created. Check the merge and fighter stats columns.")

# Optional: remove rows where all features are missing
X = X.dropna(how="all")
y = y.loc[X.index]

print("X shape after dropping fully empty rows:", X.shape)

if X.shape[0] == 0:
    raise ValueError("All rows became empty after cleaning. No usable data left.")

# -----------------------------------------------------------
# 9. TRAIN / TEST SPLIT
# -----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------------------------------------
# 10. BUILD MODEL
# -----------------------------------------------------------
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ))
])

model.fit(X_train, y_train)

# -----------------------------------------------------------
# 11. PREDICTIONS
# -----------------------------------------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# -----------------------------------------------------------
# 12. EVALUATION
# -----------------------------------------------------------
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("\n==============================")
print("MODEL PERFORMANCE RESULTS")
print("==============================")
print(f"Accuracy: {accuracy:.4f}")
print(f"AUC: {auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------------------------------------
# 13. ROC CURVE
# -----------------------------------------------------------
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("UFC Fight Winner Prediction (Pre-Fight Model)")
plt.legend()
plt.tight_layout()
plt.savefig("ufc_roc_curve.png", dpi=300)
plt.show()

# -----------------------------------------------------------
# 14. SAVE MODEL
# -----------------------------------------------------------
joblib.dump(model, "ufc_fight_model.pkl")

print("\nSaved files:")
print("- ufc_fight_model.pkl")
print("- ufc_roc_curve.png")