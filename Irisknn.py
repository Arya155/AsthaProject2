

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)

print("=" * 50)
print("  🤖 PROJECT 2: Data Classification Using AI")
print("=" * 50)

# ── STEP 2: Load the Iris Dataset ─────────────
iris = load_iris()

# Convert to DataFrame for easy reading
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("\n📦 Dataset Loaded Successfully!")
print(f"   Total Samples  : {df.shape[0]}")
print(f"   Total Features : {df.shape[1] - 1}")
print(f"   Classes        : {list(iris.target_names)}")

print("\n🔍 First 5 Rows of Dataset:")
print(df.head())

print("\n📊 Dataset Info:")
print(df.describe().round(2))

# ── STEP 3: Prepare Features & Labels ─────────
X = iris.data     # Features (sepal/petal measurements)
y = iris.target   # Labels   (0=setosa, 1=versicolor, 2=virginica)

# ── STEP 4: Feature Scaling ───────────────────
# Makes all features fair (same scale)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n⚖️  Feature Scaling Done! (Mean=0, Variance=1)")

# ── STEP 5: Train-Test Split ──────────────────
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

print(f"\n✂️  Data Split Done!")
print(f"   Training Samples : {X_train.shape[0]} (80%)")
print(f"   Testing Samples  : {X_test.shape[0]}  (20%)")

# ── STEP 6: Find Best K Value ─────────────────
print("\n🔍 Finding Best K Value...")
error_rates = []

for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error = 1 - accuracy_score(y_test, preds)
    error_rates.append(error)

best_k = error_rates.index(min(error_rates)) + 1
print(f"   ✅ Best K = {best_k}")

# ── STEP 7: Train the KNN Model ───────────────
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)

print(f"\n🏋️  Model Trained with K = {best_k}!")

# ── STEP 8: Make Predictions ──────────────────
predictions = model.predict(X_test)

# ── STEP 9: Evaluate the Model ────────────────
accuracy = accuracy_score(y_test, predictions)
f1       = f1_score(y_test, predictions, average='weighted')

print("\n" + "=" * 50)
print("  📈 MODEL RESULTS")
print("=" * 50)
print(f"  ✅ Accuracy  : {accuracy * 100:.2f}%")
print(f"  ✅ F1 Score  : {f1:.4f}")
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, predictions,
      target_names=iris.target_names))

# ── STEP 10: Visualizations ───────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("🤖 Project 2: KNN Classification - Iris Dataset",
             fontsize=16, fontweight='bold', color='#1a3a5c')

# --- Plot 1: K Value vs Error Rate ---
ax1 = axes[0, 0]
ax1.plot(range(1, 21), error_rates,
         color='#e05c1a', marker='o', linewidth=2, markersize=6)
ax1.axvline(x=best_k, color='#1a3a5c',
            linestyle='--', label=f'Best K = {best_k}')
ax1.set_title('📉 K Value vs Error Rate (Elbow Method)',
              fontweight='bold')
ax1.set_xlabel('K Value')
ax1.set_ylabel('Error Rate')
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Plot 2: Confusion Matrix ---
ax2 = axes[0, 1]
cm = confusion_matrix(y_test, predictions)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names, ax=ax2)
ax2.set_title('🔢 Confusion Matrix', fontweight='bold')
ax2.set_xlabel('Predicted Label')
ax2.set_ylabel('True Label')

# --- Plot 3: Feature Distribution ---
ax3 = axes[1, 0]
colors = ['#e05c1a', '#1a3a5c', '#2ecc71']
for i, (name, color) in enumerate(zip(iris.target_names, colors)):
    mask = y == i
    ax3.scatter(X[mask, 0], X[mask, 1],
                label=name, color=color, alpha=0.7, s=60)
ax3.set_title('🌸 Sepal: Length vs Width by Species',
              fontweight='bold')
ax3.set_xlabel('Sepal Length (cm)')
ax3.set_ylabel('Sepal Width (cm)')
ax3.legend()
ax3.grid(True, alpha=0.3)

# --- Plot 4: Petal Feature Distribution ---
ax4 = axes[1, 1]
for i, (name, color) in enumerate(zip(iris.target_names, colors)):
    mask = y == i
    ax4.scatter(X[mask, 2], X[mask, 3],
                label=name, color=color, alpha=0.7, s=60)
ax4.set_title('🌺 Petal: Length vs Width by Species',
              fontweight='bold')
ax4.set_xlabel('Petal Length (cm)')
ax4.set_ylabel('Petal Width (cm)')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/knn_results.png',
            dpi=150, bbox_inches='tight')
print("\n📊 Visualizations saved!")

# ── STEP 11: Test with Custom Input ───────────
print("\n" + "=" * 50)
print("  🌸 PREDICT YOUR OWN FLOWER!")
print("=" * 50)

# Example custom flower measurements
custom_flower = np.array([[5.1, 3.5, 1.4, 0.2]])  # likely Setosa
custom_scaled = scaler.transform(custom_flower)
custom_pred   = model.predict(custom_scaled)
custom_proba  = model.predict_proba(custom_scaled)[0]

print(f"\n  Input Measurements:")
print(f"  Sepal Length = 5.1 cm")
print(f"  Sepal Width  = 3.5 cm")
print(f"  Petal Length = 1.4 cm")
print(f"  Petal Width  = 0.2 cm")
print(f"\n  🎯 Predicted Species : {iris.target_names[custom_pred[0]].upper()}")
print(f"\n  📊 Confidence Scores:")
for name, prob in zip(iris.target_names, custom_proba):
    bar = "█" * int(prob * 20)
    print(f"     {name:12s} : {bar} {prob*100:.1f}%")

print("\n" + "=" * 50)
print("  ✅ PROJECT 2 COMPLETE! Badge Unlocked! 🛡️")
print("=" * 50)