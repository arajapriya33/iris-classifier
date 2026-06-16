import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, f1_score, classification_report

# ── Load & prep ──────────────────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names
class_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df['species'] = pd.Categorical.from_codes(y, class_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Elbow: find best K ────────────────────────────────────────────────────────
k_range = range(1, 21)
f1_scores = []
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_sc, y_train)
    f1_scores.append(f1_score(y_test, knn.predict(X_test_sc), average='weighted'))

best_k = k_range[np.argmax(f1_scores)]

# ── Train final model ─────────────────────────────────────────────────────────
knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train_sc, y_train)
y_pred = knn.predict(X_test_sc)

cm      = confusion_matrix(y_test, y_pred)
f1      = f1_score(y_test, y_pred, average='weighted')
acc     = np.mean(y_pred == y_test)
report  = classification_report(y_test, y_pred, target_names=class_names)

print(f"\nBest K : {best_k}")
print(f"Accuracy: {acc:.4f}   |   Weighted F1: {f1:.4f}\n")
print(report)

# ── Dark theme ────────────────────────────────────────────────────────────────
BG      = '#0d1117'
PANEL   = '#161b22'
ACCENT  = '#58a6ff'
GREEN   = '#3fb950'
PURPLE  = '#bc8cff'
ORANGE  = '#f0883e'
TEXT    = '#e6edf3'
MUTED   = '#8b949e'
PALETTE = [ACCENT, GREEN, PURPLE]

plt.rcParams.update({
    'figure.facecolor': BG, 'axes.facecolor': PANEL,
    'axes.edgecolor': MUTED, 'axes.labelcolor': TEXT,
    'xtick.color': MUTED, 'ytick.color': MUTED,
    'text.color': TEXT, 'grid.color': '#21262d',
    'font.family': 'monospace'
})

fig = plt.figure(figsize=(18, 11), facecolor=BG)
fig.suptitle('🌸  Iris Classifier  ·  KNN Dashboard',
             fontsize=18, fontweight='bold', color=TEXT, y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Panel 1 · Scatter (sepal) ─────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
for i, (cls, col) in enumerate(zip(class_names, PALETTE)):
    mask = y == i
    ax1.scatter(X[mask, 0], X[mask, 1], c=col, label=cls,
                alpha=0.8, edgecolors='none', s=45)
ax1.set_xlabel(feature_names[0]); ax1.set_ylabel(feature_names[1])
ax1.set_title('Sepal Feature Space', color=ACCENT, fontweight='bold')
ax1.legend(fontsize=8, framealpha=0.2)
ax1.grid(True, alpha=0.3)

# ── Panel 2 · Elbow curve ─────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(list(k_range), f1_scores, color=ACCENT, linewidth=2, marker='o',
         markersize=5, markerfacecolor=ORANGE)
ax2.axvline(best_k, color=GREEN, linestyle='--', linewidth=1.5,
            label=f'Best K={best_k}')
ax2.set_xlabel('K'); ax2.set_ylabel('Weighted F1')
ax2.set_title('Elbow Curve — Best K', color=ACCENT, fontweight='bold')
ax2.legend(fontsize=8, framealpha=0.2)
ax2.grid(True, alpha=0.3)

# ── Panel 3 · Confusion matrix ────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            ax=ax3, linewidths=0.5, linecolor=BG,
            annot_kws={'size': 12, 'weight': 'bold'})
ax3.set_xlabel('Predicted'); ax3.set_ylabel('Actual')
ax3.set_title('Confusion Matrix', color=ACCENT, fontweight='bold')

# ── Panel 4 · Correlation heatmap ────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
corr = df[feature_names].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            ax=ax4, linewidths=0.5, linecolor=BG,
            vmin=-1, vmax=1, annot_kws={'size': 9})
ax4.set_title('Feature Correlation', color=ACCENT, fontweight='bold')
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=30, ha='right', fontsize=7)
ax4.set_yticklabels(ax4.get_yticklabels(), rotation=0, fontsize=7)

# ── Panel 5 · Class distribution ─────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
counts = df['species'].value_counts().reindex(class_names)
bars = ax5.bar(class_names, counts.values, color=PALETTE, edgecolor=BG, width=0.5)
for bar, val in zip(bars, counts.values):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             str(val), ha='center', va='bottom', fontsize=10, color=TEXT)
ax5.set_title('Class Distribution', color=ACCENT, fontweight='bold')
ax5.set_ylabel('Count'); ax5.grid(axis='y', alpha=0.3)

# ── Panel 6 · Scorecard ───────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis('off')
metrics = [
    ('Algorithm',   'K-Nearest Neighbors'),
    ('Best  K',     str(best_k)),
    ('Train size',  f'{len(X_train)} samples'),
    ('Test  size',  f'{len(X_test)} samples'),
    ('Accuracy',    f'{acc*100:.2f} %'),
    ('F1  (weighted)', f'{f1:.4f}'),
]
ax6.set_title('Model Scorecard', color=ACCENT, fontweight='bold', pad=10)
row_colors = [PANEL, '#1c2128']
for i, (label, value) in enumerate(metrics):
    bg = row_colors[i % 2]
    ax6.add_patch(plt.Rectangle((0, 0.82 - i*0.13), 1, 0.12,
                                 transform=ax6.transAxes,
                                 color=bg, zorder=0, clip_on=False))
    ax6.text(0.04, 0.875 - i*0.13, label, transform=ax6.transAxes,
             fontsize=9, color=MUTED, va='center')
    ax6.text(0.96, 0.875 - i*0.13, value, transform=ax6.transAxes,
             fontsize=9, color=GREEN, va='center', ha='right', fontweight='bold')

plt.savefig('iris_dashboard.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.show()
print("\n✅  Dashboard saved → iris_dashboard.png")