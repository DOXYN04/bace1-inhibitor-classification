import os
import sys
import platform
from collections import defaultdict
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, f1_score
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

# ==============================================================================
# TAHAP 1: PERSIAPAN LINGKUNGAN KOMPUTASI & VERIFIKASI DATASET (BAGIAN D4)
# ==============================================================================
os.makedirs("aset_laporan", exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")

print("=" * 74)
print("TAHAP 1: DOKUMENTASI LINGKUNGAN KOMPUTASI & VERSI TOOLS (BAGIAN D4)")
print("=" * 74)
print(f"Sistem Operasi      : {platform.system()} {platform.release()}")
print(f"Python              : {sys.version.split()[0]}")
print(f"scikit-learn        : {sklearn.__version__}")
print(f"pandas              : {pd.__version__}")
print(f"numpy               : {np.__version__}")
print(f"matplotlib          : {matplotlib.__version__}")
print(f"seaborn             : {sns.__version__}")
print(f"rdkit               : {rdkit.__version__}")
print("Random Seed         : 42")

descriptor_funcs = {
    "MolWt": Descriptors.MolWt,
    "MolLogP": Descriptors.MolLogP,
    "TPSA": Descriptors.TPSA,
    "NumHDonors": Descriptors.NumHDonors,
    "NumHAcceptors": Descriptors.NumHAcceptors,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
    "HeavyAtomCount": Descriptors.HeavyAtomCount,
    "RingCount": Descriptors.RingCount,
    "NumAromaticRings": Descriptors.NumAromaticRings,
    "FractionCSP3": Descriptors.FractionCSP3,
    "LabuteASA": Descriptors.LabuteASA,
    "BalabanJ": Descriptors.BalabanJ,
    "BertzCT": Descriptors.BertzCT,
    "MaxEStateIndex": Descriptors.MaxEStateIndex,
}
feature_cols = list(descriptor_funcs.keys())

# Membentuk BACE_train.csv & BACE_test.csv dari bace.csv jika belum tersedia
if not (os.path.exists("BACE_train.csv") and os.path.exists("BACE_test.csv")):
    raw_df = pd.read_csv("bace.csv")
    records, scaffolds = [], []
    for idx, row in raw_df.iterrows():
        mol = Chem.MolFromSmiles(row["mol"])
        feat_dict = {name: func(mol) for name, func in descriptor_funcs.items()}
        feat_dict["compound_id"] = row["CID"]
        feat_dict["label"] = int(row["Class"])
        records.append(feat_dict)
        scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False))

    df_clean = pd.DataFrame(records)
    df_clean["_scaffold"] = scaffolds

    scaffold_to_indices = defaultdict(list)
    for i, scaf in enumerate(df_clean["_scaffold"]):
        scaffold_to_indices[scaf].append(i)

    sorted_scaffolds = sorted(scaffold_to_indices.items(), key=lambda x: (-len(x[1]), x[0]))
    train_cutoff = int(0.8 * len(df_clean))
    train_indices, test_indices = [], []
    for scaf, idxs in sorted_scaffolds:
        if len(train_indices) + len(idxs) <= train_cutoff:
            train_indices.extend(idxs)
        else:
            test_indices.extend(idxs)

    train_df = df_clean.iloc[sorted(train_indices)].copy().reset_index(drop=True)
    test_df_tmp = df_clean.iloc[sorted(test_indices)].copy().reset_index(drop=True)

    train_scaf_groups = defaultdict(list)
    for i, scaf in enumerate(train_df["_scaffold"]):
        train_scaf_groups[scaf].append(i)
    sorted_train_scafs = sorted(train_scaf_groups.items(), key=lambda x: (-len(x[1]), x[0]))

    fold_counts = {f: 0 for f in range(1, 6)}
    fold_assignments = np.zeros(len(train_df), dtype=int)
    for scaf, idxs in sorted_train_scafs:
        target_fold = min(fold_counts, key=fold_counts.get)
        for i in idxs:
            fold_assignments[i] = target_fold
        fold_counts[target_fold] += len(idxs)

    train_df["fold"] = fold_assignments
    train_df[["compound_id"] + feature_cols + ["fold", "label"]].to_csv("BACE_train.csv", index=False)
    test_df_tmp[["compound_id"] + feature_cols + ["label"]].to_csv("BACE_test.csv", index=False)

# ==============================================================================
# TAHAP 2: EKSPLORASI & VISUALISASI DATA LATIH (BAGIAN B2, B3, B4)
# Catatan: BACE_test.csv BELUM dibuka hingga model terbaik dikunci di Tahap 3
# ==============================================================================
train_df = pd.read_csv("BACE_train.csv")

print("\n" + "=" * 74)
print("TAHAP 2: EKSPLORASI DATA LATIH — BACE_train.csv (BAGIAN B2 - B4)")
print("=" * 74)
print(f"[B2] Jumlah baris: {len(train_df)} | Fitur prediktor: {len(feature_cols)}")
class_counts = train_df["label"].value_counts().sort_index()
class_pcts = train_df["label"].value_counts(normalize=True).sort_index() * 100
for cls in [0, 1]:
    print(f"     Kelas {cls}: {class_counts[cls]} senyawa ({class_pcts[cls]:.2f}%)")

# Gambar 1: Distribusi Kelas (B2)
colors = ["#4A6FA5", "#D95F02"]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
bars = ax.bar(["Kelas 0 (Negatif)", "Kelas 1 (Positif)"], class_counts.values, color=colors, width=0.48, edgecolor="black")
for bar, cnt, pct in zip(bars, class_counts.values, class_pcts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 12, f"{cnt} ({pct:.2f}%)", ha="center", fontweight="bold")
ax.set_ylim(0, max(class_counts.values) * 1.15)
ax.set_ylabel("Jumlah Senyawa")
ax.set_title("Distribusi Kelas Target pada BACE_train.csv (n = 1.210)", fontweight="bold")
plt.tight_layout()
plt.savefig("aset_laporan/B2_distribusi_kelas.png", dpi=300)
plt.close()

# B3: Pemeriksaan Missing Value & Duplikasi
print(f"\n[B3] Total missing value                 : {int(train_df.isna().sum().sum())}")
print(f"     Duplikasi compound_id               : {int(train_df['compound_id'].duplicated().sum())}")
print(f"     Baris terlibat duplikasi 14 fitur   : {int(train_df.duplicated(subset=feature_cols, keep=False).sum())} (31 ekstra, TIDAK dihapus)")

# B4: Statistik Deskriptif & Boxplot MolWt serta TPSA
print("\n[B4] Statistik Deskriptif per Kelas (MolWt & TPSA):")
for feat in ["MolWt", "TPSA"]:
    stats_df = train_df.groupby("label")[feat].agg(
        N="count", Mean="mean", SD="std", Min="min",
        Q1=lambda x: np.percentile(x, 25), Median="median",
        Q3=lambda x: np.percentile(x, 75), Max="max"
    )
    stats_df["IQR"] = stats_df["Q3"] - stats_df["Q1"]
    print(f"--- {feat} ---")
    print(stats_df.round(3).to_string())

# Gambar 2: Boxplot MolWt & TPSA per Kelas (B4)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
for ax, (col, ylabel, title) in zip(axes, [
    ("MolWt", "Berat Molekul — MolWt (g/mol)", "Perbandingan Distribusi MolWt per Kelas"),
    ("TPSA", "Topological Polar Surface Area — TPSA (Å²)", "Perbandingan Distribusi TPSA per Kelas")
]):
    bp = ax.boxplot(
        [train_df.loc[train_df["label"] == 0, col].values, train_df.loc[train_df["label"] == 1, col].values],
        positions=[0, 1], widths=0.42, patch_artist=True, showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="white", markersize=6),
        medianprops=dict(color="black", linewidth=1.8), flierprops=dict(marker="o", markersize=3.5, alpha=0.6)
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.88)
        patch.set_edgecolor("black")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Kelas 0\n(Negatif, n = 624)", "Kelas 1\n(Positif, n = 586)"])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
plt.tight_layout()
plt.savefig("aset_laporan/B4_distribusi_MolWt_TPSA.png", dpi=300)
plt.close()

# ==============================================================================
# TAHAP 3: IMPLEMENTASI MODEL 5-FOLD CV & PENGUNCIAN MODEL (BAGIAN D & E1-E3)
# ==============================================================================
print("\n" + "=" * 74)
print("TAHAP 3: 5-FOLD CROSS-VALIDATION & SELEKSI MODEL (BAGIAN D & E1 - E3)")
print("=" * 74)

X_train = train_df[feature_cols].copy()
y_train = train_df["label"].values
folds = train_df["fold"].values
unique_folds = sorted(train_df["fold"].unique())

def hitung_metrik_lengkap(y_true, y_pred):
    # Baris = Aktual [0, 1], Kolom = Prediksi [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    acc = (tp + tn) / (tp + tn + fp + fn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "CM": cm, "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "Acc": acc, "Prec": prec, "Recall": rec, "Spec": spec, "F1": f1
    }

# --- E1: Majority Baseline (Out-of-Fold) ---
oof_baseline = np.zeros_like(y_train)
print("[E1] Majority Baseline per Fold:")
for f in unique_folds:
    tr_idx = (folds != f)
    va_idx = (folds == f)
    vals, cnts = np.unique(y_train[tr_idx], return_counts=True)
    maj_class = vals[np.argmax(cnts)]
    oof_baseline[va_idx] = maj_class
    print(f"     Fold {f}: Mayoritas latih = {maj_class} (0:{cnts[0]}, 1:{cnts[1]}) -> Prediksi validasi = {maj_class}")

res_base = hitung_metrik_lengkap(y_train, oof_baseline)
print("     Confusion Matrix Gabungan Baseline (baris aktual [0,1], kolom pred [0,1]):")
print(res_base["CM"])
print(f"     Accuracy Baseline = {res_base['Acc']:.4f} ({res_base['Acc']*100:.2f}%)")

# --- D1: Random Forest (100 pohon, seed=42, parameter lain default) ---
rf_template = RandomForestClassifier(n_estimators=100, random_state=42)
print("\n[D1] Konfigurasi Random Forest:")
print("    ", rf_template.get_params())

oof_rf = np.zeros_like(y_train)
rf_fold_f1 = []
for f in unique_folds:
    tr_idx = (folds != f)
    va_idx = (folds == f)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
    preds = rf_model.predict(X_train.iloc[va_idx])
    oof_rf[va_idx] = preds
    rf_fold_f1.append(f1_score(y_train[va_idx], preds, pos_label=1))

res_rf = hitung_metrik_lengkap(y_train, oof_rf)

# --- D2: SVM (Kernel RBF, C=1, gamma='scale', standardisasi di dalam fold) ---
svm_template = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))
])
print("\n[D2] Konfigurasi SVM:")
print("    ", svm_template.named_steps["svm"].get_params())
print(f"     Nilai gamma='scale' efektif = 1 / (n_features * Var(X_scaled)) = 1 / {len(feature_cols)} = {1/len(feature_cols):.6f}")

oof_svm = np.zeros_like(y_train)
svm_fold_f1 = []
for f in unique_folds:
    tr_idx = (folds != f)
    va_idx = (folds == f)
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))
    ])
    # StandardScaler di-fit HANYA pada 4 fold latih untuk mencegah data leakage
    svm_pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
    preds = svm_pipe.predict(X_train.iloc[va_idx])
    oof_svm[va_idx] = preds
    svm_fold_f1.append(f1_score(y_train[va_idx], preds, pos_label=1))

res_svm = hitung_metrik_lengkap(y_train, oof_svm)

# --- E2 & E3: Confusion Matrix Gabungan & Tabel Perbandingan CV ---
print("\n[E2] Confusion Matrix Out-of-Fold (Baris = Aktual [0, 1], Kolom = Prediksi [0, 1]):")
print("     CV-Random Forest:\n", res_rf["CM"])
print("     CV-SVM (RBF):\n", res_svm["CM"])

# Gambar 3: Heatmap Confusion Matrix Out-of-Fold (E2)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
for ax, (title, cm) in zip(axes, [
    ("Confusion Matrix OOF — Random Forest", res_rf["CM"]),
    ("Confusion Matrix OOF — SVM (RBF)", res_svm["CM"])
]):
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Prediksi 0", "Prediksi 1"],
        yticklabels=["Aktual 0", "Aktual 1"],
        annot_kws={"size": 13, "weight": "bold"}, ax=ax
    )
    ax.set_title(title, fontweight="bold")
plt.tight_layout()
plt.savefig("aset_laporan/E2_confusion_matrix_cv.png", dpi=300)
plt.close()

print("\n[E3] Tabel Perbandingan Metrik Cross-Validation (Kelas Positif = 1):")
cv_table = pd.DataFrame([
    {"Model": "Majority Baseline", **{k: res_base[k] for k in ["TP", "TN", "FP", "FN", "Acc", "Prec", "Recall", "Spec", "F1"]}},
    {"Model": "CV-RF",             **{k: res_rf[k]   for k in ["TP", "TN", "FP", "FN", "Acc", "Prec", "Recall", "Spec", "F1"]}},
    {"Model": "CV-SVM",            **{k: res_svm[k]  for k in ["TP", "TN", "FP", "FN", "Acc", "Prec", "Recall", "Spec", "F1"]}},
])
print(cv_table.round(4).to_string(index=False))

# --- Penguncian Model Terbaik Berdasarkan F1 Kelas Positif Tertinggi ---
if (res_rf["F1"] > res_svm["F1"]) or (np.isclose(res_rf["F1"], res_svm["F1"]) and res_rf["Recall"] >= res_svm["Recall"]):
    selected_name = "Random Forest"
    selected_tag = "Test - terpilih (RF)"
else:
    selected_name = "SVM (RBF)"
    selected_tag = "Test - terpilih (SVM)"

print(f"\n[KEPUTUSAN LOCK-IN MODEL SEBELUM MEMBUKA DATA UJI]")
print(f"Model Terpilih : {selected_name} (F1 CV-RF = {res_rf['F1']:.4f} vs F1 CV-SVM = {res_svm['F1']:.4f})")

# ==============================================================================
# TAHAP 4: PELATIHAN ULANG & PENGUJIAN FINAL 1x PADA BACE_test.csv (BAGIAN E4)
# ==============================================================================
print("\n" + "=" * 74)
print("TAHAP 4: PELATIHAN ULANG & EVALUASI FINAL PADA BACE_test.csv (BAGIAN E4)")
print("=" * 74)

# Data uji baru dimuat SEKARANG setelah model dikunci
test_df = pd.read_csv("BACE_test.csv")
X_test = test_df[feature_cols].copy()
y_test = test_df["label"].values

if selected_name == "Random Forest":
    final_model = RandomForestClassifier(n_estimators=100, random_state=42)
else:
    final_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))
    ])

# Latih ulang pada 100% data latih dan evaluasi TEPAT SATU KALI pada test set
final_model.fit(X_train, y_train)
y_test_pred = final_model.predict(X_test)
res_test = hitung_metrik_lengkap(y_test, y_test_pred)

print(f"Dimensi BACE_test.csv : {len(test_df)} senyawa (Kelas 0: {(y_test==0).sum()}, Kelas 1: {(y_test==1).sum()})")
print("Confusion Matrix Test Set (Baris = Aktual [0, 1], Kolom = Prediksi [0, 1]):")
print(res_test["CM"])

# Tabel Rekapitulasi Utama Sesuai Format Naskah Soal E4
rekap_e4 = pd.DataFrame([
    {"Tahap / Model": "CV-RF",      **{k: res_rf[k]   for k in ["TP", "TN", "FP", "FN", "Acc", "Prec", "Recall", "Spec", "F1"]}},
    {"Tahap / Model": "CV-SVM",     **{k: res_svm[k]  for k in ["TP", "TN", "FP", "FN", "Acc", "Prec", "Recall", "Spec", "F1"]}},
    {"Tahap / Model": selected_tag, **{k: res_test[k] for k in ["TP", "TN", "FP", "FN", "Acc", "Prec", "Recall", "Spec", "F1"]}},
])
print("\n[E4] TABEL REKAPITULASI UTAMA (PROPORSI):")
print(rekap_e4.round(4).to_string(index=False))

# ==============================================================================
# TAHAP 5: EKSTRAKSI ERROR ANALYSIS (F2) & BUKTI VISUAL INSIGHT (F3)
# ==============================================================================
print("\n" + "=" * 74)
print("TAHAP 5: ERROR ANALYSIS TEST SET (F2) & DATA PENDUKUNG INSIGHT (F3)")
print("=" * 74)

test_eval_df = test_df.copy()
test_eval_df["prediksi"] = y_test_pred

fp_df = test_eval_df[(test_eval_df["label"] == 0) & (test_eval_df["prediksi"] == 1)].copy()
fn_df = test_eval_df[(test_eval_df["label"] == 1) & (test_eval_df["prediksi"] == 0)].copy()
print(f"Total Kesalahan pada Test Set : {len(fp_df) + len(fn_df)} senyawa (FP = {len(fp_df)}, FN = {len(fn_df)})")

# Ambil 2 contoh FP dan 1 contoh FN (mewakili kedua jenis kesalahan)
sample_errors = pd.concat([
    fp_df.head(2).assign(jenis_kesalahan="False Positive (FP)"),
    fn_df.head(1).assign(jenis_kesalahan="False Negative (FN)")
], ignore_index=True)

cols_f2 = ["compound_id", "label", "prediksi", "jenis_kesalahan", "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumAromaticRings"]
print("\n[F2] Tiga Sampel Senyawa Salah Prediksi pada Test Set:")
print(sample_errors[cols_f2].round(3).to_string(index=False))

print("\nReferensi Rata-Rata Fitur Data Latih per Kelas (Pembanding F2):")
print(train_df.groupby("label")[["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumAromaticRings"]].mean().round(3).to_string())

# Gambar 4: Feature Importance RF & Stabilitas F1 Antar-Fold vs Test Set (F3)
rf_importances = pd.Series(
    final_model.feature_importances_ if selected_name == "Random Forest" else RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train).feature_importances_,
    index=feature_cols
).sort_values(ascending=True)

print("\n[F3] Top 5 Fitur Paling Berpengaruh (Gini Importance Random Forest):")
print(rf_importances.sort_values(ascending=False).head(5).round(4).to_string())

print("\n[F3] Variasi F1-Score per Fold pada CV:")
for i, (f_rf, f_svm) in enumerate(zip(rf_fold_f1, svm_fold_f1), start=1):
    print(f"     Fold {i}: F1 RF = {f_rf:.4f} | F1 SVM = {f_svm:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
rf_importances.plot(kind="barh", color="#2B5C8F", edgecolor="black", ax=axes[0])
axes[0].set_xlabel("Gini Feature Importance")
axes[0].set_title("Peringkat Kepentingan 14 Fitur Molekuler (RF)", fontweight="bold")

x_pos = np.arange(1, 6)
axes[1].plot(x_pos, rf_fold_f1, marker="o", linewidth=2, color="#D95F02", label="RF (5-Fold CV)")
axes[1].plot(x_pos, svm_fold_f1, marker="s", linewidth=2, linestyle="--", color="#4A6FA5", label="SVM RBF (5-Fold CV)")
axes[1].axhline(res_test["F1"], color="#1B9E77", linestyle=":", linewidth=2.2, label=f"Test Set Terpilih ({res_test['F1']:.3f})")
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels([f"Fold {i}" for i in range(1, 6)])
axes[1].set_ylim(0.5, 1.0)
axes[1].set_ylabel("F1-Score (Kelas Positif)")
axes[1].set_title("Stabilitas F1 Antar-Scaffold Fold vs. Test Set", fontweight="bold")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig("aset_laporan/F3_insight_analisis.png", dpi=300)
plt.close()

print("\n[SELESAI SEMUA TAHAP KELOMPOK I (TAHAP 1 - 5)]")
print("Daftar 4 gambar tersimpan di folder 'aset_laporan/':")
for img_name in sorted(os.listdir("aset_laporan")):
    print(" - aset_laporan/" + img_name)