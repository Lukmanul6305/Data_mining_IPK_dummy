"""Klasifikasi tingkat IPK mahasiswa: C4.5 (Decision Tree) vs Naive Bayes.

Mengikuti jurnal: Desiani, Yahdin, Rodiah (2020), "Prediksi Tingkat IPK Akademik
Mahasiswa dengan Menggunakan Teknik Data Mining", JTIIK 7(6), 1237-1244.
Evaluasi: 10-fold cross validation, confusion matrix, precision, recall, akurasi.
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

warnings.filterwarnings("ignore")  # kelas 4 hanya 7 data (< 10 fold), memang disengaja

FILE_DATA = "dataset_ipk_mahasiswa.csv"
HASIL = Path("hasil")
HASIL.mkdir(exist_ok=True)
NAMA_KELAS = {1: "Tidak memuaskan", 2: "Memuaskan", 3: "Sangat memuaskan", 4: "Cumlaude"}


# ---------- 1. Muat data ----------
def muat_data():
    df = pd.read_csv(FILE_DATA)
    assert df.isna().sum().sum() == 0, "Dataset tidak boleh ada nilai kosong"
    X = df.drop(columns=["id", "ipk"]).astype(str)  # semua atribut dianggap kategorik
    y = df["ipk"].astype(int)
    return df, X, y


# ---------- 2. Gain Ratio (rumus C4.5 pada jurnal) ----------
def entropy(y):
    p = y.value_counts(normalize=True).values
    return float(-(p * np.log2(p)).sum())


def gain_ratio(kolom, y):
    total = len(y)
    gain, split_info = entropy(y), 0.0
    for _, idx in kolom.groupby(kolom).groups.items():
        bobot = len(idx) / total
        gain -= bobot * entropy(y.loc[idx])
        split_info -= bobot * np.log2(bobot)
    return gain, (gain / split_info if split_info > 0 else 0.0)


def tabel_gain(X, y):
    baris = [(a, *gain_ratio(X[a], y)) for a in X.columns]
    return (pd.DataFrame(baris, columns=["atribut", "gain", "gain_ratio"])
            .sort_values("gain", ascending=False).reset_index(drop=True))


# ---------- 3. Evaluasi ----------
def evaluasi(y_asli, y_pred):
    kelas = sorted(y_asli.unique())
    cm = confusion_matrix(y_asli, y_pred, labels=kelas)
    p, r, _, _ = precision_recall_fscore_support(y_asli, y_pred, labels=kelas, zero_division=0)
    return cm, p, r, accuracy_score(y_asli, y_pred)


def simpan_cm(cm, judul, nama_file):
    fig, ax = plt.subplots(figsize=(5, 4.3))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), [1, 2, 3, 4]); ax.set_yticks(range(4), [1, 2, 3, 4])
    ax.set_xlabel("Label prediksi"); ax.set_ylabel("Label sebenarnya"); ax.set_title(judul)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(HASIL / nama_file, dpi=140); plt.close(fig)


def main():
    df, X, y = muat_data()
    out = []
    cetak = lambda s="": (print(s), out.append(s))

    cetak(f"Jumlah data: {len(df)} | atribut: {X.shape[1]} | kelas: {sorted(y.unique())}")
    cetak("Distribusi kelas:")
    for k, n in y.value_counts().sort_index().items():
        cetak(f"  {k} ({NAMA_KELAS[k]}): {n}")

    # Gain / Gain Ratio
    tg = tabel_gain(X, y)
    cetak("\n=== Gain dan Gain Ratio per atribut (dasar pemilihan akar C4.5) ===")
    cetak(tg.round(4).to_string(index=False))
    cetak(f"Atribut akar (Gain tertinggi): {tg.loc[0, 'atribut']}")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(tg.atribut[::-1], tg.gain[::-1], color="#4f46e5")
    ax.set_xlabel("Information Gain"); ax.set_title("Gain tiap atribut")
    fig.tight_layout(); fig.savefig(HASIL / "gain_atribut.png", dpi=140); plt.close(fig)

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # C4.5 (pohon keputusan, kriteria entropy) pada data one-hot
    X_oh = pd.get_dummies(X).astype(int)
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=5,
                                  min_samples_leaf=3, random_state=42)
    y_tree = cross_val_predict(tree, X_oh, y, cv=cv)

    # Naive Bayes kategorik
    X_ord = OrdinalEncoder().fit_transform(X).astype(int)
    nb = CategoricalNB(alpha=1.0, min_categories=X_ord.max(axis=0) + 1)
    y_nb = cross_val_predict(nb, X_ord, y, cv=cv)

    ringkas = []
    for nama, pred, file in [("C4.5 (Decision Tree)", y_tree, "cm_c45.png"),
                             ("Naive Bayes", y_nb, "cm_naive_bayes.png")]:
        cm, p, r, acc = evaluasi(y, pred)
        simpan_cm(cm, f"Confusion Matrix {nama}", file)
        cetak(f"\n=== {nama} - 10-fold cross validation ===")
        cetak("Confusion matrix (baris = sebenarnya, kolom = prediksi):")
        cetak(pd.DataFrame(cm, index=[1, 2, 3, 4], columns=[1, 2, 3, 4]).to_string())
        cetak(f"Akurasi: {acc * 100:.2f}%")
        for k, pi, ri in zip([1, 2, 3, 4], p, r):
            cetak(f"  Kelas {k} ({NAMA_KELAS[k]}): precision {pi * 100:5.1f}% | recall {ri * 100:5.1f}%")
        ringkas.append((nama, acc * 100, p * 100, r * 100))

    # Perbandingan
    cetak("\n=== Perbandingan ===")
    pemenang = max(ringkas, key=lambda t: t[1])
    for nama, acc, *_ in ringkas:
        cetak(f"{nama}: akurasi {acc:.2f}%")
    cetak(f"Akurasi tertinggi: {pemenang[0]}")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar([r[0] for r in ringkas], [r[1] for r in ringkas], color=["#0f766e", "#4f46e5"], width=0.5)
    for i, r_ in enumerate(ringkas):
        ax.text(i, r_[1] + 1, f"{r_[1]:.2f}%", ha="center")
    ax.set_ylim(0, 100); ax.set_ylabel("Akurasi (%)"); ax.set_title("Perbandingan akurasi")
    fig.tight_layout(); fig.savefig(HASIL / "perbandingan_akurasi.png", dpi=140); plt.close(fig)

    # Pohon & aturan dari seluruh data (untuk interpretasi seperti pohon keputusan jurnal)
    tree.fit(X_oh, y)
    cetak("\n=== Aturan pohon keputusan (model dilatih pada seluruh data) ===")
    cetak(export_text(tree, feature_names=list(X_oh.columns)))
    fig, ax = plt.subplots(figsize=(20, 9))
    plot_tree(tree, feature_names=list(X_oh.columns), class_names=[NAMA_KELAS[k] for k in [1, 2, 3, 4]],
              filled=True, fontsize=7, max_depth=3, ax=ax)
    fig.tight_layout(); fig.savefig(HASIL / "pohon_keputusan.png", dpi=120); plt.close(fig)

    # Contoh prediksi satu mahasiswa baru dengan Naive Bayes
    enc = OrdinalEncoder().fit(X)
    nb.fit(enc.transform(X).astype(int), y)
    baru = pd.DataFrame([{"jenis_kelamin": "0", "jam_belajar": "3", "pendidikan_ayah": "S1",
                          "pekerjaan_ayah": "PNS", "pendidikan_ibu": "SMA", "pekerjaan_ibu": "IRT",
                          "daerah_asal": "KT", "tempat_tinggal": "Ortu", "toefl": "Cukup"}])
    prob = nb.predict_proba(enc.transform(baru).astype(int))[0]
    cetak("\n=== Contoh prediksi mahasiswa baru (Naive Bayes) ===")
    cetak(baru.iloc[0].to_string())
    for k, pr in zip(nb.classes_, prob):
        cetak(f"  P(kelas {k} - {NAMA_KELAS[k]}) = {pr * 100:.1f}%")
    cetak(f"Prediksi: {NAMA_KELAS[int(nb.classes_[prob.argmax()])]}")

    (HASIL / "laporan_hasil.txt").write_text("\n".join(out), encoding="utf-8")
    print("\nOutput tersimpan di folder 'hasil/'")


if __name__ == "__main__":
    main()
