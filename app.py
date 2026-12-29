"""Dashboard web (Flask) untuk project data mining prediksi IPK: C4.5 vs Naive Bayes."""
import random
import warnings

import pandas as pd
from flask import Flask, redirect, render_template, request, url_for
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

import main as dm  # memakai fungsi data mining dari main.py

warnings.filterwarnings("ignore")
app = Flask(__name__)

NAMA_ATRIBUT = {
    "jenis_kelamin": "Jenis kelamin", "jam_belajar": "Jam belajar",
    "pendidikan_ayah": "Pendidikan ayah", "pekerjaan_ayah": "Pekerjaan ayah",
    "pendidikan_ibu": "Pendidikan ibu", "pekerjaan_ibu": "Pekerjaan ibu",
    "daerah_asal": "Daerah asal", "tempat_tinggal": "Tempat tinggal", "toefl": "Nilai TOEFL",
}
LABEL_NILAI = {
    "jenis_kelamin": {"0": "Perempuan", "1": "Laki-laki"},
    "jam_belajar": {"1": "1 hari sebelum ujian", "2": "2-3 hari sebelum ujian", "3": "Lebih dari 3 hari"},
    "daerah_asal": {"KT": "Kota", "D": "Desa"},
    "tempat_tinggal": {"Kost": "Kost", "Ortu": "Bersama orang tua"},
}

DF, X, Y = dm.muat_data()
OPSI = {a: [(v, LABEL_NILAI.get(a, {}).get(v, v)) for v in sorted(X[a].unique())] for a in X.columns}
ENC = OrdinalEncoder().fit(X)
X_ORD = ENC.transform(X).astype(int)
NB_FULL = CategoricalNB(alpha=1.0, min_categories=X_ORD.max(axis=0) + 1).fit(X_ORD, Y)
HASIL = {}


def jalankan_model(seed):
    """Latih C4.5 dan Naive Bayes dengan 10-fold CV, simpan hasilnya."""
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=3, random_state=42)
    nb = CategoricalNB(alpha=1.0, min_categories=X_ORD.max(axis=0) + 1)
    preds = {"C4.5 (Decision Tree)": cross_val_predict(tree, pd.get_dummies(X).astype(int), Y, cv=cv),
             "Naive Bayes": cross_val_predict(nb, X_ORD, Y, cv=cv)}
    model = {}
    for nama, pred in preds.items():
        cm, p, r, acc = dm.evaluasi(Y, pred)
        model[nama] = {"cm": cm.tolist(), "p": (p * 100).round(1).tolist(),
                       "r": (r * 100).round(1).tolist(), "acc": round(acc * 100, 2)}
    gain = dm.tabel_gain(X, Y)
    HASIL.update(seed=seed, model=model, gain=gain.to_dict("records"))


jalankan_model(42)


@app.context_processor
def umum():
    return {"menu": [("dashboard", "Dashboard"), ("dataset", "Dataset"), ("model", "Model"),
                     ("prediksi", "Prediksi"), ("jurnal", "Jurnal")],
            "nama_kelas": dm.NAMA_KELAS, "nama_atribut": NAMA_ATRIBUT, "hasil": HASIL}


@app.route("/")
def dashboard():
    dist = Y.value_counts().sort_index().to_dict()
    terbaik = max(HASIL["model"].items(), key=lambda t: t[1]["acc"])[0]
    return render_template("dashboard.html", total=len(DF), n_atribut=X.shape[1], dist=dist,
                           maks=max(dist.values()), terbaik=terbaik, gain=HASIL["gain"][:5])


@app.route("/dataset")
def dataset():
    kelas = request.args.get("kelas", type=int)
    data = DF if kelas not in (1, 2, 3, 4) else DF[DF["ipk"] == kelas]
    return render_template("dataset.html", baris=data.to_dict("records"), kelas=kelas, kolom=list(DF.columns))


@app.route("/model")
def model():
    return render_template("model.html")


@app.route("/jalankan", methods=["POST"])
def jalankan():
    jalankan_model(random.randint(1, 10_000))
    return redirect(request.referrer or url_for("dashboard"))


@app.route("/prediksi", methods=["GET", "POST"])
def prediksi():
    hasil, nilai, error = None, {}, None
    if request.method == "POST":
        nilai = {a: request.form.get(a, "") for a in X.columns}
        if any(nilai[a] not in [v for v, _ in OPSI[a]] for a in X.columns):
            error = "Semua atribut harus diisi dengan pilihan yang tersedia."
        else:
            prob = NB_FULL.predict_proba(ENC.transform(pd.DataFrame([nilai])).astype(int))[0]
            hasil = {"prob": [(int(k), round(p * 100, 1)) for k, p in zip(NB_FULL.classes_, prob)],
                     "kelas": int(NB_FULL.classes_[prob.argmax()])}
    return render_template("prediksi.html", opsi=OPSI, nilai=nilai, hasil_pred=hasil, error=error)


@app.route("/jurnal")
def jurnal():
    return render_template("jurnal.html")


if __name__ == "__main__":
    app.run(debug=True)  # hanya untuk pengembangan lokal