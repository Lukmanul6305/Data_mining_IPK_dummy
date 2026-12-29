"""Membuat dataset DUMMY prediksi tingkat IPK mahasiswa.

Struktur atribut dan label mengikuti jurnal Desiani dkk. (JTIIK, 2020):
141 data, 10 atribut, 4 kelas IPK. Isi datanya buatan sendiri (bukan data asli).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 141

pddk = ["SD", "SMP", "SMA", "D", "S1", "S2"]
kerja_a = ["BRH", "SW", "PNS", "NonPNS"]
kerja_i = ["BRH", "SW", "PNS", "NonPNS", "IRT"]

df = pd.DataFrame({
    "jenis_kelamin": rng.choice([0, 1], N, p=[0.6, 0.4]),
    "jam_belajar": rng.choice([1, 2, 3], N, p=[0.35, 0.40, 0.25]),
    "pendidikan_ayah": rng.choice(pddk, N, p=[0.12, 0.13, 0.35, 0.08, 0.25, 0.07]),
    "pekerjaan_ayah": rng.choice(kerja_a, N, p=[0.25, 0.30, 0.25, 0.20]),
    "pendidikan_ibu": rng.choice(pddk, N, p=[0.15, 0.15, 0.37, 0.08, 0.22, 0.03]),
    "pekerjaan_ibu": rng.choice(kerja_i, N, p=[0.10, 0.12, 0.13, 0.10, 0.55]),
    "daerah_asal": rng.choice(["KT", "D"], N, p=[0.55, 0.45]),
    "tempat_tinggal": rng.choice(["Kost", "Ortu"], N, p=[0.6, 0.4]),
    "toefl": rng.choice(["Cukup", "Kurang"], N, p=[0.35, 0.65]),
})

# Skor tersembunyi: TOEFL paling berpengaruh, lalu jam belajar, pendidikan ayah,
# pekerjaan ayah, tempat tinggal (sesuai temuan pohon keputusan di jurnal) + noise.
skor = (
    2.0 * (df.toefl == "Cukup")
    + 0.9 * (df.jam_belajar - 1)
    + 0.45 * df.pendidikan_ayah.map({k: i for i, k in enumerate(pddk)})
    + 0.25 * df.pendidikan_ibu.map({k: i for i, k in enumerate(pddk)})
    + 0.5 * df.pekerjaan_ayah.isin(["PNS", "NonPNS"])
    + 0.3 * (df.tempat_tinggal == "Ortu")
    + rng.normal(0, 0.25, N)
)

# Komposisi kelas dibuat timpang seperti jurnal: kelas 4 (cumlaude) sangat sedikit.
jumlah = [36, 28, 70, 7]
urut = np.argsort(skor.values)
label = np.zeros(N, dtype=int)
awal = 0
for k, j in enumerate(jumlah, start=1):
    label[urut[awal:awal + j]] = k
    awal += j
df["ipk"] = label

df.insert(0, "id", range(1, N + 1))
df.to_csv("dataset_ipk_mahasiswa.csv", index=False)
print(df.head(), "\n\nDistribusi kelas:\n", df.ipk.value_counts().sort_index())
