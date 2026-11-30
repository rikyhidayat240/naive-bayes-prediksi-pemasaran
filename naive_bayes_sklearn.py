import warnings

import numpy as np
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

from naive_bayes import NaiveBayes, muat_dataset

X, y, nama = muat_dataset("data/dataset.csv")

# CategoricalNB hanya menerima fitur berupa bilangan bulat 0..k-1,
# jadi nilai teks diubah dulu menjadi kode angka dengan OrdinalEncoder.
enc = OrdinalEncoder()
X_kode = enc.fit_transform(X).astype(int)
print("Kategori:", {n: [str(v) for v in c] for n, c in zip(nama, enc.categories_)})
print("X terkode:", X_kode.tolist())

# alpha=1.0 -> Laplace smoothing
model = CategoricalNB(alpha=1.0)
model.fit(X_kode, y)
kelas = [str(c) for c in model.classes_]

print("\n=== CategoricalNB (alpha = 1.0) ===")
print("Prior:", {c: round(float(p), 4) for c, p in zip(kelas, np.exp(model.class_log_prior_))})
for j, n in enumerate(nama):
    for c, baris in zip(kelas, np.exp(model.feature_log_prob_[j])):
        for v, p in zip(enc.categories_[j], baris):
            print(f"P({n}={v} | {c}) = {p:.4f}")

data_uji = [["Ya", "Sedang"], ["Ya", "Tinggi"], ["Tidak", "Sedang"]]
proba = model.predict_proba(enc.transform(data_uji))
prediksi = model.predict(enc.transform(data_uji))
manual = NaiveBayes(alpha=1).fit(X, y, nama)
print()
for uji, p, lbl in zip(data_uji, proba, prediksi):
    pm = manual.predict_proba(uji)
    cocok = np.allclose(p, [pm[c] for c in kelas])
    print(uji, "-> proba", {c: round(float(v), 4) for c, v in zip(kelas, p)},
          "| prediksi:", lbl, "| sama dengan manual:", cocok)

# Perbandingan: alpha = 0 (tanpa smoothing) pada scikit-learn
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    m0 = CategoricalNB(alpha=0.0).fit(X_kode, y)
    p0 = m0.predict_proba(enc.transform(data_uji))
print("\n=== CategoricalNB (alpha = 0.0) ===")
for uji, p in zip(data_uji, p0):
    print(uji, "-> proba", [round(float(v), 4) for v in p])
