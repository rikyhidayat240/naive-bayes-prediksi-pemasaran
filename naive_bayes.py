import csv
from collections import Counter, defaultdict


def muat_dataset(path):
    """Membaca dataset.csv, mengembalikan (fitur, label, nama_fitur)."""
    with open(path, newline="", encoding="utf-8") as f:
        baris = list(csv.DictReader(f))
    nama_fitur = [k for k in baris[0] if k not in ("No", "Kesuksesan")]
    X = [[b[k].strip() for k in nama_fitur] for b in baris]
    y = [b["Kesuksesan"].strip() for b in baris]
    return X, y, nama_fitur


class NaiveBayes:
    def __init__(self, alpha=0.0):
        self.alpha = alpha  # alpha=0 -> tanpa smoothing, alpha=1 -> Laplace

    def fit(self, X, y, nama_fitur):
        self.nama_fitur = nama_fitur
        self.kelas = sorted(set(y))
        n = len(y)
        jumlah_kelas = Counter(y)
        # Prior P(C) = jumlah data kelas C / jumlah seluruh data
        self.prior = {c: jumlah_kelas[c] / n for c in self.kelas}
        # Himpunan nilai unik tiap fitur (untuk penyebut smoothing)
        self.nilai = [sorted({x[j] for x in X}) for j in range(len(nama_fitur))]
        # Hitung kemunculan nilai fitur per kelas
        hitung = defaultdict(int)
        for xi, c in zip(X, y):
            for j, v in enumerate(xi):
                hitung[(j, v, c)] += 1
        # Likelihood P(fitur_j = v | C)
        self.likelihood = {}
        for c in self.kelas:
            for j in range(len(nama_fitur)):
                k = len(self.nilai[j])
                for v in self.nilai[j]:
                    self.likelihood[(j, v, c)] = (
                        (hitung[(j, v, c)] + self.alpha)
                        / (jumlah_kelas[c] + self.alpha * k)
                    )
        return self

    def skor(self, x):
        """Skor tak ternormalisasi: P(C) * prod P(x_j | C)."""
        hasil = {}
        for c in self.kelas:
            s = self.prior[c]
            for j, v in enumerate(x):
                s *= self.likelihood.get((j, v, c), 0.0)
            hasil[c] = s
        return hasil

    def predict_proba(self, x):
        s = self.skor(x)
        total = sum(s.values())
        if total == 0:
            return {c: 1 / len(self.kelas) for c in self.kelas}
        return {c: v / total for c, v in s.items()}

    def predict(self, x):
        p = self.predict_proba(x)
        return max(p, key=p.get)


if __name__ == "__main__":
    X, y, nama = muat_dataset("data/dataset.csv")
    print("Data latih:", len(X), "| Fitur:", nama, "| Kelas:", sorted(set(y)))

    for alpha in (0, 1):
        m = NaiveBayes(alpha).fit(X, y, nama)
        print(f"\n=== alpha = {alpha} ===")
        print("Prior:", {c: round(p, 4) for c, p in m.prior.items()})
        for (j, v, c), p in sorted(m.likelihood.items(), key=lambda t: (t[0][2], t[0][0], t[0][1])):
            print(f"P({nama[j]}={v} | {c}) = {p:.4f}")
        for uji in (["Ya", "Sedang"], ["Ya", "Tinggi"], ["Tidak", "Sedang"]):
            print(uji, "-> skor", {c: round(s, 5) for c, s in m.skor(uji).items()},
                  "| proba", {c: round(p, 4) for c, p in m.predict_proba(uji).items()},
                  "| prediksi:", m.predict(uji))
