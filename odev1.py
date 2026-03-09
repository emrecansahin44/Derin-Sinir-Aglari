import os
import pickle
import numpy as np

print("CIFAR-10 veri seti yukleniyor...")
print("-" * 40)

# veri klasoru
veri_klasoru = "cifar-10-batches-py"

# sinif isimlerini oku
meta_dosyasi = os.path.join(veri_klasoru, "batches.meta")

with open(meta_dosyasi, "rb") as f:
    meta = pickle.load(f, encoding="bytes")

sinif_isimleri = [isim.decode("utf-8") for isim in meta[b"label_names"]]

print("Sinif isimleri:")
for i in range(len(sinif_isimleri)):
    print(i, "-", sinif_isimleri[i])

print("-" * 40)

# egitim verilerini oku
X_train_list = []
y_train_list = []

for i in range(1, 6):
    batch_dosyasi = os.path.join(veri_klasoru, f"data_batch_{i}")

    with open(batch_dosyasi, "rb") as f:
        batch = pickle.load(f, encoding="bytes")

    X_train_list.append(batch[b"data"])
    y_train_list.extend(batch[b"labels"])

X_train = np.concatenate(X_train_list)
y_train = np.array(y_train_list)

# test verisi
test_dosyasi = os.path.join(veri_klasoru, "test_batch")

with open(test_dosyasi, "rb") as f:
    test_batch = pickle.load(f, encoding="bytes")

X_test = test_batch[b"data"]
y_test = np.array(test_batch[b"labels"])

print("Veri basariyla yuklendi.")
print("Egitim veri boyutu:", X_train.shape)
print("Test veri boyutu:", X_test.shape)
print("-" * 40)

# kullanicidan mesafe turu al
mesafe_turu = input("Mesafe turunu seciniz (L1 veya L2): ")

# k degeri al
k = int(input("k degeri giriniz: "))

# test index sec
test_index = int(input("Test goruntu index giriniz (0-9999): "))

test_ornek = X_test[test_index]

print("Siniflandirma basliyor...")

# mesafeleri hesapla
if mesafe_turu == "L1":
    mesafeler = np.sum(np.abs(X_train - test_ornek), axis=1)

elif mesafe_turu == "L2":
    mesafeler = np.sqrt(np.sum((X_train - test_ornek) ** 2, axis=1))

else:
    print("Hatali mesafe turu girdiniz.")
    exit()

# en yakin k komsu
sirali_indexler = np.argsort(mesafeler)
en_yakin_k = sirali_indexler[:k]

en_yakin_etiketler = y_train[en_yakin_k]

# oy coklugu
tahmin = np.bincount(en_yakin_etiketler).argmax()

gercek = y_test[test_index]

print("-" * 40)
print("Tahmin edilen sinif:", sinif_isimleri[tahmin])
print("Gercek sinif:", sinif_isimleri[gercek])

if tahmin == gercek:
    print("Dogru siniflandirma")
else:
    print("Yanlis siniflandirma")