# Gerekli Kütüphaneler
import os
import keras
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout

# ==============================================================================
# 1. YAPILANDIRMA BÖLÜMÜ - DENEYLER İÇİN BU BÖLÜMÜ DEĞİŞTİRİN
# ==============================================================================
MODEL_ADI = "model_4"
EPOCHS = 20
BATCH_SIZE = 64
DROPOUT_RATE = 0.5

# ==============================================================================
# 2. SONUÇLARIN KAYDEDİLECEĞİ KLASÖRLERİ OLUŞTURMA
# ==============================================================================
# Ana sonuçlar klasörü
results_dir = "results"
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

# Modele özgü klasör
model_dir = os.path.join(results_dir, MODEL_ADI)
if not os.path.exists(model_dir):
    os.makedirs(model_dir)

# Kaydedilecek dosyaların yolları
model_path = os.path.join(model_dir, f"{MODEL_ADI}.keras")
summary_path = os.path.join(model_dir, f"{MODEL_ADI}_summary.txt")
loss_plot_path = os.path.join(model_dir, f"{MODEL_ADI}_loss_plot.png")
accuracy_plot_path = os.path.join(model_dir, f"{MODEL_ADI}_accuracy_plot.png")

# ==============================================================================
# 3. VERİ SETİNİ YÜKLEME VE HAZIRLAMA
# ==============================================================================
fashion_mnist = keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Veri setini eğitim ve doğrulama olarak bölme
train_images, validation_images, train_labels, validation_labels = train_test_split(
    train_images, train_labels, train_size=0.8, random_state=42 # random_state eklemek tekrarlanabilir sonuçlar sağlar
)

# Özellik ölçeklendirme (Piksel değerlerini 0-1 arasına getirme)
train_images = train_images / 255.0
validation_images = validation_images / 255.0
test_images = test_images / 255.0

# Görüntüleri CNN için uygun formata getirme (kanal ekleme)
train_images = train_images.reshape(-1, 28, 28, 1)
validation_images = validation_images.reshape(-1, 28, 28, 1)
test_images = test_images.reshape(-1, 28, 28, 1)

# Sınıf isimleri (isteğe bağlı, tahmin kısmında kullanılabilir)
class_name = ['tshirt', 'pantalon', 'kazak', 'elbise', 'ceket', 'sandalet', 'gömlek', 'spor ayakkabı', 'canta', 'cizme']

# ==============================================================================
# 4. MODEL OLUŞTURMA
# ==============================================================================
model = Sequential()

# Evrişimli Katman 1
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(MaxPooling2D(pool_size=(2, 2))) # Boyut küçültme ve özellik belirginleştirme

# Evrişimli Katman 2
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2))) # Tekrar boyut küçültme

# Düzleştirme Katmanı
model.add(Flatten())

# Tam Bağlantı Katmanı
model.add(Dense(256, activation='relu')) # Nöron sayısı artırıldı
model.add(Dropout(DROPOUT_RATE)) # Aşırı öğrenmeyi önlemek için Dropout katmanı

# Çıkış Katmanı
model.add(Dense(10, activation='softmax'))

# Modeli derleme
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# ==============================================================================
# 5. MODEL ÖZETİNİ DOSYAYA KAYDETME
# ==============================================================================
with open(summary_path, 'w') as f:
    # model.summary() çıktısını dosyaya yazdırma
    model.summary(print_fn=lambda x: f.write(x + '\n'))
print(f"Model özeti '{summary_path}' dosyasına kaydedildi.")

# ==============================================================================
# 6. MODELİ EĞİTME
# ==============================================================================
print(f"\n'{MODEL_ADI}' modeli eğitiliyor...")
history = model.fit(
    train_images,
    train_labels,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(validation_images, validation_labels)
)
print("Model eğitimi tamamlandı.")

# ==============================================================================
# 7. MODELİ KAYDETME
# ==============================================================================
model.save(model_path)
print(f"Eğitilmiş model '{model_path}' dosyasına kaydedildi.")

# ==============================================================================
# 8. EĞİTİM GRAFİKLERİNİ OLUŞTURMA VE KAYDETME
# ==============================================================================

# Kayıp Grafiği
plt.figure(figsize=(10, 5))
plt.title(f'{MODEL_ADI} - Kayıp Grafiği (Loss)')
plt.plot(history.history['loss'], color='blue', label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], color='orange', label='Doğrulama Kaybı')
plt.xlabel('Epochs')
plt.ylabel('Kayıp (Loss)')
plt.legend()
plt.savefig(loss_plot_path)
plt.close() # Grafiği ekranda göstermeden kapatır
print(f"Kayıp grafiği '{loss_plot_path}' dosyasına kaydedildi.")


# Doğruluk Grafiği
plt.figure(figsize=(10, 5))
plt.title(f'{MODEL_ADI} - Sınıflandırma Doğruluğu (Accuracy)')
plt.plot(history.history['accuracy'], color='blue', label='Eğitim Doğruluğu')
plt.plot(history.history['val_accuracy'], color='orange', label='Doğrulama Doğruluğu')
plt.xlabel('Epochs')
plt.ylabel('Doğruluk (Accuracy)')
plt.legend()
plt.savefig(accuracy_plot_path)
plt.close() # Grafiği ekranda göstermeden kapatır
print(f"Doğruluk grafiği '{accuracy_plot_path}' dosyasına kaydedildi.")


# ==============================================================================
# 9. MODELİ TEST VERİSİYLE DEĞERLENDİRME
# ==============================================================================
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print("\nTest sonuçları:")
print(f"Test Kaybı: {test_loss:.4f}")
print(f"Test Doğruluğu: {test_acc:.4f}")