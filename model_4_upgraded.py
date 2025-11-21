# Gerekli Kütüphaneler
import os
import keras
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from keras.layers import RandomFlip, RandomRotation, RandomZoom
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ==============================================================================
# 1. YAPILANDIRMA
# ==============================================================================
MODEL_ADI = "model_4_ultimate"
EPOCHS = 50
BATCH_SIZE = 64

# Klasör Ayarları
results_dir = "results"
if not os.path.exists(results_dir): os.makedirs(results_dir)

model_dir = os.path.join(results_dir, MODEL_ADI)
if not os.path.exists(model_dir): os.makedirs(model_dir)

# Kayıt Yolları
model_path = os.path.join(model_dir, f"{MODEL_ADI}.keras")
loss_plot_path = os.path.join(model_dir, f"{MODEL_ADI}_loss_plot.png")
accuracy_plot_path = os.path.join(model_dir, f"{MODEL_ADI}_accuracy_plot.png")

# ==============================================================================
# 2. VERİ HAZIRLIĞI
# ==============================================================================
fashion_mnist = keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Reshape ve Normalize
train_images = train_images.reshape(-1, 28, 28, 1).astype('float32') / 255.0
test_images = test_images.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# ==============================================================================
# 3. MODEL OLUŞTURMA (Ultimate Mimarisi)
# ==============================================================================
model = Sequential()

# --- Augmentation ---
model.add(keras.Input(shape=(28, 28, 1)))
model.add(RandomFlip("horizontal"))
model.add(RandomRotation(0.1))
model.add(RandomZoom(0.1))

# --- CNN Blok 1 ---
model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))

# --- CNN Blok 2 ---
model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))

# --- CNN Blok 3 ---
model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
model.add(BatchNormalization())
model.add(MaxPooling2D((2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())

# --- Tam Bağlantı ---
model.add(Dense(512, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.5))

model.add(Dense(10, activation='softmax'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# ==============================================================================
# 4. EĞİTİM
# ==============================================================================
es = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

print(f"'{MODEL_ADI}' eğitimi başlıyor...")

history = model.fit(
    train_images,
    train_labels,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(test_images, test_labels),
    callbacks=[es, rlr]
)

# ==============================================================================
# 5. KAYDETME VE GRAFİKLER (Eksik olan kısım burasıydı)
# ==============================================================================

# 1. Modeli Kaydet
model.save(model_path)
print(f"\nModel kaydedildi: {model_path}")

# 2. Kayıp (Loss) Grafiği
plt.figure(figsize=(10, 5))
plt.title(f'{MODEL_ADI} - Kayıp (Loss)')
plt.plot(history.history['loss'], label='Eğitim Kaybı', color='blue')
plt.plot(history.history['val_loss'], label='Test Kaybı', color='orange')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.savefig(loss_plot_path)
plt.close()
print(f"Loss grafiği kaydedildi: {loss_plot_path}")

# 3. Doğruluk (Accuracy) Grafiği
plt.figure(figsize=(10, 5))
plt.title(f'{MODEL_ADI} - Doğruluk (Accuracy)')
plt.plot(history.history['accuracy'], label='Eğitim Doğruluğu', color='blue')
plt.plot(history.history['val_accuracy'], label='Test Doğruluğu', color='orange')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig(accuracy_plot_path)
plt.close()
print(f"Accuracy grafiği kaydedildi: {accuracy_plot_path}")

# ==============================================================================
# 6. SONUÇLAR
# ==============================================================================
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print("-" * 30)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")
print("-" * 30)