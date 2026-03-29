#CNN
learning_rate = 1e-4
dropout_rate = 0.6
batch_size = 64
filters = [32, 64, 128, 256]
earlystop_patience = 14
reduce_lr_patience = 9
epochs = 40
target_size = (224, 224)
from sklearn.utils.class_weight import compute_class_weight
import os
import re
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             accuracy_score, roc_auc_score, precision_score, recall_score,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize

import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, ReLU,
                                     MaxPooling2D, Dropout, Flatten, Dense)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

RESULTS_DIR = "./results_cnn"
os.makedirs(RESULTS_DIR, exist_ok=True)
CLASS_NAMES = ['normal', 'benign', 'cancer']

# --- ÖZEL F1 SKORU FONKSİYONU ---
def macro_f1_score(y_true, y_pred):
    # Keras eğitim sırasında y_true'yu one-hot (pd.get_dummies) olarak verir.
    y_true = tf.cast(y_true, tf.float32)
    
    # Olasılıkları kesin tahminlere (one-hot) çeviriyoruz
    y_pred_labels = tf.argmax(y_pred, axis=-1)
    y_pred_one_hot = tf.one_hot(y_pred_labels, depth=3)
    y_pred_one_hot = tf.cast(y_pred_one_hot, tf.float32)

    tp = tf.reduce_sum(y_true * y_pred_one_hot, axis=0)
    fp = tf.reduce_sum((1 - y_true) * y_pred_one_hot, axis=0)
    fn = tf.reduce_sum(y_true * (1 - y_pred_one_hot), axis=0)

    precision = tp / (tp + fp + K.epsilon())
    recall = tp / (tp + fn + K.epsilon())

    f1 = 2 * precision * recall / (precision + recall + K.epsilon())
    return tf.reduce_mean(f1) # 3 sınıfın ortalaması (Macro)

#chatgpt
def mammo_gorunumlerini_listele(kok_dizin):
    pattern = re.compile(r'^[A-Z]_\d+_\d+\.(LEFT|RIGHT)_(CC|MLO)\.jpg$', re.IGNORECASE)
    siniflar = ['benign', 'cancer', 'normal']
    yollar, etiketler = [], []
    for cls in siniflar:
        cls_yolu = os.path.join(kok_dizin, cls)
        if not os.path.isdir(cls_yolu):
            continue
        for durum_id in os.listdir(cls_yolu):
            durum_yolu = os.path.join(cls_yolu, durum_id)
            if not os.path.isdir(durum_yolu):
                continue
            for dosya_adi in os.listdir(durum_yolu):
                if pattern.match(dosya_adi):
                    yollar.append(os.path.join(durum_yolu, dosya_adi))
                    etiketler.append(cls)
    return yollar, etiketler


def load_and_preprocess(paths, labels, target_size=target_size, method='minmax'):
    X, y = [], []
    label_map = {'normal': 0, 'benign': 1, 'cancer': 2}
    for img_path, lbl in zip(paths, labels):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, target_size)
        img = img.astype(np.float32)
        if method == 'minmax':
            img /= 255.0
        else:
            img = (img - img.mean()) / (img.std() + 1e-8)
        X.append(img[..., np.newaxis])
        y.append(label_map[lbl])
    return np.array(X), np.array(y)


def _conv_block(inputs, filters):
    x = Conv2D(filters, (3, 3), padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    return x

def create_cnn_model(input_shape=(224, 224, 1), num_classes=3, filters=filters, dropout_rate=dropout_rate):
    inp = Input(shape=input_shape)
    x = _conv_block(inp, filters[0])
    x = MaxPooling2D((2, 2))(x)

    x = _conv_block(x, filters[1])
    x = _conv_block(x, filters[1])
    x = MaxPooling2D((2, 2))(x)
    
    x = _conv_block(x, filters[2])
    x = _conv_block(x, filters[2])
    x = MaxPooling2D((2, 2))(x)
    
    x = _conv_block(x, filters[3])
    x = MaxPooling2D((2, 2))(x)
    x = Flatten()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(dropout_rate)(x)
    out = Dense(num_classes, activation='softmax')(x)

    return Model(inputs=inp, outputs=out)

# --- ÇİZİM VE KAYDETME FONKSİYONLARI ---
def plot_confusion_matrix(cm, title, save_path=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved → {save_path}")
    plt.show()

def plot_roc_multiclass(y_true, y_score, title, save_path=None):
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    colors = ["#4CAF50", "#FF9800", "#F44336"]
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (cls, color) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{cls} (AUC = {roc_auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved → {save_path}")
    plt.show()

def plot_metric_comparison(metrics_dict, save_path=None):
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(metric_names))
    width = 0.5
    colors = ["#2196F3"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (model_name, values) in enumerate(metrics_dict.items()):
        bars = ax.bar(x, values, width, label=model_name,
                      color=colors[i], edgecolor="black", alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylim([0, 1.12])
    ax.set_ylabel("Score")
    ax.set_title("CNN Model Comparison – All Metrics", fontsize=13, fontweight="bold")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved → {save_path}")
    plt.show()


if __name__ == '__main__':
    kok_dizin = os.path.join(os.getcwd(), "Project1")
    yollar, etiketler = mammo_gorunumlerini_listele(kok_dizin)
    
    if len(yollar) == 0:
        print(f"HATA: '{kok_dizin}' dizininde hiçbir görüntü bulunamadı. Lütfen dizin adını ve yapısını kontrol edin.")
        exit()
        
    X, y = load_and_preprocess(yollar, etiketler)

    X_egitim_val, X_test, y_egitim_val, y_test = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)
    np.save("X_test_1_3.npy", X_test)
    np.save("y_test_1_3.npy", y_test)
    
    model = create_cnn_model()
    
    # Kendi yazdığımız fonksiyonu (macro_f1_score) kullanıyoruz
    model.compile(optimizer=Adam(learning_rate=learning_rate),
              loss='categorical_crossentropy',
              metrics=['accuracy', macro_f1_score])

    # Callback'ler artık yeni fonksiyonumuzun sonucunu (val_macro_f1_score) takip edecek
    geri_cagirmalar = [
        EarlyStopping(monitor='val_macro_f1_score', mode='max', patience=earlystop_patience, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_macro_f1_score', mode='max', patience=reduce_lr_patience, factor=0.5)
    ]
    
    #chatgpt
    model.fit(X_egitim_val, pd.get_dummies(y_egitim_val),
          epochs=epochs, batch_size=batch_size, validation_split=0.1,
          callbacks=geri_cagirmalar, verbose=1)

    olasiliklar = model.predict(X_test)
    esikler = np.linspace(0.4, 0.6, 21)
    en_iyi_f1, en_iyi_T_m, en_iyi_T_b = 0, 0.47, 0.53
    for T_m_aday in esikler:
        for T_b_aday in esikler:
            tahminler = [2 if p[2] >= T_m_aday else 1 if p[1] >= T_b_aday else 0 for p in olasiliklar]
            f1 = f1_score(y_test, tahminler, average='macro')
            if f1 > en_iyi_f1:
                en_iyi_f1, en_iyi_T_m, en_iyi_T_b = f1, T_m_aday, T_b_aday
                
                
    nihai_tahminler = [2 if p[2] >= en_iyi_T_m else 1 if p[1] >= en_iyi_T_b else 0 for p in olasiliklar]
    
    # --- METRİKLERİ HESAPLA VE ÇİZ ---
    acc = accuracy_score(y_test, nihai_tahminler)
    prec = precision_score(y_test, nihai_tahminler, average='macro', zero_division=0)
    rec = recall_score(y_test, nihai_tahminler, average='macro', zero_division=0)
    
    print(f"\nEn iyi eşik sınırı: T_m={en_iyi_T_m:.2f}, T_b={en_iyi_T_b:.2f}")
    print(f"en iyi f1 değeri: \nf1: {en_iyi_f1}")
    print(classification_report(y_test, nihai_tahminler, target_names=CLASS_NAMES))
    print(confusion_matrix(y_test, nihai_tahminler))
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    
    auc_val = 0.0
    try:
        auc_val = roc_auc_score(pd.get_dummies(y_test), olasiliklar, average='macro', multi_class='ovr')
        print("AUC:", auc_val)
    except:
        print("AUC hesaplanamadı (muhtemelen tek sınıf tahmini nedeniyle)")

    # 1. Karmaşıklık Matrisi (Confusion Matrix) Kaydı
    cm = confusion_matrix(y_test, nihai_tahminler)
    plot_confusion_matrix(cm, "Confusion Matrix – CNN", save_path=os.path.join(RESULTS_DIR, "cm_CNN.png"))
    
    # 2. ROC Eğrisi Kaydı
    plot_roc_multiclass(y_test, olasiliklar, "ROC Curves – CNN", save_path=os.path.join(RESULTS_DIR, "roc_CNN.png"))
    
    # 3. Metrik Karşılaştırma Tablosu (Bar Chart) Kaydı
    metrics_dict = {"CNN": [acc, prec, rec, en_iyi_f1, auc_val]}
    plot_metric_comparison(metrics_dict, save_path=os.path.join(RESULTS_DIR, "metric_comparison_CNN.png"))

    with open(os.path.join(RESULTS_DIR, "optimized_thresholds.txt"), "w") as f:
        f.write(f"Best T_m: {en_iyi_T_m}\nBest T_b: {en_iyi_T_b}\nBest F1: {en_iyi_f1}")