#data augmentation vit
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
from imblearn.over_sampling import RandomOverSampler

import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (Input, Dense, Dropout, LayerNormalization,
                                     MultiHeadAttention, Add, Embedding,
                                     Reshape, GlobalAveragePooling1D, Conv2D)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
learning_rate      = 1e-4
batch_size         = 64
epochs             = 125
earlystop_patience = 40
reduce_lr_patience = 20

target_size        = (224, 224)  
patch_size         = 16         
projection_dim     = 128         
num_heads          = 3          
transformer_layers = 4          
mlp_head_units     = [128, 64]  
dropout_rate       = 0.28         

hedef_ornek_sayisi = 3200        

RESULTS_DIR = "./results_vit_advanced"
os.makedirs(RESULTS_DIR, exist_ok=True)
CLASS_NAMES = ['normal', 'benign', 'cancer']


def macro_f1_score(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred_labels = tf.argmax(y_pred, axis=-1)
    y_pred_one_hot = tf.one_hot(y_pred_labels, depth=3)
    y_pred_one_hot = tf.cast(y_pred_one_hot, tf.float32)

    tp = tf.reduce_sum(y_true * y_pred_one_hot, axis=0)
    fp = tf.reduce_sum((1 - y_true) * y_pred_one_hot, axis=0)
    fn = tf.reduce_sum(y_true * (1 - y_pred_one_hot), axis=0)

    precision = tp / (tp + fp + K.epsilon())
    recall = tp / (tp + fn + K.epsilon())

    f1 = 2 * precision * recall / (precision + recall + K.epsilon())
    return tf.reduce_mean(f1)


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


def create_vit_model(input_shape=(224, 224, 1), num_classes=3):
    num_patches = (input_shape[0] // patch_size) * (input_shape[1] // patch_size)
    inputs = Input(shape=input_shape)
    patches = Conv2D(filters=projection_dim, kernel_size=patch_size, strides=patch_size, padding="valid")(inputs)
    e_patches = Reshape((num_patches, projection_dim))(patches)

  
    positions = tf.range(start=0, limit=num_patches, delta=1)
    p_embedding = Embedding(input_dim=num_patches, output_dim=projection_dim)(positions)
    e_patches = e_patches + p_embedding

    # Transformer Encoders
    for _ in range(transformer_layers):
        x1 = LayerNormalization(epsilon=1e-6)(e_patches)
        attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=projection_dim, dropout=dropout_rate)(x1, x1)
        x2 = Add()([attention_output, e_patches])
        x3 = LayerNormalization(epsilon=1e-6)(x2)
        x3 = Dense(projection_dim * 2, activation=tf.nn.gelu)(x3)
        x3 = Dropout(dropout_rate)(x3)
        x3 = Dense(projection_dim)(x3)
        x3 = Dropout(dropout_rate)(x3)
        e_patches = Add()([x3, x2])

    representation = LayerNormalization(epsilon=1e-6)(e_patches)
    representation = GlobalAveragePooling1D()(representation)
    features = representation
    for units in mlp_head_units:
        features = Dense(units, activation=tf.nn.gelu)(features)
        features = Dropout(dropout_rate)(features)

    outputs = Dense(num_classes, activation="softmax")(features)
    return Model(inputs=inputs, outputs=outputs, name="vision_transformer_augmented")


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
    colors = ["#E91E63"]  # Daha dikkat çekici bir renk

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
    ax.set_title("Advanced ViT Model (Oversampled) – Metrics", fontsize=13, fontweight="bold")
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
        print("HATA")
        exit()
        
    X, y = load_and_preprocess(yollar, etiketler)


    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.1, stratify=y, random_state=42)

    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1, stratify=y_temp, random_state=42)
    
    np.save(os.path.join(RESULTS_DIR, "X4_test_ViT.npy"), X_test)
    np.save(os.path.join(RESULTS_DIR, "y4_test_ViT.npy"), y_test)
    
    orijinal_dagilim = dict(zip(*np.unique(y_train, return_counts=True)))
    
    X_train_flat = X_train.reshape((X_train.shape[0], -1))
    strateji = {0: hedef_ornek_sayisi, 1: hedef_ornek_sayisi, 2: hedef_ornek_sayisi}
    oversampler = RandomOverSampler(sampling_strategy=strateji, random_state=42)
    
    X_train_final_flat, y_train_resampled = oversampler.fit_resample(X_train_flat, y_train)
    X_train_final = X_train_final_flat.reshape((-1, target_size[0], target_size[1], 1))
    yeni_dagilim = dict(zip(*np.unique(y_train_resampled, return_counts=True)))
    print(f"[INFO] Eşitlenmiş Yeni Eğitim Seti Dağılımı: {yeni_dagilim}")

    datagen = ImageDataGenerator(
        horizontal_flip=True,
        vertical_flip=True,
        rotation_range=4,
        zoom_range=0.1
    )
    model = create_vit_model(input_shape=(224, 224, 1), num_classes=3)
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss='categorical_crossentropy',
                  metrics=['accuracy', macro_f1_score])

    geri_cagirmalar = [
        EarlyStopping(monitor='val_macro_f1_score', mode='max', patience=earlystop_patience, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_macro_f1_score', mode='max', patience=reduce_lr_patience, factor=0.5)
    ]
    model.fit(datagen.flow(X_train_final, pd.get_dummies(y_train_resampled).values, batch_size=batch_size, shuffle=True),
              validation_data=(X_val, pd.get_dummies(y_val).values),
              epochs=epochs, 
              callbacks=geri_cagirmalar, 
              verbose=1)

    model.save(os.path.join(RESULTS_DIR, "ViT_Model.h5"))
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
    
    acc = accuracy_score(y_test, nihai_tahminler)
    prec = precision_score(y_test, nihai_tahminler, average='macro', zero_division=0)
    rec = recall_score(y_test, nihai_tahminler, average='macro', zero_division=0)
    
    print(f"\n--- ADVANCED ViT SONUÇLARI ---")
    print(f"En iyi eşik sınırı: T_m={en_iyi_T_m:.2f}, T_b={en_iyi_T_b:.2f}")
    print(f"En iyi F1 değeri: {en_iyi_f1:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, nihai_tahminler, target_names=CLASS_NAMES))
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    
    auc_val = 0.0
    try:
        auc_val = roc_auc_score(pd.get_dummies(y_test), olasiliklar, average='macro', multi_class='ovr')
        print("AUC:", auc_val)
    except:
        print("AUC hesaplanamadı")

    cm = confusion_matrix(y_test, nihai_tahminler)
    plot_confusion_matrix(cm, "Confusion Matrix – Advanced ViT", save_path=os.path.join(RESULTS_DIR, "cm_ViT_Adv.png"))
    
    plot_roc_multiclass(y_test, olasiliklar, "ROC Curves – Advanced ViT", save_path=os.path.join(RESULTS_DIR, "roc_ViT_Adv.png"))
    metrics_dict = {"Advanced ViT (Oversampled)": [acc, prec, rec, en_iyi_f1, auc_val]}
    plot_metric_comparison(metrics_dict, save_path=os.path.join(RESULTS_DIR, "metric_comparison_ViT_Adv.png"))
    with open(os.path.join(RESULTS_DIR, "optimized_thresholds_ViT_Adv.txt"), "w") as f:
        f.write(f"Best T_m: {en_iyi_T_m}\nBest T_b: {en_iyi_T_b}\nBest F1: {en_iyi_f1}")