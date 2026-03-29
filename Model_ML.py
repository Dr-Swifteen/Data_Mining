
import os
import re
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import cv2
import joblib
from sklearn.decomposition     import PCA
from sklearn.ensemble          import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree              import DecisionTreeClassifier
from sklearn.model_selection   import (StratifiedKFold, cross_validate,
                                       train_test_split)
from sklearn.metrics           import (accuracy_score, precision_score,
                                       recall_score, f1_score,
                                       classification_report,
                                       confusion_matrix,
                                       roc_auc_score, roc_curve,
                                       auc)
from sklearn.preprocessing     import label_binarize

TARGET_SIZE  = (64, 64)          
N_COMPONENTS = 120               
TEST_SIZE    = 0.15             
RANDOM_STATE = 42
CV_FOLDS     = 5                 
RESULTS_DIR  = "./results"       
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_NAMES  = ["normal", "benign", "cancer"]
LABEL_MAP    = {"normal": 0, "benign": 1, "cancer": 2}

def mammo_gorunumlerini_listele(kok_dizin):
    pattern = re.compile(
        r'^[A-Z]_\d+_\d+\.(LEFT|RIGHT)_(CC|MLO)\.jpg$', re.IGNORECASE
    )
    siniflar = ["benign", "cancer", "normal"]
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
def crop_breast_tissue(image):
    _, thresh = cv2.threshold(image, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image 
        
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    cropped_image = image[y:y+h, x:x+w]
    return cropped_image
def load_and_preprocess(paths, labels, target_size=TARGET_SIZE, method="minmax"):
    X, y = [], []
    
    for img_path, lbl in zip(paths, labels):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("yok.")
            continue
        img = cv2.resize(img, target_size)
        img = cv2.bilateralFilter(img, d=5, sigmaColor=50, sigmaSpace=50)
        img = np.where(img < 15, 0, img)
        img = img.astype(np.float32)
        if method == "minmax":
            img /= 255.0
        else:
            img = (img - img.mean()) / (img.std() + 1e-8)    
        X.append(img.flatten())       
        y.append(LABEL_MAP[lbl])
    return np.array(X), np.array(y)

def plot_class_distribution(y, title="Class Distribution", save_path=None):
    counts = [np.sum(y == i) for i in range(3)]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(CLASS_NAMES, counts,
                  color=["#4CAF50", "#FF9800", "#F44336"], edgecolor="black")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(cnt), ha="center", va="bottom", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Samples")
    ax.set_xlabel("Class")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved → {save_path}")
    plt.show()


def plot_pca_variance(pca, save_path=None):
    cumvar = np.cumsum(pca.explained_variance_ratio_) * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(cumvar) + 1), cumvar, color="#2196F3", linewidth=2)
    ax.axhline(y=95, color="red", linestyle="--", label="95 % threshold")
    ax.axvline(x=N_COMPONENTS, color="orange", linestyle="--",
               label=f"Selected: {N_COMPONENTS} components")
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("PCA – Explained Variance", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved → {save_path}")
    plt.show()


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
    """One-vs-Rest ROC curves for each class."""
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


def plot_cv_f1_scores(cv_f1_scores_dict, save_path=None):
    """Box-plot comparing cross-validated F1 scores of both models."""
    fig, ax = plt.subplots(figsize=(7, 5))
    data   = list(cv_f1_scores_dict.values())
    labels = list(cv_f1_scores_dict.keys())
    bp = ax.boxplot(data, patch_artist=True, notch=True,
                    boxprops=dict(facecolor="#90CAF9"),
                    medianprops=dict(color="red", linewidth=2))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Macro F1-Score (CV)")
    ax.set_title("Cross-Validation F1-Score Comparison", fontsize=13, fontweight="bold")
    ax.set_ylim([0, 1.05])
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved → {save_path}")
    plt.show()


def plot_metric_comparison(metrics_dict, save_path=None):
    """Grouped bar chart for all metrics across both models."""
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x = np.arange(len(metric_names))
    width = 0.35
    colors = ["#2196F3", "#FF5722"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (model_name, values) in enumerate(metrics_dict.items()):
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model_name,
                      color=colors[i], edgecolor="black", alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylim([0, 1.12])
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison – All Metrics", fontsize=13, fontweight="bold")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved → {save_path}")
    plt.show()


def evaluate_model(name, model, X_test, y_test, label="Test Set"):
    """Compute and print all required metrics; return dict."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_test, y_pred,    average="macro", zero_division=0)
    f1   = f1_score(y_test, y_pred,        average="macro", zero_division=0)
    auc_val = roc_auc_score(
        label_binarize(y_test, classes=[0, 1, 2]),
        y_proba, average="macro", multi_class="ovr"
    )

    return {
        "accuracy" : acc,
        "precision": prec,
        "recall"   : rec,
        "f1"       : f1,
        "roc_auc"  : auc_val,
        "y_pred"   : y_pred,
        "y_proba"  : y_proba,
    }


def main():
    ROOT_DIR=os.path.join(os.getcwd(), "Project1")
    paths, labels = mammo_gorunumlerini_listele(ROOT_DIR)
    if len(paths) == 0:
        raise RuntimeError(
            f"No images found under '{ROOT_DIR}'. "
            "Check ROOT_DIR and the file-naming pattern."
        )
    print(f"  Total images found : {len(paths)}")

    X, y = load_and_preprocess(paths, labels, target_size=TARGET_SIZE, method="minmax")

    plot_class_distribution(
        y,
        title="Class Distribution – Full Dataset",
        save_path=os.path.join(RESULTS_DIR, "class_distribution.png")
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    pca = PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca  = pca.transform(X_test)
    explained   = pca.explained_variance_ratio_.sum() * 100

    plot_pca_variance(
        pca,
        save_path=os.path.join(RESULTS_DIR, "pca_variance.png")
    )
    joblib.dump(pca, os.path.join(RESULTS_DIR, "pca.pkl"))

    ada_model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2),
        n_estimators=210,
        learning_rate=0.42,
        random_state=RANDOM_STATE
    )

    rf_model = RandomForestClassifier(
        n_estimators=330,
        max_depth=None,
        min_samples_split=5,
        class_weight="balanced",   # handles class imbalance
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    models = {
        "PCA + AdaBoost"       : ada_model,
        "PCA + Random Forest"  : rf_model,
    }

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    f1_hepsi = {}
    for name, model in models.items():
        cv_res = cross_validate(
            model, X_train_pca, y_train,
            cv=skf,
            scoring="f1_macro",
            return_train_score=True,
            n_jobs=-1
        )
        f1_hepsi[name] = cv_res["test_score"]
        mean_f1 = cv_res["test_score"].mean()
        std_f1  = cv_res["test_score"].std()
        print(f"  {name:<30}  CV F1 = {mean_f1:.4f} ± {std_f1:.4f}")

    plot_cv_f1_scores(
        f1_hepsi,
        save_path=os.path.join(RESULTS_DIR, "cv_f1_comparison.png")
    )

    metrics = {}

    for name, model in models.items():
        model.fit(X_train_pca, y_train)
        safe_name = name.replace(" ", "_").replace("+", "").replace("/", "")
        model_path = os.path.join(RESULTS_DIR, f"{safe_name}.pkl")
        joblib.dump(model, model_path)

        res = evaluate_model(name, model, X_test_pca, y_test)
        metrics[name] = [
            res["accuracy"], res["precision"],
            res["recall"],   res["f1"],
            res["roc_auc"]
        ]

        cm = confusion_matrix(y_test, res["y_pred"])
        plot_confusion_matrix(
            cm,
            title=f"Confusion Matrix – {name}",
            save_path=os.path.join(RESULTS_DIR,
                                   f"cm_{safe_name}.png")
        )

        plot_roc_multiclass(
            y_test, res["y_proba"],
            title=f"ROC Curves – {name}",
            save_path=os.path.join(RESULTS_DIR,
                                   f"roc_{safe_name}.png")
        )

    plot_metric_comparison(
        metrics,
        save_path=os.path.join(RESULTS_DIR, "metric_comparison.png")
    )

    rf_fitted = models["PCA + Random Forest"]
    importances = rf_fitted.feature_importances_
    indices = np.argsort(importances)[::-1][:20]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(20), importances[indices], color="#4CAF50", edgecolor="black")
    ax.set_xticks(range(20))
    ax.set_xticklabels([f"PC{indices[i]+1}" for i in range(20)], rotation=45)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Importance Score")
    ax.set_title("Random Forest – Top 20 PCA Component Importances",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    feat_path = os.path.join(RESULTS_DIR, "rf_feature_importance.png")
    plt.savefig(feat_path, dpi=150)
    print(f"\n  Feature importance chart saved → {feat_path}")
    plt.show()

  


# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()