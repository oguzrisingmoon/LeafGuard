"""
LeafGuard - Model Eğitimi ve Karşılaştırmalı Değerlendirme Scripti
Kullanım:
    python train_model.py
Veri seti klasörü:
    data/
      ├── Sınıf_1/  (*.jpg, *.png)
      ├── Sınıf_2/
      └── Sınıf_3/
(Örn. PlantVillage'dan Patates: Early_blight, Late_blight, healthy)
"""
import os
import glob
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

from feature_extraction import extract_features, preprocess_and_segment

DATA_DIR = "data"
RESULTS_DIR = "results"
MODELS_DIR = "models"
MAX_PER_CLASS = 300  # Hızlı lisans deneyi için sınıf başına en fazla 300 görüntü


def load_dataset(data_dir=DATA_DIR, max_per_class=MAX_PER_CLASS):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"'{data_dir}' klasörü bulunamadı! PlantVillage alt kümesi klasörlerini "
            f"'{data_dir}/<sinif_adi>/*.jpg' yapısıyla yerleştirin."
        )
    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])
    if len(classes) < 2:
        raise ValueError("En az 2 sınıf klasörü gereklidir.")

    X, y = [], []
    for idx, cls_name in enumerate(classes):
        cls_path = os.path.join(data_dir, cls_name)
        paths = []
        for ext in ("*.jpg", "*.JPG", "*.jpeg", "*.png", "*.PNG"):
            paths.extend(glob.glob(os.path.join(cls_path, ext)))
        paths = sorted(paths)[:max_per_class]
        print(f"  [{idx}] {cls_name}: {len(paths)} görüntü okunuyor...")
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                continue
            X.append(extract_features(img))
            y.append(idx)

    return np.array(X), np.array(y), classes


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("1) Veri seti yükleniyor ve öznitelikler çıkarılıyor...")
    X, y, classes = load_dataset()
    print(f"   Toplam örnek: {len(X)} | Öznitelik boyutu: {X.shape[1]} | Sınıf: {len(classes)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "KNN (k=5, L2)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
        "Lojistik Reg.": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=42)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    scores = {}
    trained = {}
    best_name, best_acc = None, -1.0

    print("\n2) Modeller eğitiliyor ve değerlendiriliyor...")
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        elapsed = time.time() - t0
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        scores[name] = {"acc": acc, "f1": f1, "time": elapsed, "y_pred": y_pred}
        trained[name] = model
        print(f"   {name:15s} | Accuracy: %{acc*100:.2f} | F1: %{f1*100:.2f} | Süre: {elapsed:.2f} sn")
        if acc > best_acc:
            best_acc = acc
            best_name = name

    print(f"\nEn iyi model: {best_name} (%{best_acc*100:.2f})")
    print("\nSınıflandırma Raporu (En İyi Model):")
    print(classification_report(y_test, scores[best_name]["y_pred"], target_names=classes))

    # 3) Model karşılaştırma grafiği (Slayt 11 için)
    names = list(scores.keys())
    accs = [scores[n]["acc"] * 100 for n in names]
    colors = ["#4F7F72", "#4F7F72", "#4F7F72", "#D99426"]
    plt.figure(figsize=(8, 4.8))
    bars = plt.bar(names, accs, color=colors, width=0.58)
    for b, v in zip(bars, accs):
        plt.text(b.get_x() + b.get_width() / 2, v + 1.2, f"%{v:.1f}", ha="center", fontweight="bold")
    plt.ylim(0, 108)
    plt.ylabel("Doğruluk (Accuracy %)")
    plt.title("LeafGuard - Model Karşılaştırma Sonuçları")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=200)
    plt.close()

    # 4) Confusion Matrix (En iyi model)
    cm = confusion_matrix(y_test, scores[best_name]["y_pred"])
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGn", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Tahmin Edilen Sınıf")
    plt.ylabel("Gerçek Sınıf")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=200)
    plt.close()

    # 5) Tüm modelleri ve sınıf isimlerini kaydet (Streamlit uygulaması için)
    bundle = {
        "classes": classes,
        "best_model_name": best_name,
        "models": trained,
        "metrics": {n: {"acc": float(s["acc"]), "f1": float(s["f1"])} for n, s in scores.items()},
    }
    joblib.dump(bundle, os.path.join(MODELS_DIR, "leafguard_model.joblib"))
    print(f"\nKaydedildi: {MODELS_DIR}/leafguard_model.joblib")
    print(f"Grafikler kaydedildi: {RESULTS_DIR}/model_comparison.png, {RESULTS_DIR}/confusion_matrix.png")


if __name__ == "__main__":
    main()
