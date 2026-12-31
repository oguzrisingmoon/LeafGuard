"""
LeafGuard - Görüntü İşleme ve Öznitelik Çıkarım Modülü
YZM309 (Görüntü İşleme) & YZM303 (Makine Öğrenmesi) Ortak Projesi
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def preprocess_and_segment(img_bgr, size=(256, 256)):
    """
    Görüntüyü yeniden boyutlandırır, HSV renk uzayında yaprağı
    arka plandan ayırır ve morfolojik temizlik uygular.

    Returns:
        resized_bgr: 256x256 boyutlandırılmış BGR görüntü
        segmented_bgr: Arka planı temizlenmiş yaprak görüntüsü
        mask: Yaprak ikili maskesi (0 veya 255)
        lesion_mask: Sarımsı/kahverengi hastalıklı bölge maskesi
    """
    resized_bgr = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)

    # Yaprak renk aralığı (yeşil + sarı/kahverengi hasta bölgeler)
    lower_leaf = np.array([10, 30, 25])
    upper_leaf = np.array([95, 255, 255])
    mask = cv2.inRange(hsv, lower_leaf, upper_leaf)

    # Gürültü temizleme (morfolojik açma + kapama)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Eğer maske neredeyse boşsa (ör. farklı arka plan), Otsu yedek yöntem
    if cv2.countNonZero(mask) < 0.05 * size[0] * size[1]:
        gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    segmented_bgr = cv2.bitwise_and(resized_bgr, resized_bgr, mask=mask)

    # Lezyon (kahverengi/sarı leke) maskesi - görselleştirme için
    lower_lesion = np.array([5, 45, 25])
    upper_lesion = np.array([32, 255, 235])
    lesion_raw = cv2.inRange(hsv, lower_lesion, upper_lesion)
    lesion_mask = cv2.bitwise_and(lesion_raw, mask)

    return resized_bgr, segmented_bgr, mask, lesion_mask


def extract_features(img_bgr, size=(256, 256)):
    """
    Segmentasyon sonrası renk histogramı + GLCM doku özellikleri +
    Hu momentleri + lezyon oranından oluşan sabit uzunluklu vektör döner.
    """
    resized_bgr, segmented_bgr, mask, lesion_mask = preprocess_and_segment(img_bgr, size)
    hsv = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2HSV)

    # 1) Renk Histogramı (H, S, V kanallarından 8'er bin = 24 öznitelik)
    hist_features = []
    for ch, max_val in [(0, 180), (1, 256), (2, 256)]:
        hist = cv2.calcHist([hsv], [ch], mask, [8], [0, max_val])
        cv2.normalize(hist, hist)
        hist_features.extend(hist.flatten())

    # 2) GLCM Doku Özellikleri (Haralick, 1973) - 4 özellik x 2 açı ortalaması
    gray = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2GRAY)
    gray_q = (gray // 8).astype(np.uint8)  # 32 gri seviye -> hızlı ve kararlı
    glcm = graycomatrix(
        gray_q,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2],
        levels=32,
        symmetric=True,
        normed=True,
    )
    texture_features = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        texture_features.append(float(graycoprops(glcm, prop).mean()))

    # 3) Hu Momentleri (7 şekil özniteliği, log dönüşümlü)
    moments = cv2.moments(mask)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = [-np.sign(h) * np.log10(abs(h) + 1e-12) for h in hu]

    # 4) Lezyon Alan Oranı (1 öznitelik)
    leaf_area = max(cv2.countNonZero(mask), 1)
    lesion_ratio = float(cv2.countNonZero(lesion_mask)) / float(leaf_area)

    features = np.array(
        hist_features + texture_features + hu_log + [lesion_ratio],
        dtype=np.float32,
    )
    return features
