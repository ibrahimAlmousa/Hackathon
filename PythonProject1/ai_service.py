# ai_service.py

from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
from PIL import Image

import torch
import faiss
from ultralytics import YOLO
import open_clip

from db import SessionLocal
from models import ImageRecord

############################################################
# 1) إعداد الموديلات (YOLO + CLIP)
############################################################

device = "cuda" if torch.cuda.is_available() else "cpu"

print("🚗 Loading YOLOv8n for car detection...")
yolo_model = YOLO("yolov8n.pt")
print("✅ YOLO loaded.")

print("🧠 Loading CLIP model (ViT-B-32, laion400m_e32)... قد يأخذ وقتاً في أول تشغيل.")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion400m_e32"
)
clip_model = clip_model.to(device).eval()
print("✅ CLIP loaded and ready.")

# نخزن مصفوفة الـ embeddings لاستخدامها مع الفلترة
EMB_MATRIX: Optional[np.ndarray] = None


############################################################
# 2) Utils — قص السيارة + embedding + لون HSV
############################################################

def get_best_car_crop(img: Image.Image) -> Optional[Image.Image]:
    """
    يستخدم YOLO لإيجاد أفضل (أعلى ثقة) سيارة في الصورة
    ويرجع crop للصورة، أو None لو ما لقى سيارة.
    """
    results = yolo_model(img)

    if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    boxes = results[0].boxes
    best_box = None
    best_conf = -1.0

    for b in boxes:
        cls_id = int(b.cls)
        cls_name = results[0].names[cls_id]

        if cls_name != "car":
            continue

        conf = float(b.conf)
        if conf > best_conf:
            best_conf = conf
            best_box = b

    if best_box is None:
        return None

    x1, y1, x2, y2 = best_box.xyxy[0].tolist()
    return img.crop((x1, y1, x2, y2))


def get_embedding_from_pil(img: Image.Image) -> np.ndarray:
    """
    يحّول صورة (PIL) إلى embedding باستخدام CLIP (مطبع L2).
    """
    img_t = clip_preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = clip_model.encode_image(img_t)  # (1, D)

    # L2 normalize → نستخدم Inner Product كـ cosine similarity
    feat = feat / feat.norm(dim=-1, keepdim=True)
    emb = feat.cpu().numpy().astype("float32")[0]  # (D,)

    return emb


def get_avg_hsv(img: Image.Image) -> Tuple[float, float, float]:
    """
    يرجع متوسط اللون في فضاء HSV:
      H, S, V كنسب من 0 إلى 1.
    هذا أفضل لتحديد لون السيارة (أحمر/أسود/أزرق...).
    """
    small = img.resize((32, 32)).convert("HSV")
    arr = np.array(small, dtype=np.float32) / 255.0  # [0,1]
    mean = arr.mean(axis=(0, 1))  # (H,S,V)
    h, s, v = float(mean[0]), float(mean[1]), float(mean[2])
    return h, s, v


def hsv_distance(c1: Tuple[float, float, float],
                 c2: Tuple[float, float, float]) -> float:
    """
    مسافة بين لونين في HSV:
      - H (درجة اللون) دائري → نستخدم أصغر فرق (0..1)
      - S أقل وزن شوي
      - V نهمله تقريباً (السيارة في الليل/النهار)
    """
    h1, s1, v1 = c1
    h2, s2, v2 = c2

    # فرق hue دائري
    dh = abs(h1 - h2)
    dh = min(dh, 1.0 - dh)  # دائرة

    ds = abs(s1 - s2)

    # أوزان: hue أهم من saturation
    wh = 2.0
    ws = 0.7

    dist = np.sqrt((wh * dh) ** 2 + (ws * ds) ** 2)
    return float(dist)


############################################################
# 3) بناء FAISS index من الداتا بيس
############################################################

def build_index_from_database() -> Tuple[faiss.IndexFlatIP, List[dict]]:
    """
    يقرأ كل الصور من جدول ImageRecord في الداتا بيس،
    يطلع أفضل car-crop لكل صورة، يحسب embedding واحد لكل صورة،
    ويبني FAISS index باستخدام Inner Product (تقريبًا cosine).
    يخزّن أيضاً:
      - avg_hsv لكل سيارة
      - مصفوفة embeddings في EMB_MATRIX
    """
    global EMB_MATRIX

    session = SessionLocal()

    emb_list: List[np.ndarray] = []
    records: List[dict] = []

    try:
        print("🚀 بدء بناء الـ index من الداتا بيس...")
        images = session.query(ImageRecord).all()
        print(f"📸 عدد الصور في الداتا بيس: {len(images)}")

        for img_rec in images:
            img_path = img_rec.file_path

            if not Path(img_path).exists():
                print(f"⚠️ الملف غير موجود: {img_path}")
                continue

            img = Image.open(img_path).convert("RGB")

            car_crop = get_best_car_crop(img)
            if car_crop is None:
                continue

            avg_hsv = get_avg_hsv(car_crop)
            emb = get_embedding_from_pil(car_crop)

            emb_list.append(emb)

            records.append({
                "image_id": img_rec.id,
                "image_path": img_rec.file_path,
                "timestamp": img_rec.captured_at.strftime("%Y-%m-%d %H:%M:%S")
                if img_rec.captured_at else None,
                "location_name": img_rec.location_name,
                "avg_hsv": avg_hsv,
            })

        if not emb_list:
            raise RuntimeError("❌ لم يتم استخراج أي embeddings — تأكد من الصور/السيارات.")

        embeddings = np.vstack(emb_list).astype("float32")
        EMB_MATRIX = embeddings  # نحفظها لاستخدامها لاحقاً

        d = embeddings.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)

        print("✅ تم بناء الـ FAISS index بنجاح (CLIP + YOLO + Cosine + HSV)")
        print("📌 عدد embeddings:", len(records))

        return index, records

    finally:
        session.close()


############################################################
# 4) البحث بصورة Query مع فلترة باللون (HSV)
############################################################

def search_similar_from_db(
    query_image_path: str,
    index,
    records: List[dict],
    k: int = 5,
    color_threshold: float = 0.25,
):
    """
    يأخذ مسار صورة Query،
    يقص أفضل سيارة، يحسب embedding + متوسط HSV،
    ثم:
      1) يفلتر السيارات في الداتا بيس حسب فرق اللون HSV (color_threshold)
      2) يبني index فرعي على السيارات القريبة لونياً
      3) يرجع أعلى k نتائج تشابه (score أعلى = أقرب)
    """

    global EMB_MATRIX

    if not Path(query_image_path).exists():
        raise FileNotFoundError(f"Query image not found: {query_image_path}")

    if EMB_MATRIX is None:
        raise RuntimeError("EMB_MATRIX is empty. تأكد أنك ناديت build_index_from_database أولاً.")

    img = Image.open(query_image_path).convert("RGB")

    car_crop = get_best_car_crop(img)
    if car_crop is None:
        raise RuntimeError("لم يتم العثور على سيارة في صورة الكويري.")

    q_hsv = get_avg_hsv(car_crop)
    q_emb = get_embedding_from_pil(car_crop).astype("float32")
    q_emb = np.expand_dims(q_emb, axis=0)

    # 1) فلترة باللون HSV
    filtered_embeddings = []
    filtered_records = []

    for i, rec in enumerate(records):
        dist_col = hsv_distance(q_hsv, rec["avg_hsv"])
        if dist_col <= color_threshold:
            filtered_embeddings.append(EMB_MATRIX[i])
            filtered_records.append(rec)

    if not filtered_embeddings:
        print("⚠️ ما لقيت سيارات قريبة في اللون (HSV)، راح أستخدم كل السيارات بدون فلترة.")
        D, I = index.search(q_emb, k)
        results = []
        for score, idx in zip(D[0], I[0]):
            results.append((records[idx], float(score)))
        return results

    filtered_embeddings = np.vstack(filtered_embeddings).astype("float32")
    d = filtered_embeddings.shape[1]
    sub_index = faiss.IndexFlatIP(d)
    sub_index.add(filtered_embeddings)

    D, I = sub_index.search(q_emb, k)

    results = []
    for score, idx in zip(D[0], I[0]):
        rec = filtered_records[idx]
        results.append((rec, float(score)))

    return results
