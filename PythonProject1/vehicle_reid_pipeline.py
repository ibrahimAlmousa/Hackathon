from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
from ultralytics import YOLO
import open_clip
import faiss

# ✅ استيراد الداتا بيس
from db import SessionLocal, init_db
from models import ImageRecord


# ==============================
# 1) تحميل النماذج (YOLO + CLIP)
# ==============================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🧠 Using device: {device}")

print("🚗 Loading YOLOv8n for car detection...")
yolo_model = YOLO("yolov8n.pt")   # أول تشغيل بيحمّل الوزن
print("✅ YOLO loaded.")

print("🧠 Loading CLIP model (ViT-B-32, laion400m_e32)... قد يأخذ وقتاً في أول مرة.")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion400m_e32"
)
clip_model = clip_model.to(device).eval()
print("✅ CLIP loaded and ready.")


# ==============================
# 2) دوال مساعدة (YOLO + HSV + CLIP)
# ==============================

def crop_best_car(img: Image.Image) -> Image.Image:
    """يستخدم YOLO لإيجاد أفضل (أعلى ثقة) سيارة في الصورة.
    لو ما لقى سيارة، يرجّع الصورة كاملة.
    """
    results = yolo_model(img)

    if len(results) == 0 or results[0].boxes is None or len(results[0].boxes) == 0:
        return img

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
        return img

    x1, y1, x2, y2 = best_box.xyxy[0].tolist()
    return img.crop((x1, y1, x2, y2))


def get_clip_embedding(img: Image.Image) -> np.ndarray:
    """يحوّل صورة (PIL) إلى embedding باستخدام CLIP (مطبع L2)."""
    img_t = clip_preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = clip_model.encode_image(img_t)  # (1, D)

    feat = feat / feat.norm(dim=-1, keepdim=True)
    emb = feat.cpu().numpy().astype("float32")[0]
    return emb


def get_avg_hsv(img: Image.Image) -> Tuple[float, float, float]:
    """يرجع متوسط اللون في فضاء HSV كقيم من 0 إلى 1."""
    small = img.resize((32, 32)).convert("HSV")
    arr = np.array(small, dtype=np.float32) / 255.0
    mean = arr.mean(axis=(0, 1))  # (H, S, V)
    h, s, v = float(mean[0]), float(mean[1]), float(mean[2])
    return h, s, v


def hue_distance(h1: float, h2: float) -> float:
    """مسافة دائرية بين Hue1 و Hue2 في [0..1]."""
    dh = abs(h1 - h2)
    return float(min(dh, 1.0 - dh))


# ==============================
# 3) بناء FAISS index من الداتا بيس
# ==============================

def build_index_from_database() -> Tuple[faiss.IndexFlatIP, List[Dict], np.ndarray]:
    """
    يقرأ كل الصور من جدول ImageRecord في الداتا بيس،
    يطلع embedding + لون HSV لكل صورة (car crop)،
    ويبني FAISS index باستخدام Inner Product (مع التطبيع = cosine).

    يرجّع:
      - index     : كائن FAISS جاهز للبحث
      - records   : قائمة قواميس: {image_id, path, hsv, location_name, lat, lon, captured_at}
      - emb_matrix: مصفوفة embeddings (N, D)
    """
    init_db()  # يتأكد أن الجداول موجودة
    session = SessionLocal()

    emb_list: List[np.ndarray] = []
    records: List[Dict] = []

    try:
        images: List[ImageRecord] = session.query(ImageRecord).all()
        if not images:
            raise RuntimeError("❌ جدول images فارغ، تأكد إنك عبّيت الداتا بيس.")

        print(f"📸 عدد السجلات في الداتا بيس: {len(images)}")

        for i, img_rec in enumerate(images, start=1):
            img_path = Path(img_rec.file_path)

            if not img_path.exists():
                print(f"⚠️ الملف غير موجود على القرص: {img_path}")
                continue

            try:
                img = Image.open(img_path).convert("RGB")
                car_img = crop_best_car(img)

                hsv = get_avg_hsv(car_img)
                emb = get_clip_embedding(car_img)

                emb_list.append(emb)
                records.append({
                    "image_id": img_rec.id,
                    "path": img_path,
                    "hsv": hsv,
                    "location_name": img_rec.location_name,
                    "latitude": img_rec.latitude,
                    "longitude": img_rec.longitude,
                    "captured_at": img_rec.captured_at,
                })
            except Exception as e:
                print(f"⚠️ خطأ مع الصورة ID={img_rec.id}, path={img_path}: {e}")
                continue

            if i % 10 == 0:
                print(f"  ✅ تم استخراج الميزات لـ {i} صورة...")

        if not emb_list:
            raise RuntimeError("❌ لم يتم استخراج أي embedding من أي صورة صالحة.")

        emb_matrix = np.vstack(emb_list).astype("float32")
        d = emb_matrix.shape[1]

        index = faiss.IndexFlatIP(d)
        index.add(emb_matrix)

        print("✅ تم بناء الـ FAISS index من الداتا بيس.")
        print(f"📌 عدد embeddings: {emb_matrix.shape[0]}")
        return index, records, emb_matrix

    finally:
        session.close()


# ==============================
# 4) البحث بصورة Query مع فلترة باللون
# ==============================

def search_similar(
    query_image_path: str,
    index: faiss.IndexFlatIP,
    records: List[Dict],
    emb_matrix: np.ndarray,
    k: int = 5,
    hue_threshold: float = 0.12,
) -> List[Tuple[Dict, float]]:
    """
    يبحث عن أقرب k صور للكويري، مع فلترة مبدئية حسب Hue:

      1) يحسب قصّة السيارة + embedding + HSV للكويري
      2) يفلتر الصور حسب فرق Hue (نفس اللون تقريباً)
      3) يبني index فرعي على الصور المفلترة
      4) يرجع أعلى k نتائج تشابه

    النتيجة: list من (record_dict, score)
    """

    q_img = Image.open(query_image_path).convert("RGB")
    q_car = crop_best_car(q_img)

    q_h, q_s, q_v = get_avg_hsv(q_car)
    q_emb = get_clip_embedding(q_car).astype("float32")
    q_emb = np.expand_dims(q_emb, axis=0)

    # فلترة بالـ Hue أولاً
    filtered_indices = []
    for i, rec in enumerate(records):
        h, s, v = rec["hsv"]
        if hue_distance(q_h, h) <= hue_threshold:
            filtered_indices.append(i)

    # لو ما فيه أحد قريب في اللون → نستخدم كل الصور
    if not filtered_indices:
        print("⚠️ ما لقيت سيارات قريبة جداً في اللون، راح أبحث في كل الصور.")
        scores, idxs = index.search(q_emb, k)
        results: List[Tuple[Dict, float]] = []
        for score, idx in zip(scores[0], idxs[0]):
            results.append((records[idx], float(score)))
        return results

    # نبني index فرعي على الصور المفلترة
    sub_embs = emb_matrix[filtered_indices]
    d = sub_embs.shape[1]
    sub_index = faiss.IndexFlatIP(d)
    sub_index.add(sub_embs)

    scores, idxs = sub_index.search(q_emb, k)

    results: List[Tuple[Dict, float]] = []
    for score, local_idx in zip(scores[0], idxs[0]):
        global_idx = filtered_indices[local_idx]
        results.append((records[global_idx], float(score)))

    return results


# ==============================
# 5) عرض النتائج (صور فقط)
# ==============================

def show_results(query_image_path: str, results: List[Tuple[Dict, float]]):
    """يعرض صورة الكويري وأقرب النتائج جنبها."""
    query_img = Image.open(query_image_path).convert("RGB")

    n = len(results) + 1
    plt.figure(figsize=(4 * n, 4))

    # الكويري
    plt.subplot(1, n, 1)
    plt.imshow(query_img)
    plt.title("QUERY", fontsize=10)
    plt.axis("off")

    # النتائج
    for i, (rec, score) in enumerate(results, start=2):
        img_path = rec["path"]
        img = Image.open(img_path).convert("RGB")
        title = f"{img_path.name}\nscore={score:.2f}"
        plt.subplot(1, n, i)
        plt.imshow(img)
        plt.title(title, fontsize=9)
        plt.axis("off")

    plt.tight_layout()
    plt.show()




def compute_precision_k(results, correct_id, k):
    """
    يحسب Precision@K:
    correct_id = ID الصورة الصحيحة (الصورة اللي تقارن ضدها)
    results = قائمة النتائج الراجعة من search_similar
    """
    correct = 0
    for rec, score in results:
        if rec["image_id"] == correct_id:
            correct += 1
    return correct / k

# ==============================
# 6) main: مثال تشغيل
# ==============================



def main():
    # 1) بناء الـ index من الداتا بيس
    index, records, emb_matrix = build_index_from_database()

    # 2) صورة الكويري (تقدر تخليها من نفس الصور أو أي صورة مسارها على جهازك)
    query_path = r"C:\Users\iibra\Desktop\H\IMG-20251211-WA0038.jpg"

    # 3) بحث عن أقرب K
    k = 5
    results = search_similar(query_path, index, records, emb_matrix, k=k, hue_threshold=0.12)

    print("\n🔍 نتائج البحث لأقرب صور:")
    print(f"📂 Query: {query_path}")
    print("-" * 70)
    for i, (rec, score) in enumerate(results, start=1):
        print(
            f"[{i}] "
            f"id={rec['image_id']} | "
            f"path={rec['path']} | "
            f"score={score:.3f}\n"
            f"     🕒 time: {rec['captured_at']}\n"
            f"     📍 loc : {rec['location_name']} "
            f"(lat={rec['latitude']}, lon={rec['longitude']})"
        )
        print("-" * 70)

    # 4) عرض بصري للصور
    show_results(query_path, results)

    # # ID الصحيح للصورة (أنت تحدده لكل كويري)
    # correct_id = 7   # غيّر الرقم حسب الصورة الصحيحة
    #
    # precision = compute_precision_k(results, correct_id, k)
    # print(f"\n🎯 Correct Matches = {precision * k}/{k}")
    # print(f"📊 Precision@{k} = {precision * 100:.1f}%\n")

if __name__ == "__main__":
    main()
