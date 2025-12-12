# main.py

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from ai_service import build_index_from_database, search_similar_from_db


def show_images(query_path: str, results):
    """
    يعرض صورة الكويري وصور النتائج في نافذة واحدة.
    """
    k = len(results)
    cols = k
    rows = 2

    fig = plt.figure(figsize=(4 * cols, 6))

    # --- 1) صورة الكويري ---
    query_img = Image.open(query_path)
    ax = fig.add_subplot(rows, cols, 1)
    ax.imshow(query_img)
    ax.set_title("Query Image")
    ax.axis("off")

    # --- 2) صور النتائج ---
    for i, (rec, score) in enumerate(results, start=1):
        img_path = rec["image_path"]
        img = Image.open(img_path)

        ax = fig.add_subplot(rows, cols, cols + i)
        ax.imshow(img)
        ax.set_title(f"ID {rec['image_id']}\nscore={score:.2f}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def main():
    # 1) نبني الـ index من الداتا بيس
    index, records = build_index_from_database()

    # 2) حدد صورة الكويري اللي تبي تختبرها
    query_path = r"C:\Users\iibra\Desktop\H\IMG-20251211-WA0058.jpg"
    qpath = Path(query_path)

    if not qpath.exists():
        print(f"❌ صورة الكويري غير موجودة: {qpath}")
        return

    # 3) عدد النتائج
    k = 5

    # 4) نبحث عن أقرب k سيارات
    # color_threshold يتحكم بصرامة فلترة اللون:
    #  - قلله = فلترة أقوى (ألوان أقرب)
    #  - زوده = فلترة أضعف
    results = search_similar_from_db(
        str(qpath),
        index,
        records,
        k=k,
        color_threshold=0.25,
    )

    # 5) طباعة النتائج + حساب Precision@k (نعتبر الصحيح = نفس مسار الكويري فقط)
    print(f"\n🔍 أقرب {k} سيارات للصورة:")
    print(f"📂 Query: {qpath}")
    print("-" * 70)

    correct = 0

    for rank, (rec, score) in enumerate(results, start=1):
        img_id = rec["image_id"]
        img_path = rec["image_path"]
        time = rec["timestamp"]
        loc = rec["location_name"] or "-"

        is_correct = (Path(img_path).resolve() == qpath.resolve())
        if is_correct:
            correct += 1

        print(f"[{rank}] img_id={img_id} | score={score:.3f}")
        print(f"     🕒 time: {time}")
        print(f"     📍 loc : {loc}")
        print(f"     📂 path: {img_path}")
        print(f"     ✅ correct? {'YES' if is_correct else 'NO'}")
        print("-" * 70)

    print(f"\n🎯 Correct matches in Top-{k}: {correct}/{k}")
    print(f"Precision@{k} = {correct / k:.2f}")

    # 6) عرض الصور
    show_images(str(qpath), results)


if __name__ == "__main__":
    main()
