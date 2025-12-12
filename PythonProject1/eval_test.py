# eval_test.py

from pathlib import Path
from ai_service import build_index_from_database, search_similar_from_db


def evaluate_query(query_path: str, k: int = 5):
    index, records = build_index_from_database()

    qpath = Path(query_path)
    if not qpath.exists():
        print(f"❌ صورة الكويري غير موجودة: {qpath}")
        return

    results = search_similar_from_db(str(qpath), index, records, k=k)

    print(f"\n🔍 نتائج البحث لأقرب {k} سيارات للصورة:")
    print(f"📂 Query: {qpath}")
    print("-" * 70)

    correct = 0

    for rank, (rec, score) in enumerate(results, start=1):
        img_id = rec["image_id"]
        img_path = Path(rec["image_path"])
        timestamp = rec["timestamp"]
        loc = rec["location_name"] or "-"

        # صحيح إذا هي نفس صورة الكويري (بدايةً)
        is_correct = (img_path.resolve() == qpath.resolve())
        if is_correct:
            correct += 1

        print(f"[{rank}] img_id={img_id} | score={score:.3f}")
        print(f"     🕒 time: {timestamp}")
        print(f"     📍 loc : {loc}")
        print(f"     📂 path: {img_path}")
        print(f"     ✅ correct? {'YES' if is_correct else 'NO'}")
        print("-" * 70)

    print(f"\n🎯 Correct matches in Top-{k}: {correct}/{k}")
    print(f"Precision@{k} = {correct / k:.2f}")


if __name__ == "__main__":
    query_path = r"C:\Users\iibra\Desktop\H\IMG-20251211-WA0030.jpg"
    k = 5
    evaluate_query(query_path, k=k)
