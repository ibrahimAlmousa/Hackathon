from pathlib import Path
from datetime import datetime, timedelta

from db import init_db, SessionLocal
from models import ImageRecord


# =========================
# 1) إعداد مواقع وهمية في الرياض
# =========================
RIYADH_LOCATIONS = [
    {
        "name": "Riyadh - Downtown",
        "lat": 24.7136,
        "lon": 46.6753,
    },
    {
        "name": "Riyadh - Al Olaya",
        "lat": 24.6894,
        "lon": 46.7222,
    },
    {
        "name": "Riyadh - Al Malaz",
        "lat": 24.7410,
        "lon": 46.6539,
    },
    {
        "name": "Riyadh - An Nakheel",
        "lat": 24.7743,
        "lon": 46.7386,
    },
    {
        "name": "Riyadh - KSU Area",
        "lat": 24.7992,
        "lon": 46.6570,
    },
]


def bulk_fill_from_folder(images_dir: str):
    """
    يقرأ كل الصور من فولدر معيّن،
    ويضيفها إلى جدول ImageRecord ببيانات وهمية:
      - captured_at: يبدأ من وقت معيّن يزيد بالدقائق
      - latitude/longitude/location_name: من خمس نقاط في الرياض (بالدور)
    """
    init_db()  # يتأكد أن الجداول موجودة

    base_path = Path(images_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"المجلد غير موجود: {base_path}")

    # نجيب كل الصور بالامتدادات التالية
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    image_paths = []
    for ext in exts:
        image_paths.extend(base_path.rglob(f"*{ext}"))

    image_paths = sorted(image_paths)

    if not image_paths:
        print(f"❌ ما لقيت أي صور داخل: {base_path}")
        return

    print(f"📸 عدد الصور التي سيتم إضافتها للداتا بيس: {len(image_paths)}")

    session = SessionLocal()

    # نخلي وقت البداية ثابت (مثلاً اليوم الساعة 12:00)
    base_time = datetime(2025, 1, 1, 12, 0, 0)

    try:
        for i, img_path in enumerate(image_paths):
            loc = RIYADH_LOCATIONS[i % len(RIYADH_LOCATIONS)]

            captured_at = base_time + timedelta(minutes=i)

            record = ImageRecord(
                file_name=img_path.name,
                file_path=str(img_path),
                captured_at=captured_at,
                latitude=loc["lat"],
                longitude=loc["lon"],
                location_name=loc["name"],
                image_hash=None,  # تقدر تضيف هاش لاحقاً لو حبيت
            )

            session.add(record)

            if (i + 1) % 20 == 0:
                session.flush()
                print(f"✅ أُضيفت {i + 1} صورة حتى الآن...")

        session.commit()
        print(f"🎉 تم إضافة كل الصور بنجاح! العدد النهائي: {len(image_paths)}")

    except Exception as e:
        session.rollback()
        print(f"❌ صار خطأ أثناء الحفظ: {e}")
    finally:
        session.close()


def main():
    # عدّل هذا المسار إلى فولدر صورك
    images_dir = r"C:\Users\iibra\Desktop\H"

    bulk_fill_from_folder(images_dir)


if __name__ == "__main__":
    main()
