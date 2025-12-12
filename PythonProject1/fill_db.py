from datetime import datetime

from db import init_db
from image_service import add_image_to_db


def add_images_loop():
    # إنشاء الجداول لو مو موجودة
    init_db()

    print("🚀 تعبئة قاعدة البيانات بالصور")
    print("--------------------------------")

    while True:
        # 1) مسار الصورة
        image_path = input("\n🖼 اكتب مسار الصورة: ").strip()

        # 2) الوقت
        print("⏰ اكتب التاريخ والوقت بصيغة: YYYY-MM-DD HH:MM")
        print("   مثال: 2025-12-11 15:23")
        datetime_str = input("> ").strip()

        try:
            captured_time = datetime.strptime(datetime_str, "%Y-%m-%d %H:%M")
        except ValueError:
            print("❌ الصيغة غير صحيحة، جرّب تكتبها زي المثال بالضبط.")
            continue

        # 3) اسم المكان (اختياري)
        location_name = input("📍 اسم المكان (أو Enter للتخطي): ").strip()
        if location_name == "":
            location_name = None

        # 4) الإحداثيات (اختيارية)
        lat_str = input("🌍 خط العرض (أو Enter للتخطي): ").strip()
        lon_str = input("🌍 خط الطول (أو Enter للتخطي): ").strip()

        latitude = float(lat_str) if lat_str != "" else None
        longitude = float(lon_str) if lon_str != "" else None

        # 5) حفظ في الداتا بيس
        try:
            add_image_to_db(
                file_path=image_path,
                captured_at=captured_time,
                latitude=latitude,
                longitude=longitude,
                location_name=location_name,
            )
        except Exception as e:
            print(f"❌ صار خطأ أثناء الحفظ: {e}")

        again = input("\n👉 تبي تضيف صورة ثانية؟ (y/n): ").strip().lower()
        if again != "y":
            print("👋 تم إنهاء تعبئة الداتا بيس.")
            break


if __name__ == "__main__":
    add_images_loop()
