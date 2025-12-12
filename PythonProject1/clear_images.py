# clear_images.py

from db import SessionLocal
from models import ImageRecord


def clear_images_table():
    session = SessionLocal()

    try:
        deleted = session.query(ImageRecord).delete()
        session.commit()
        print(f"🗑️ تم حذف {deleted} سجل من جدول images.")
    except Exception as e:
        session.rollback()
        print(f"❌ خطأ أثناء الحذف: {e}")
    finally:
        session.close()


if __name__ == "__main__":
    clear_images_table()
