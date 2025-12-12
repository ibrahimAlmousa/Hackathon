from datetime import datetime
from pathlib import Path

from PIL import Image
import imagehash

from db import SessionLocal
from models import ImageRecord


def calculate_image_hash(image_path: str) -> str:
    """
    يحسب perceptual hash للصورة باستخدام imagehash.
    نستخدمه لاحقاً للمقارنة بين الصور.
    """
    img = Image.open(image_path)
    img_hash = imagehash.phash(img)
    return str(img_hash)


def add_image_to_db(
    file_path: str,
    captured_at: datetime,
    latitude: float | None = None,
    longitude: float | None = None,
    location_name: str | None = None,
):
    """
    تضيف صورة جديدة إلى الداتا بيس مع البيانات (وقت، موقع، hash).
    """
    session = SessionLocal()

    try:
        path_obj = Path(file_path)

        if not path_obj.exists():
            raise FileNotFoundError(f"Image not found: {file_path}")

        file_name = path_obj.name
        img_hash = calculate_image_hash(file_path)

        image_record = ImageRecord(
            file_name=file_name,
            file_path=str(path_obj),
            captured_at=captured_at,
            latitude=latitude,
            longitude=longitude,
            location_name=location_name,
            image_hash=img_hash,
        )

        session.add(image_record)
        session.commit()
        session.refresh(image_record)

        print(f"✅ Image saved with ID: {image_record.id}")
        return image_record

    except Exception as e:
        session.rollback()
        print(f"❌ Error while saving image: {e}")
        raise
    finally:
        session.close()

def get_all_images():
    session = SessionLocal()
    try:
        images = session.query(ImageRecord).all()
        return images
    finally:
        session.close()
