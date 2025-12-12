from datetime import datetime
from sqlalchemy import Column, Integer, String, DateTime, Float
from sqlalchemy.orm import declarative_base

# هذا الأساس اللي نعرّف عليه الجداول
Base = declarative_base()


class ImageRecord(Base):
    __tablename__ = "images"  # اسم الجدول في الداتا بيس

    id = Column(Integer, primary_key=True, autoincrement=True)

    file_name = Column(String(255), nullable=False)   # اسم الصورة
    file_path = Column(String(500), nullable=False)   # مسار الصورة في جهازك

    captured_at = Column(DateTime, nullable=False, default=datetime.utcnow)  # وقت التقاط الصورة

    latitude = Column(Float, nullable=True)           # خط العرض (اختياري)
    longitude = Column(Float, nullable=True)          # خط الطول (اختياري)
    location_name = Column(String(255), nullable=True)     # اسم المكان (اختياري)


    image_hash = Column(String(64), nullable=True)    # قيمة hash للصورة (نستخدمها لاحقاً للمقارنة)

    def __repr__(self):
        return f"<ImageRecord(id={self.id}, file_name='{self.file_name}')>"
