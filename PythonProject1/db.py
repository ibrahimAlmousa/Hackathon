from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from models import Base

# SQLite database file — راح يطلع ملف اسمه images.db في نفس مجلد المشروع
DATABASE_URL = "sqlite:///./images.db"

# المحرك اللي يتعامل مع الداتا بيس
engine = create_engine(
    DATABASE_URL,
    echo=True,   # يخلي SQL تظهر في التيرمنال (للمتابعة فقط)
    future=True
)

# هذا اللي نستخدمه عشان نسوي جلسة (Session) مع الداتا بيس
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    future=True
)


def init_db():
    """إنشاء الجداول في الداتا بيس إذا ما كانت موجودة."""
    Base.metadata.create_all(bind=engine)
