from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.config import settings
from app.models.paper import Base
from app.models.user import Student
from app.models.authorized_user import AuthorizedUser
from app.models.citation import UserCitation  # Import to register with Base
from app.models.bookmark import UserBookmark
from app.models.activity_log import ActivityLog  # Ensure activity_logs table is created by init_db()

engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    Base.metadata.create_all(bind=engine)
