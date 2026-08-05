from pathlib import Path
import sys

from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "deployment/backend/src"))

from database.connection import SessionLocal
from database.models import Query, RetrievalResult, Feedback


def main():
    db = SessionLocal()

    try:
        db.query(Feedback).delete()
        db.query(RetrievalResult).delete()
        db.query(Query).delete()
        

        db.execute(text("ALTER SEQUENCE queries_id_seq RESTART WITH 1"))
        db.execute(text("ALTER SEQUENCE retrieval_results_id_seq RESTART WITH 1"))
        db.execute(text("ALTER SEQUENCE feedback_id_seq RESTART WITH 1"))

        db.commit()

        imageFiles = ROOT / "deployment/backend/databaseImages"
        for file in imageFiles.glob("*.jpg"):
            file.unlink()

        print("Database cleared successfully")

    except Exception as e:
        db.rollback()
        print(f"Error clearing database: {e}")

    finally:
        db.close()



if __name__ == "__main__":
    main()