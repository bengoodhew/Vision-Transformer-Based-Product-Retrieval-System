from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime

"""
    SQL database models for storing retrieval queries, results, and user feedback.

    Each query stores the submitted image and timestamp, with its associated
    retrieval results and optional user feedback linked through relationships.
"""

Base = declarative_base()


class Query(Base):
    __tablename__ = "queries"

    id = Column(Integer, primary_key=True, index=True)

    timestamp = Column(DateTime, default=datetime.utcnow)

    image_path = Column(String, nullable=False)


    results = relationship(
        "RetrievalResult",
        back_populates="query",
        cascade="all, delete"
    )

    feedback = relationship(
        "Feedback",
        back_populates="query",
        uselist=False,
        cascade="all, delete"
    )


class RetrievalResult(Base):
    __tablename__ = "retrieval_results"

    id = Column(Integer, primary_key=True)

    query_id = Column(
        Integer,
        ForeignKey("queries.id")
    )

    rank = Column(Integer)

    product_id = Column(String)

    similarity = Column(Float)

    query = relationship(
        "Query",
        back_populates="results"
    )


class Feedback(Base):
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True)

    query_id = Column(
        Integer,
        ForeignKey("queries.id")
    )

    rating = Column(Integer)


    query = relationship(
        "Query",
        back_populates="feedback"
    )