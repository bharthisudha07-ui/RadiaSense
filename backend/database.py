"""PostgreSQL persistence (SQLAlchemy). Falls back to SQLite for local development.

Tables: users, images (metadata only; pixels live in S3), predictions, reports,
model_metadata, audit_log. No patient identifiers are stored in the image table.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./radiasense.db")
engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, future=True)
Base = declarative_base()


def _now():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(64), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(32), default="radiologist")  # radiologist | admin | viewer
    created_at = Column(DateTime(timezone=True), default=_now)


class ImageRecord(Base):
    __tablename__ = "images"
    id = Column(String(32), primary_key=True)
    modality = Column(String(16))
    storage_uri = Column(String(512))  # s3://bucket/key or local path
    uploaded_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime(timezone=True), default=_now)


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    image_id = Column(String(32), ForeignKey("images.id"))
    model_version = Column(String(64))
    probabilities = Column(JSON)
    created_at = Column(DateTime(timezone=True), default=_now)


class Report(Base):
    __tablename__ = "reports"
    id = Column(Integer, primary_key=True)
    image_id = Column(String(32), ForeignKey("images.id"))
    body = Column(JSON)
    text = Column(Text)
    created_at = Column(DateTime(timezone=True), default=_now)


class ModelMetadata(Base):
    __tablename__ = "model_metadata"
    id = Column(Integer, primary_key=True)
    name = Column(String(64))
    version = Column(String(32))
    artifact_uri = Column(String(512))
    metrics = Column(JSON)
    trained_at = Column(DateTime(timezone=True), default=_now)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True)
    user = Column(String(64))
    action = Column(String(64))
    resource = Column(String(128))
    ip = Column(String(64))
    at = Column(DateTime(timezone=True), default=_now)


def init_db():
    Base.metadata.create_all(engine)


def audit(action: str, resource: str, user: str = "anonymous", ip: str = ""):
    with SessionLocal() as s:
        s.add(AuditLog(user=user, action=action, resource=resource, ip=ip))
        s.commit()
