from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from services.models.user import User
from services.core.security import hash_password, verify_password, create_access_token


def register_user(db: Session, email: str, password: str, role: str):
    try:
        user = User(email=email, hashed_password=hash_password(password), role=role)
        db.add(user)
        db.commit()
        db.refresh(user)
        return user
    except IntegrityError as exc:
        db.rollback()
        raise ValueError("Email already registered") from exc


def authenticate_user(db: Session, email: str, password: str):
    user = db.query(User).filter(User.email == email).first()
    if not user:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


def generate_token(user):
    return create_access_token({"sub": str(user.id), "role": user.role})
