# services/schemas/auth.py

from pydantic import BaseModel
from typing import Optional
from services.models.user import Role


class UserCreate(BaseModel):
    email: str
    password: str
    role: Role = Role.patient


class UserLogin(BaseModel):
    email: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str
