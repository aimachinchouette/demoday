from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str | None = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    # Renseigné uniquement pour X-Client: mobile. Pour le web, le refresh token
    # est dans un cookie HttpOnly et n'apparaît jamais dans le JSON.
    refresh_token: str | None = None
