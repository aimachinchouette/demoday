import json
from urllib.parse import parse_qs

from core.config import get_settings
from core.database import get_db
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import ValidationError
from schemas.auth import LoginRequest, RefreshRequest, TokenResponse
from services import auth as auth_service
from services.auth import AuthError
from sqlalchemy.orm import Session

router = APIRouter(prefix="/auth", tags=["auth"])


def _client(request: Request) -> str:
    client = request.headers.get("X-Client", "web").lower()
    if client not in {"web", "mobile"}:
        raise HTTPException(status_code=400, detail="X-Client doit être web ou mobile.")
    return client


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Identifiants ou jeton invalides.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _token_response(pair, client: str, request: Request, response: Response) -> TokenResponse:
    if client == "mobile":
        refresh_token = pair.refresh_token
    else:
        refresh_token = None
        response.set_cookie(
            "refresh_token",
            pair.refresh_token,
            httponly=True,
            secure=False,
            samesite="lax",
            path="/api/v1/auth",
            max_age=get_settings().refresh_token_expire_days * 24 * 60 * 60,
        )
    return TokenResponse(
        access_token=pair.access_token,
        expires_in=pair.expires_in,
        refresh_token=refresh_token,
    )


@router.post("/login", response_model=TokenResponse)
async def login(
    request: Request,
    response: Response,
    session: Session = Depends(get_db),
) -> TokenResponse:
    # Swagger's OAuth2 password flow submits form-urlencoded username/password.
    # The web app continues to send the regular JSON email/password payload.
    raw = await request.body()
    try:
        if "application/x-www-form-urlencoded" in request.headers.get("content-type", ""):
            form = parse_qs(raw.decode())
            body_data = {
                "email": (form.get("username") or form.get("email") or [""])[0],
                "password": (form.get("password") or [""])[0],
            }
        else:
            body_data = json.loads(raw)
        body = LoginRequest.model_validate(body_data)
    except (ValueError, ValidationError):
        raise HTTPException(status_code=422, detail="Corps de connexion invalide.") from None

    client = _client(request)
    try:
        pair = auth_service.login(session, body.email, body.password, client)
    except AuthError:
        raise _unauthorized() from None
    return _token_response(pair, client, request, response)


@router.post("/refresh", response_model=TokenResponse)
def refresh(
    body: RefreshRequest,
    request: Request,
    response: Response,
    session: Session = Depends(get_db),
) -> TokenResponse:
    client = _client(request)
    raw_token = body.refresh_token
    if client == "web":
        raw_token = request.cookies.get("refresh_token")
    if not raw_token:
        raise _unauthorized()
    try:
        pair = auth_service.refresh(session, raw_token, client)
    except AuthError:
        raise _unauthorized() from None
    return _token_response(pair, client, request, response)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    body: RefreshRequest,
    request: Request,
    response: Response,
    session: Session = Depends(get_db),
):
    client = _client(request)
    raw_token = body.refresh_token
    if client == "web":
        raw_token = request.cookies.get("refresh_token")
    if raw_token:
        auth_service.logout(session, raw_token)
    response.delete_cookie("refresh_token", path="/api/v1/auth")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
