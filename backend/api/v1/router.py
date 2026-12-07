from fastapi import APIRouter

from api.v1 import auth, feeds, items

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(auth.router)
api_router.include_router(feeds.router)
api_router.include_router(items.router)
