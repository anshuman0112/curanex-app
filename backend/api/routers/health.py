from fastapi import APIRouter

router = APIRouter()


@router.get('/api/health', include_in_schema=False)
@router.get("/health")
def health():
    return {"ok": True}
