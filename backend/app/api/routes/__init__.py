from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.curriculum import router as curriculum_router
from backend.app.api.routes.audio import router as audio_router
from backend.app.api.routes.tutor import router as tutor_router
from backend.app.api.routes.progress import router as progress_router
from backend.app.api.routes.voice import router as voice_router
from backend.app.api.routes.validation import router as validation_router

__all__ = [
    "auth_router",
    "curriculum_router",
    "audio_router",
    "tutor_router",
    "progress_router",
    "voice_router",
    "validation_router",
]
