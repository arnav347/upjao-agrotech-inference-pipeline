from fastapi import UploadFile

from exceptions import ImageValidationError

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}


def validate_image(image: UploadFile, max_size_mb: int = 10) -> None:
    """Validate uploaded image file type and size.

    Raises ImageValidationError for invalid files so the global
    exception handler can return a structured 400 response.
    """
    if not image.filename:
        raise ImageValidationError("No file uploaded")

    content_type = image.content_type or ""
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ImageValidationError(
            f"Unsupported image type '{content_type}'. Allowed: JPEG, PNG"
        )

    if image.size is not None and image.size > max_size_mb * 1024 * 1024:
        raise ImageValidationError(
            f"Image too large ({image.size / 1024 / 1024:.1f}MB). Max: {max_size_mb}MB"
        )
