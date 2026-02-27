class AppError(Exception):
    """Base exception for all application errors.

    The global exception handler in main.py maps these to HTTP responses
    using the status_code and message attributes.
    """

    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class ImageValidationError(AppError):
    def __init__(self, message: str = "Invalid image"):
        super().__init__(message, status_code=400)


class PreprocessingError(AppError):
    def __init__(self, message: str = "Image preprocessing failed"):
        super().__init__(message, status_code=422)


class TritonUnavailableError(AppError):
    def __init__(self, message: str = "Inference server unavailable"):
        super().__init__(message, status_code=503)


class InferenceError(AppError):
    def __init__(self, message: str = "Inference failed"):
        super().__init__(message, status_code=500)


class InferenceTimeoutError(AppError):
    def __init__(self, message: str = "Inference timed out"):
        super().__init__(message, status_code=504)
