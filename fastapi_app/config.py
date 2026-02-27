from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    TRITON_URL: str = "triton:8000"
    MODEL_NAME: str = "yolov8n"
    MODEL_VERSION: str = "1"

    CONFIDENCE_THRESHOLD: float = 0.5
    NMS_IOU_THRESHOLD: float = 0.45
    MAX_IMAGE_SIZE_MB: int = 10
    MAX_BATCH_SIZE: int = 8

    INFERENCE_TIMEOUT_S: float = 30.0
    MAX_THREAD_WORKERS: int = 20

    LOG_LEVEL: str = "INFO"

    model_config = {"env_prefix": "", "case_sensitive": True}
