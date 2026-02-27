from fastapi import Request

from services.inference import InferenceService
from services.triton_client import TritonHTTPClient


def get_inference_service(request: Request) -> InferenceService:
    return request.app.state.inference_service


def get_triton_client(request: Request) -> TritonHTTPClient:
    return request.app.state.triton_client
