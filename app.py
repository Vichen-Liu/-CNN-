from __future__ import annotations

import base64
import binascii
import io
import json
import mimetypes
import os
import shutil
import tempfile
import threading
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import unquote
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR = Path(os.environ.get("FACE_MODEL_DIR", BASE_DIR / "models"))
DATA_DIR = Path(os.environ.get("FACE_DATA_DIR", BASE_DIR / "data" / "faces"))
YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_BODY_SIZE = 12 * 1024 * 1024
UNKNOWN_THRESHOLD = float(os.getenv("FACE_UNKNOWN_THRESHOLD", "0.20"))


def safe_model_path(model_path: Path) -> Path:
    if str(model_path).isascii():
        return model_path
    stat = model_path.stat()
    target_dir = Path(tempfile.gettempdir()) / "cnn_face_web_models"
    target = target_dir / f"{model_path.stem}_{stat.st_size}_{stat.st_mtime_ns}.onnx"
    if not str(target).isascii():
        raise RuntimeError("系统临时目录包含中文，无法加载 OpenCV 模型")
    target_dir.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.stat().st_size != stat.st_size:
        shutil.copy2(model_path, target)
    return target


def decode_image_bytes(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            rgb = np.asarray(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("图片格式无效或文件已损坏") from exc
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def decode_data_url(image_data: str) -> np.ndarray:
    if not isinstance(image_data, str) or not image_data:
        raise ValueError("没有收到图片数据")
    encoded = image_data.split(",", 1)[1] if "," in image_data else image_data
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("图片数据编码无效") from exc
    if len(data) > MAX_BODY_SIZE:
        raise ValueError("图片文件过大，请使用 10 MB 以内的图片")
    return decode_image_bytes(data)


class FaceEngine:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.detector = None
        self.recognizer = None
        self.class_embeddings: dict[str, np.ndarray] = {}
        self.centroids: dict[str, np.ndarray] = {}
        self.class_counts: dict[str, int] = {}
        self.loaded_at = ""

    def initialize_models(self) -> None:
        if self.detector is not None and self.recognizer is not None:
            return
        if not YUNET_MODEL.is_file():
            raise FileNotFoundError(f"缺少人脸检测模型: {YUNET_MODEL}")
        if not SFACE_MODEL.is_file():
            raise FileNotFoundError(f"缺少人脸识别模型: {SFACE_MODEL}")
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
        except AttributeError:
            pass
        self.detector = cv2.FaceDetectorYN.create(
            str(safe_model_path(YUNET_MODEL)),
            "",
            (320, 320),
            score_threshold=0.78,
            nms_threshold=0.30,
            top_k=5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(safe_model_path(SFACE_MODEL)),
            "",
        )

    def detect_largest_face(self, image: np.ndarray):
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            return None
        return max(faces, key=lambda row: float(row[2] * row[3]))

    def align_face(self, image: np.ndarray, face) -> np.ndarray:
        if face is not None:
            return self.recognizer.alignCrop(image, face)
        height, width = image.shape[:2]
        side = min(height, width)
        top = (height - side) // 2
        left = (width - side) // 2
        center = image[top : top + side, left : left + side]
        return cv2.resize(center, (112, 112), interpolation=cv2.INTER_AREA)

    def extract_feature(self, image: np.ndarray):
        face = self.detect_largest_face(image)
        aligned = self.align_face(image, face)
        feature = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feature))
        if norm > 0:
            feature /= norm
        return feature, face

    def crop_face(self, image: np.ndarray, face) -> np.ndarray:
        x, y, w, h = [int(round(float(value))) for value in face[:4]]
        margin = int(0.30 * max(w, h))
        left = max(0, x - margin)
        top = max(0, y - margin)
        right = min(image.shape[1], x + w + margin)
        bottom = min(image.shape[0], y + h + margin)
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            raise ValueError("人脸区域无效")
        side = min(crop.shape[:2])
        center_y = crop.shape[0] // 2
        center_x = crop.shape[1] // 2
        square = crop[
            center_y - side // 2 : center_y - side // 2 + side,
            center_x - side // 2 : center_x - side // 2 + side,
        ]
        return cv2.resize(square, (384, 384), interpolation=cv2.INTER_AREA)

    def recompute_centroids(self) -> None:
        self.centroids = {}
        for name, values in self.class_embeddings.items():
            centroid = np.mean(values, axis=0)
            norm = float(np.linalg.norm(centroid))
            self.centroids[name] = centroid / norm if norm > 0 else centroid

    def reload(self) -> None:
        with self.lock:
            self.initialize_models()
            embeddings: dict[str, list[np.ndarray]] = {}
            counts: dict[str, int] = {}
            if DATA_DIR.is_dir():
                for class_dir in sorted(DATA_DIR.iterdir()):
                    if not class_dir.is_dir():
                        continue
                    class_features = []
                    for path in sorted(class_dir.iterdir()):
                        if (
                            not path.is_file()
                            or path.suffix.lower() not in IMAGE_EXTENSIONS
                        ):
                            continue
                        try:
                            image = cv2.imdecode(
                                np.fromfile(path, dtype=np.uint8),
                                cv2.IMREAD_COLOR,
                            )
                            if image is None:
                                continue
                            feature, _ = self.extract_feature(image)
                        except (OSError, cv2.error):
                            continue
                        class_features.append(feature)
                    if not class_features:
                        continue
                    name = class_dir.name
                    embeddings[name] = class_features
                    counts[name] = len(class_features)
            self.class_embeddings = {
                name: np.stack(values, axis=0)
                for name, values in embeddings.items()
            }
            self.class_counts = counts
            self.recompute_centroids()
            self.loaded_at = datetime.now().isoformat(timespec="seconds")

    def classify_feature(self, feature: np.ndarray) -> dict:
        if not self.centroids:
            raise RuntimeError("训练目录中没有可用人物图片")
        similarities = {
            name: float(np.dot(feature, centroid))
            for name, centroid in self.centroids.items()
        }
        ranked_names = sorted(
            similarities,
            key=similarities.get,
            reverse=True,
        )
        logits = np.array([similarities[name] for name in ranked_names]) * 12.0
        logits -= float(np.max(logits))
        probabilities = np.exp(logits)
        probabilities /= float(np.sum(probabilities))
        ranking = [
            {
                "class": name,
                "probability": float(probabilities[index]),
                "similarity": similarities[name],
            }
            for index, name in enumerate(ranked_names[:3])
        ]
        best = ranking[0]
        is_unknown = best["similarity"] < UNKNOWN_THRESHOLD
        return {
            "predicted_class": "未知人物" if is_unknown else best["class"],
            "best_match": best["class"],
            "confidence": best["probability"],
            "similarity": best["similarity"],
            "is_unknown": is_unknown,
            "ranking": ranking,
        }

    def status(self) -> dict:
        with self.lock:
            if not self.centroids and DATA_DIR.is_dir():
                self.reload()
            return {
                "people": len(self.class_counts),
                "images": sum(self.class_counts.values()),
                "classes": [
                    {"name": name, "count": self.class_counts[name]}
                    for name in sorted(self.class_counts)
                ],
                "model": "OpenCV SFace CNN",
                "loaded_at": self.loaded_at,
                "unknown_threshold": UNKNOWN_THRESHOLD,
            }

    def predict(self, image: np.ndarray) -> dict:
        with self.lock:
            self.initialize_models()
            feature, face = self.extract_feature(image)
            if face is None:
                raise ValueError("没有检测到清晰正面人脸，请调整角度或光线后重试")
            result = self.classify_feature(feature)
            result["face_box"] = {
                "x": int(round(float(face[0]))),
                "y": int(round(float(face[1]))),
                "w": int(round(float(face[2]))),
                "h": int(round(float(face[3]))),
            }
            return result

    def feedback(
        self,
        image: np.ndarray,
        correct_class: str,
        previous_prediction: str,
    ) -> dict:
        with self.lock:
            self.initialize_models()
            correct_class = correct_class.strip()
            if correct_class not in self.class_counts:
                raise ValueError("正确答案不在当前人物列表中")
            feature, face = self.extract_feature(image)
            if face is None:
                raise ValueError("没有检测到清晰人脸，无法完成纠正")
            previous = self.classify_feature(feature)
            crop = self.crop_face(image, face)
            target_dir = DATA_DIR / correct_class
            target_dir.mkdir(parents=True, exist_ok=True)
            filename = f"web_feedback_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
            saved_path = target_dir / filename
            ok, encoded = cv2.imencode(
                ".jpg",
                crop,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            if not ok:
                raise RuntimeError("纠正图片保存失败")
            encoded.tofile(saved_path)
            existing = self.class_embeddings.get(correct_class)
            if existing is None or existing.size == 0:
                self.class_embeddings[correct_class] = feature.reshape(1, -1)
            else:
                self.class_embeddings[correct_class] = np.concatenate(
                    [existing, feature.reshape(1, -1)],
                    axis=0,
                )
            self.class_counts[correct_class] = int(
                self.class_embeddings[correct_class].shape[0]
            )
            self.recompute_centroids()
            updated = self.classify_feature(feature)
            return {
                "ok": True,
                "saved_to": f"data/faces/{correct_class}/{filename}",
                "correct_class": correct_class,
                "previous_prediction": previous_prediction,
                "old_prediction": previous["predicted_class"],
                "new_prediction": updated["predicted_class"],
                "new_confidence": updated["confidence"],
                "new_similarity": updated["similarity"],
            }


engine = FaceEngine()


def json_response(start_response, payload: dict, status: int = 200):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ]
    start_response(f"{status} {HTTPStatus(status).phrase}", headers)
    return [body]


def static_response(start_response, path: Path):
    if not path.is_file():
        return json_response(start_response, {"ok": False, "error": "文件不存在"}, 404)
    body = path.read_bytes()
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if content_type.startswith("text/") or content_type in {
        "application/javascript",
        "application/json",
    }:
        content_type += "; charset=utf-8"
    start_response(
        "200 OK",
        [
            ("Content-Type", content_type),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-cache"),
        ],
    )
    return [body]


def read_json_body(environ) -> dict:
    try:
        content_length = int(environ.get("CONTENT_LENGTH", "0"))
    except ValueError as exc:
        raise ValueError("请求长度无效") from exc
    if content_length <= 0:
        raise ValueError("请求内容为空")
    if content_length > MAX_BODY_SIZE:
        raise ValueError("上传内容超过大小限制")
    raw = environ["wsgi.input"].read(content_length)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("请求 JSON 格式无效") from exc
    if not isinstance(payload, dict):
        raise ValueError("请求格式无效")
    return payload


def application(environ, start_response):
    method = environ.get("REQUEST_METHOD", "GET").upper()
    request_path = unquote(environ.get("PATH_INFO", "/"))
    try:
        if method == "GET" and request_path in {"/", "/index.html"}:
            return static_response(start_response, STATIC_DIR / "index.html")
        if method == "GET" and request_path.startswith("/static/"):
            relative = request_path.removeprefix("/static/")
            target = (STATIC_DIR / relative).resolve()
            if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
                return json_response(start_response, {"ok": False, "error": "路径无效"}, 403)
            return static_response(start_response, target)
        if method == "GET" and request_path in {"/healthz", "/api/status"}:
            status = engine.status()
            status["ok"] = True
            return json_response(start_response, status)
        if method == "POST" and request_path == "/api/reload":
            engine.reload()
            payload = engine.status()
            payload["ok"] = True
            return json_response(start_response, payload)
        if method == "POST" and request_path == "/api/predict":
            body = read_json_body(environ)
            image = decode_data_url(body.get("image_data", ""))
            result = engine.predict(image)
            result["ok"] = True
            return json_response(start_response, result)
        if method == "POST" and request_path == "/api/feedback":
            body = read_json_body(environ)
            image = decode_data_url(body.get("image_data", ""))
            result = engine.feedback(
                image,
                str(body.get("correct_class", "")),
                str(body.get("previous_prediction", "")),
            )
            return json_response(start_response, result)
        return json_response(start_response, {"ok": False, "error": "接口不存在"}, 404)
    except ValueError as exc:
        return json_response(start_response, {"ok": False, "error": str(exc)}, 400)
    except (FileNotFoundError, RuntimeError) as exc:
        return json_response(start_response, {"ok": False, "error": str(exc)}, 500)
    except Exception as exc:
        print(f"服务器错误: {type(exc).__name__}: {exc}")
        return json_response(start_response, {"ok": False, "error": "服务器内部错误"}, 500)


class ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


def run_server() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    print(f"正在加载人脸模型和训练数据...")
    engine.reload()
    status = engine.status()
    print(
        f"加载完成：{status['people']} 个人物，{status['images']} 张图片，"
        f"{status['model']}"
    )
    print(f"Web 服务地址：http://127.0.0.1:{port}")
    server = make_server(
        host,
        port,
        application,
        server_class=ThreadingWSGIServer,
        handler_class=WSGIRequestHandler,
    )
    server.serve_forever()


if __name__ == "__main__":
    run_server()
