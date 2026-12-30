from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .detector import Detection

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class RecognitionMatch:
    """Result of ArcFace feature extraction + FAISS cosine similarity lookup."""

    identity: str
    similarity: float
    is_blacklist: bool = False
    face_detected: bool = True
    face_bbox: Optional[Tuple[int, int, int, int]] = None

    def to_dict(self) -> dict:
        out = {
            "identity": self.identity,
            "similarity": round(self.similarity, 4),
            "is_blacklist": self.is_blacklist,
            "face_detected": self.face_detected,
        }
        if self.face_bbox is not None:
            out["face_bbox"] = list(self.face_bbox)
        return out


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return arr
    return arr / norm


class _CosineIndex:
    """Uses FAISS IndexFlatIP when available; falls back to NumPy dot product."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self._vectors: List[np.ndarray] = []
        self._faiss_index = None
        try:
            import faiss  # type: ignore

            self._faiss_index = faiss.IndexFlatIP(dim)
        except Exception:
            self._faiss_index = None

    def add(self, vector: np.ndarray) -> None:
        normed = _l2_normalize(vector).reshape(1, -1)
        if self._faiss_index is not None:
            self._faiss_index.add(normed)
        self._vectors.append(normed[0])

    def search(self, vector: np.ndarray, top_k: int = 1) -> Tuple[List[float], List[int]]:
        if not self._vectors:
            return [], []
        query = _l2_normalize(vector).reshape(1, -1)
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query, min(top_k, len(self._vectors)))
            return [float(s) for s in scores[0]], [int(i) for i in indices[0]]

        matrix = np.vstack(self._vectors)
        sims = matrix @ query[0]
        order = np.argsort(-sims)[:top_k]
        return [float(sims[i]) for i in order], [int(i) for i in order]

    @property
    def size(self) -> int:
        return len(self._vectors)


class ArcFaceRecognizer:
    """ArcFace (insightface) + FAISS gallery recognizer.

    Gallery naming convention:
    - `zhangsan.jpg` -> whitelist identity `zhangsan`
    - `blacklist_suspect1.jpg` -> blacklist identity `suspect1`
    """

    def __init__(self, gallery_dir: str | Path, mock_mode: bool = False) -> None:
        self.gallery_dir = Path(gallery_dir)
        self.mock_mode = mock_mode
        self._app = None
        self._index = _CosineIndex(dim=512)
        self._identities: List[Tuple[str, bool]] = []  # (name, is_blacklist)
        self._identity_paths: List[Path] = []

        if not self.mock_mode:
            try:
                from insightface.app import FaceAnalysis  # type: ignore

                self._app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
                self._app.prepare(ctx_id=-1, det_size=(640, 640))
            except Exception as exc:
                raise RuntimeError(
                    "Unable to initialize InsightFace/ArcFace. Install requirements-cv.txt "
                    f"or enable MOCK_MODE=true. Original error: {exc}"
                ) from exc
            self._build_gallery()

    def _build_gallery(self) -> None:
        if not self.gallery_dir.exists():
            return
        for img_path in sorted(self.gallery_dir.iterdir()):
            if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            embedding = self._extract_embedding_from_file(img_path)
            if embedding is None:
                continue
            stem = img_path.stem
            is_blacklist = stem.lower().startswith("blacklist_")
            name = stem[len("blacklist_") :] if is_blacklist else stem
            self._index.add(embedding)
            self._identities.append((name, is_blacklist))
            self._identity_paths.append(img_path)

    def _extract_embedding_from_file(self, image_path: Path) -> Optional[np.ndarray]:
        import cv2  # type: ignore

        bgr = cv2.imread(str(image_path))
        if bgr is None:
            return None
        faces = self._app.get(bgr) if self._app is not None else []
        if not faces:
            return None
        # Choose largest detected face in gallery portrait
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return np.asarray(faces[0].normed_embedding, dtype=np.float32)

    @property
    def gallery_size(self) -> int:
        return self._index.size

    def list_identities(self) -> List[Tuple[str, bool]]:
        return list(self._identities)

    def get_reference_path(self, identity: str, is_blacklist: bool = False) -> Optional[Path]:
        """Return the enrolled gallery image path for 1-to-1 VLM comparison."""
        for (name, bl), path in zip(self._identities, self._identity_paths):
            if name == identity and bl == is_blacklist and path.exists():
                return path
        return None

    def enroll_image(self, image_path: str | Path, name: str, is_blacklist: bool = False) -> Tuple[bool, str]:
        """Enroll a frontal portrait directly into gallery_dir and the in-memory index (no restart needed)."""
        clean_name = "".join(ch for ch in name.strip() if ch.isalnum() or ch in {"_", "-"} or "\u4e00" <= ch <= "\u9fff")
        if not clean_name:
            return False, "请输入有效的姓名（支持中文、英文、数字、下划线）。"

        src = Path(image_path)
        if not src.exists():
            return False, f"找不到图片文件：{src}"

        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        prefix = "blacklist_" if is_blacklist else ""
        suffix = src.suffix.lower() if src.suffix.lower() in SUPPORTED_IMAGE_EXTS else ".jpg"
        dest = self.gallery_dir / f"{prefix}{clean_name}{suffix}"

        if self.mock_mode:
            dest.write_bytes(src.read_bytes())
            self._identities.append((clean_name, is_blacklist))
            self._identity_paths.append(dest)
            return True, f"已在演示模式下登记 `{clean_name}`（{'黑名单' if is_blacklist else '白名单'}）。"

        if self._app is None:
            return False, "人脸特征模型未初始化。"

        embedding = self._extract_embedding_from_file(src)
        if embedding is None:
            return False, "未在这张照片里检测到清晰人脸，请换一张正脸、光线均匀的照片重试。"

        dest.write_bytes(src.read_bytes())
        self._index.add(embedding)
        self._identities.append((clean_name, is_blacklist))
        self._identity_paths.append(dest)
        kind = "黑名单" if is_blacklist else "白名单"
        return True, f"已成功录入 `{clean_name}`（{kind}），已实时生效，无需重启！当前底库共 {self.gallery_size} 人。"

    def recognize(self, image_path: str | Path, detection: Detection) -> RecognitionMatch:
        if self.mock_mode:
            return self._mock_recognize(Path(image_path))

        if self._app is None or self._index.size == 0:
            return RecognitionMatch(identity="unknown", similarity=0.0, is_blacklist=False, face_detected=False)

        import cv2  # type: ignore

        bgr = cv2.imread(str(image_path))
        if bgr is None:
            return RecognitionMatch(identity="unknown", similarity=0.0, is_blacklist=False, face_detected=False)

        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = detection.bbox
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = bgr[cy1:cy2, cx1:cx2]
        faces = self._app.get(crop) if crop.size > 0 else []
        offset_x, offset_y = cx1, cy1

        # Fallback for tight close-up selfies where a cropped frame leaves no margin for the face detector
        if not faces:
            full_faces = self._app.get(bgr)
            faces = [
                f
                for f in full_faces
                if x1 <= (f.bbox[0] + f.bbox[2]) / 2.0 <= x2 and y1 <= (f.bbox[1] + f.bbox[3]) / 2.0 <= y2
            ]
            offset_x, offset_y = 0, 0
        if not faces:
            return RecognitionMatch(identity="unknown", similarity=0.0, is_blacklist=False, face_detected=False)

        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        fb = faces[0].bbox
        face_box = (
            int(round(fb[0] + offset_x)),
            int(round(fb[1] + offset_y)),
            int(round(fb[2] + offset_x)),
            int(round(fb[3] + offset_y)),
        )
        emb = np.asarray(faces[0].normed_embedding, dtype=np.float32)
        scores, indices = self._index.search(emb, top_k=1)
        if not indices or indices[0] < 0:
            return RecognitionMatch(
                identity="unknown", similarity=0.0, is_blacklist=False, face_detected=True, face_bbox=face_box
            )

        name, is_blacklist = self._identities[indices[0]]
        return RecognitionMatch(
            identity=name,
            similarity=scores[0],
            is_blacklist=is_blacklist,
            face_detected=True,
            face_bbox=face_box,
        )

    @staticmethod
    def _mock_recognize(image_path: Path) -> RecognitionMatch:
        name = image_path.stem.lower()
        if "blacklist" in name:
            return RecognitionMatch(identity="suspect_01", similarity=0.84, is_blacklist=True)
        if "stranger" in name or "intrusion" in name:
            return RecognitionMatch(identity="unknown", similarity=0.22, is_blacklist=False)
        if "poster" in name or "screen" in name or "reflect" in name:
            return RecognitionMatch(identity="unknown", similarity=0.49, is_blacklist=False)
        if "mask" in name or "occlusion" in name or "dark" in name or "low_light" in name or "side" in name or "hard" in name:
            return RecognitionMatch(identity="employee_a", similarity=0.56, is_blacklist=False)
        if "outside" in name or "loiter" in name:
            return RecognitionMatch(identity="unknown", similarity=0.38, is_blacklist=False)
        return RecognitionMatch(identity="employee_a", similarity=0.86, is_blacklist=False)
