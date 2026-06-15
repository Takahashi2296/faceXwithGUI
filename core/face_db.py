import os
import cv2
import numpy as np


class FaceDB:

    def __init__(self, recognizer, detector):
        self.recognizer = recognizer
        self.detector   = detector
        self.db         = {}

    # =========================
    # 构建人脸库
    # =========================
    def build(self, face_dir: str = "faces"):
        next_db = {}
        for file in os.listdir(face_dir):
            if file.startswith("_"):
                continue
            if not file.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            name = os.path.splitext(file)[0]
            path = os.path.join(face_dir, file)

            img = cv2.imread(path)
            if img is None:
                print(f"[✗] 读取失败: {file}")
                continue

            h, w = img.shape[:2]
            self.detector.setInputSize((w, h))

            _, faces = self.detector.detect(img)

            if faces is None:
                print(f"[✗] 未检测到人脸: {file}")
                continue

            face    = faces[0]
            aligned = self.recognizer.alignCrop(img, face)
            emb     = self.recognizer.feature(aligned)

            next_db[name] = emb
            print(f"[✓] 已注册: {name}")

        self.db = next_db
        print(f"[i] 人脸库共 {len(self.db)} 人")

    # =========================
    # 人脸匹配
    # =========================
    def match(self, emb, threshold: float = 0.25) -> str:
        """
        threshold: 余弦相似度低于此值返回 Unknown（GUI 可调）
        """
        best_name  = "Unknown"
        best_score = -1

        for name, db_emb in self.db.items():
            score = self.cosine(emb, db_emb)
            if score > best_score:
                best_score = score
                best_name  = name

        if best_score < threshold:
            return "Unknown"
        return best_name

    # =========================
    # 余弦相似度
    # =========================
    def cosine(self, a, b) -> float:
        a = a.flatten()
        b = b.flatten()
        return float(
            np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
        )
