import os
from pathlib import Path

import cv2
import numpy as np
import psycopg
from deepface import DeepFace

BASE_DIR = Path(__file__).resolve().parents[2]

REFERENCE_IMAGES = [
    ("iu", BASE_DIR / "src/face/database/iu/image1.jpg"),
    ("tomcruise", BASE_DIR / "src/face/database/tomcruise/image1.jpg"),
    ("eun-bin", BASE_DIR / "src/face/database/eun-bin/image1.jpg"),
]
SOURCE_IMAGE = BASE_DIR / "src/face/find_test2.jpg"
OUTPUT_IMAGE = BASE_DIR / "src/face/find_test2_result.jpg"


def get_connection():
    return psycopg.connect(
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        dbname=os.getenv("PGDATABASE", "shin02"),
        user=os.getenv("PGUSER", "postgres"),
        password=os.getenv("PGPASSWORD", "P@ssw0rd"),
    )


def init_schema(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL,
                image_path TEXT NOT NULL,
                embedding DOUBLE PRECISION[] NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS face_match_results (
                id SERIAL PRIMARY KEY,
                source_image TEXT NOT NULL,
                matched_name TEXT NOT NULL,
                matched_image TEXT NOT NULL,
                distance DOUBLE PRECISION NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
    conn.commit()


def compute_embedding(image_path: Path):
    result = DeepFace.represent(str(image_path), model_name="Facenet512")
    return result[0]["embedding"]


def ensure_embeddings(conn):
    with conn.cursor() as cur:
        for name, image_path in REFERENCE_IMAGES:
            cur.execute(
                "SELECT 1 FROM face_embeddings WHERE name = %s AND image_path = %s",
                (name, str(image_path)),
            )
            if cur.fetchone() is None:
                embedding = compute_embedding(image_path)
                cur.execute(
                    "INSERT INTO face_embeddings (name, image_path, embedding) VALUES (%s, %s, %s)",
                    (name, str(image_path), embedding),
                )
    conn.commit()


def find_best_match(conn, source_embedding):
    with conn.cursor() as cur:
        cur.execute("SELECT name, image_path, embedding FROM face_embeddings")
        rows = cur.fetchall()

    if not rows:
        raise RuntimeError("資料庫中沒有任何人臉 embedding，請先執行一次載入流程。")

    best_name = None
    best_image = None
    best_distance = float("inf")
    source_vector = np.asarray(source_embedding, dtype=np.float32)

    for name, image_path, embedding in rows:
        candidate_vector = np.asarray(embedding, dtype=np.float32)
        distance = float(np.linalg.norm(source_vector - candidate_vector))
        if distance < best_distance:
            best_distance = distance
            best_name = name
            best_image = image_path

    return best_name, best_image, best_distance


def save_result(conn, matched_name, matched_image, distance):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO face_match_results (source_image, matched_name, matched_image, distance)
            VALUES (%s, %s, %s, %s)
            """,
            (str(SOURCE_IMAGE), matched_name, matched_image, distance),
        )
    conn.commit()


if __name__ == "__main__":
    conn = get_connection()
    try:
        init_schema(conn)
        ensure_embeddings(conn)

        source_embedding = compute_embedding(SOURCE_IMAGE)
        matched_name, matched_image, distance = find_best_match(conn, source_embedding)
        save_result(conn, matched_name, matched_image, distance)

        print("PostgreSQL 人臉索引庫準備完成")
        print(f"比對結果: {matched_name}")
        print(f"圖片路徑: {matched_image}")
        print(f"距離: {distance:.4f}")

        img = cv2.imread(str(SOURCE_IMAGE))
        if img is None:
            raise FileNotFoundError(f"找不到來源圖片: {SOURCE_IMAGE}")

        cv2.putText(img, matched_name, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imwrite(str(OUTPUT_IMAGE), img)
        print(f"結果圖片已輸出到: {OUTPUT_IMAGE}")

        try:
            cv2.imshow("Result", img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception as exc:
            print(f"視窗顯示已跳過: {exc}")
    finally:
        conn.close()

