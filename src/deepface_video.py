import cv2
from deepface import DeepFace
from pathlib import Path

# 設定人臉資料庫路徑
database_path = "src/face/database"

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError('無法開啟攝影機。')

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 初始化變數
frame_count = 0
last_name = "Detecting..."
last_confidence = 0.0
deepface_ready = True # 假設模型已準備好

while True:
    ret, frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame, 1)

    # 每 20 幀執行一次辨識，避免視訊卡頓
    if deepface_ready and frame_count % 20 == 0:
        try:
            # 這裡不儲存為檔案，直接傳入 frame (numpy array)
            results = DeepFace.find(
                img_path=frame, 
                db_path=database_path,
                enforce_detection=False, 
                silent=True, 
                model_name="Facenet" # 可視效能改為 "VGG-Face"
            )
            
            if len(results) > 0 and not results[0].empty:
                best_match = results[0].iloc[0]
                
                # 使用 Path 處理路徑，確保跨平台相容
                identity_path = Path(best_match['identity'])
                last_name = identity_path.parent.name
                
                distance = float(best_match.get('distance', 0.0))
                # Facenet 的經驗值 threshold 約 0.4
                threshold = 0.4
                last_confidence = max(0.0, min(1.0, 1.0 - (distance / threshold)))
            else:
                last_name, last_confidence = "Unknown", 0.0
        except Exception as e:
            print(f"辨識中斷: {e}")
            last_name, last_confidence = "Error", 0.0
    
    frame_count += 1

    # 繪製顯示文字
    color = (0, 255, 0) if last_name not in ["Unknown", "Error", "Detecting..."] else (0, 0, 255)
    cv2.putText(frame, f"Match: {last_name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, f"Confidence: {last_confidence * 100:.1f}%", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("DeepFace Video Recognition", frame)
    if cv2.waitKey(1) == 27: # ESC 鍵退出
        break

cap.release()
cv2.destroyAllWindows()