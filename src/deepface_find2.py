from deepface import DeepFace
import cv2
from pathlib import Path

source_img = "src/face/test.png"
db_path = "src/face/database"

results = DeepFace.find(
    img_path=source_img, 
    db_path=db_path,
    detector_backend="retinaface"
)

if len(results) > 0 and not results[0].empty:
    # 取得最接近的第一個結果的完整路徑
    identity_path = Path(results[0].iloc[0]['identity'])
    
    # 直接透過 parent 取得上一層資料夾名稱 (這就是你的標籤)
    label = identity_path.parent.name
    print(f"辨識結果: {label}")
    
    img = cv2.imread(source_img)
    # 畫在圖片上
    cv2.putText(img, label, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("❌ 未偵測到匹配的人臉")