import cv2
import numpy as np

# 1. 讀取底圖與要疊加的圖片
background = cv2.imread('src/data/beach.jpg')
overlay = cv2.imread('src/data/bunny_.png', cv2.IMREAD_UNCHANGED)

if background is None or overlay is None:
    print("錯誤：無法讀取圖片，請檢查路徑")
    exit(1)

# 2. 取得底圖尺寸並縮放
bg_h, bg_w = background.shape[:2]
overlay_resized = cv2.resize(overlay, (bg_w, bg_h), interpolation=cv2.INTER_AREA)

# 3. 處理透明通道（使用向量化運算）
if overlay_resized.shape[2] == 4:
    # 分離 BGR 與 Alpha (Alpha 為 [0, 255])
    b, g, r, a = cv2.split(overlay_resized)
    overlay_bgr = cv2.merge([b, g, r])
    
    # 將 Alpha 轉為 0.0 ~ 1.0 的浮點數矩陣
    alpha = a / 255.0
    
    # 擴展 Alpha 矩陣，使其變成 (h, w, 3) 方便與 BGR 運算
    alpha_3 = cv2.merge([alpha, alpha, alpha])
    
    # 執行 Alpha 混合公式： (前景 * alpha) + (背景 * (1 - alpha))
    # 這裡直接用 NumPy 的矩陣運算，速度比迴圈快非常多
    result = (overlay_bgr * alpha_3 + background * (1.0 - alpha_3))
    background = result.astype(np.uint8)

# 4. 顯示與儲存
cv2.imshow('Overlay Result', background)
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.imwrite('src/data/beach_lantern_overlay.jpg', background)
print("處理完成，已儲存結果。")