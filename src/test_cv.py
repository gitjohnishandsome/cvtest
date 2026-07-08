import cv2
import numpy as np
# 讀取圖片
img = cv2.imread("src/data/bunny3.jpg", cv2.IMREAD_COLOR)
h, w = img.shape[:2]

# 擷取左半邊
kernel = np.array([[0, -1, 0],
                   [-1, 5,-1],   
                   [0, -1, 0]], dtype=np.float32)

# 轉為灰階
SHARPENING = cv2.filter2D(img, -1, kernel)

# --- 新增高斯模糊 ---
# (15, 15) 是模糊核的大小，必須為正的奇數
# 0 表示由系統自動計算標準差
#img= cv2.GaussianBlur(img, (15, 15), 0)



# 顯示結果
cv2.imshow('bunny_ blurred', SHARPENING)

cv2.waitKey(0)
cv2.destroyAllWindows()