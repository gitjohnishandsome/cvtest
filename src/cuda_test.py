import cv2

# 檢查 CUDA 是否可用
if cv2.cuda.getCudaEnabledDeviceCount() > 0:
    print("CUDA 已啟用，OpenCV 可以使用 GPU！")
    # 獲取顯卡資訊
    info = cv2.cuda.getDevice()
    print(f"顯卡名稱: {info.name()}")
else:
    print("未偵測到支援的 GPU 加速，OpenCV 將使用 CPU 運算。")