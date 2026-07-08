import cv2
import numpy as np

source = 0
cap = cv2.VideoCapture(source)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

drawing = False
roi_start = None
roi_end = None
roi_rect = None
reference_roi = None


def mouse_callback(event, x, y, flags, param):
    global drawing, roi_start, roi_end, roi_rect, reference_roi

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        roi_start = (x, y)
        roi_end = (x, y)
        roi_rect = None
        reference_roi = None
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        roi_end = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        roi_end = (x, y)
        if roi_start and roi_end:
            x1, y1 = roi_start
            x2, y2 = roi_end
            roi_rect = (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))

cv2.namedWindow("frame")
cv2.setMouseCallback("frame", mouse_callback)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # 左右鏡像顯示
    display = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi_color = (0, 255, 0)
    motion_text = None

    if roi_start and roi_end and drawing:
        cv2.rectangle(display, roi_start, roi_end, (0, 255, 0), 2)

    if roi_rect:
        x, y, w, h = roi_rect
        if w > 0 and h > 0 and x + w <= gray.shape[1] and y + h <= gray.shape[0]:
            current_roi = gray[y:y+h, x:x+w]
            if reference_roi is None or reference_roi.shape != current_roi.shape:
                reference_roi = current_roi.copy()

            diff = cv2.absdiff(reference_roi, current_roi)
            _, diff_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            moved = np.count_nonzero(diff_mask)
            movement_ratio = moved / float(w * h)
            if movement_ratio > 0.10:
                roi_color = (0, 0, 255)
            motion_text = f"motion {movement_ratio*100:.1f}%"

            cv2.rectangle(display, (x, y), (x + w, y + h), roi_color, 2)
            cv2.putText(display, f"ROI: ({x},{y}) {w}x{h}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, roi_color, 2)
            if motion_text:
                cv2.putText(display, motion_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, roi_color, 2)

    cv2.imshow("frame", display)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
