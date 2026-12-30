import cv2
import numpy as np
base_frame = None

def process_scan_frame(frame_rgb: np.ndarray) -> np.ndarray:
    """
    Получает RGB-кадр сканирующей камеры,
    обрабатывает его и возвращает снова RGB-кадр.
    """
    global base_frame

    frame_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

    if base_frame is None:
        base_frame = frame_gray.copy()

    
    difference_frame = cv2.absdiff(base_frame, frame_gray)

    _, thresh = cv2.threshold(difference_frame, 15, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    frame_with_boxes = frame_rgb.copy()

    for contour in contours:
        if cv2.contourArea(contour) <= 100:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(frame_with_boxes, (x, y), (x + w, y + h), (0, 255, 0), 1)

    return frame_with_boxes
