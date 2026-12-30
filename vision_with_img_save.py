import cv2
import numpy as np
import os

base_frame = None

current_class = "open"
dataset_folder = f"dataset/{current_class}"

os.makedirs(dataset_folder, exist_ok=True)

# Продолжаем нумерацию после перезапуска программы
image_counter = len([
    file for file in os.listdir(dataset_folder)
    if file.endswith(".png")
])

save_zone_busy = False


def process_scan_frame(frame_rgb: np.ndarray) -> np.ndarray:
    global base_frame, image_counter, save_zone_busy

    frame_gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

    if base_frame is None:
        base_frame = frame_gray.copy()

    difference_frame = cv2.absdiff(base_frame, frame_gray)

    _, thresh = cv2.threshold(
        difference_frame,
        15,
        255,
        cv2.THRESH_BINARY
    )

    contours, hierarchy = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    frame_with_boxes = frame_rgb.copy()

    # Линия, на которой сохраняем коробку
    save_line_y = frame_rgb.shape[0] // 2

    # Показываем линию на экране
    cv2.line(
        frame_with_boxes,
        (0, save_line_y),
        (frame_rgb.shape[1], save_line_y),
        (255, 0, 0),
        1
    )

    object_in_save_zone = False
    saved_this_frame = False

    for contour in contours:
        area = cv2.contourArea(contour)

        if area <= 100:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        center_x = x + w // 2
        center_y = y + h // 2

        # Коробка находится рядом с линией
        in_save_zone = abs(center_y - save_line_y) < 4

        if in_save_zone:
            object_in_save_zone = True

            if not save_zone_busy and not saved_this_frame:
                # Вырезаем из чистого кадра, без нарисованной рамки
                crop_rgb = frame_rgb[y:y + h, x:x + w].copy()

                # Для cv2.imwrite переводим RGB в BGR
                crop_bgr = cv2.cvtColor(
                    crop_rgb,
                    cv2.COLOR_RGB2BGR
                )

                filename = (
                    f"{dataset_folder}/"
                    f"box_{image_counter:05d}.png"
                )

                cv2.imwrite(filename, crop_bgr)

                print(f"Сохранено: {filename}")

                image_counter += 1
                saved_this_frame = True

        cv2.rectangle(
            frame_with_boxes,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            1
        )

        cv2.circle(
            frame_with_boxes,
            (center_x, center_y),
            3,
            (255, 0, 0),
            -1
        )

    # Коробка уехала от линии — разрешаем сохранить следующую
    save_zone_busy = object_in_save_zone

    return frame_with_boxes