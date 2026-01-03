import math

import cv2
import numpy as np
import mediapipe as mp

HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult


def norm_landmarks(landmarks: np.ndarray, is_left: bool = False) -> np.ndarray:
    # 1. Translation: wrist в (0,0,0)
    if landmarks.max() == landmarks.min() == 0:
        return landmarks

    wrist = landmarks[0]
    landmarks -= wrist

    # 2. Scale normalization: по расстоянию wrist -> middle fingertip (landmark 12)
    middle_tip = landmarks[5]
    hand_size = np.linalg.norm(middle_tip)
    if hand_size > 0:
        landmarks /= hand_size

    # Вектор вдоль среднего пальца
    vec_y = landmarks[5] - landmarks[0]  # уже centered
    vec_y /= -np.linalg.norm(vec_y)

    # Перпендикулярный вектор в плоскости ладони (wrist -> pinky MCP landmark 17)
    vec_x = landmarks[17] - landmarks[0]
    vec_x -= np.dot(vec_x, vec_y) * vec_y  # ортогонализация
    vec_x /= np.linalg.norm(vec_x)

    vec_z = np.cross(vec_x, vec_y)  # нормаль к ладони

    # Матрица ротции к стандартным осям
    rotation_matrix = np.array([vec_x, vec_y, vec_z]).T

    # Применить к точкам
    aligned = landmarks @ rotation_matrix
    if is_left:
        aligned[:, 2] *= -1

    return aligned

    # dY = coords[0][1] - coords[9][1]
    # dX = coords[0][0] - coords[9][0]
    # angle = np.degrees(np.arctan2(dY, dX))
    # M = cv2.getRotationMatrix2D(coords[9], angle, 1.0)
    # np_coords = coords.reshape((-1, 1, 2))
    # np_coords = cv2.transform(np_coords, M)
    # return np_coords.reshape((-1, 2))


def draw_landmarks(img: np.ndarray, result: HandLandmarkerResult, target: np.ndarray | None = None, debug: bool = False):
    c = []
    for hand in result.hand_landmarks:
        for i, l in enumerate(hand):
            color = (l.z + 0.5) * 255 * 2
            c.append((l.x, l.y, l.z))
            cv2.circle(img, (int(l.x * img.shape[1]), int(l.y * img.shape[0])), 5, (color, color, color), -1)

    for start, end in get_lines_coords(c):
        cv2.line(img,
                 (int(start[0] * img.shape[1]), int(start[1] * img.shape[0])),
                 (int(end[0] * img.shape[1]), int(end[1] * img.shape[0])),
                 (255, 0, 0), 2)

    coords = []
    for i, hand in enumerate(result.hand_world_landmarks):
        for i, l in enumerate(hand):
            coords.append((l.x, l.y, l.z))
        break
    #         coord = (int(l.x * img.shape[1] + img.shape[1] / 2), int(l.y * img.shape[0] + img.shape[0] / 2))
    if coords and debug:
        hand = result.handedness[0][0]
        np_coords = norm_landmarks(np.array(coords))
        if target is not None:
            draw_hand(target.reshape(-1, 3), img, (img.shape[0] / 2 + 400, 0), 5)
        draw_hand(np_coords, img, (img.shape[0] / 2, 0), 5)


def draw_hand(np_coords: np.ndarray, img: np.ndarray, offset: tuple[float, float], scale = 10, text: bool = False):
    z_min = np_coords[:, 2].min()
    z_max = np_coords[:, 2].max()

    if z_max == z_min == 0:
        return

    for i, l in enumerate(np_coords):
        color = int(255 * (l[2] - z_min)/(z_max - z_min))
        coord = (int(l[0] * img.shape[1] / scale + offset[0]), int(l[1] * img.shape[0] / scale + offset[1]))
        cv2.circle(img, coord, 10, (255, 255 - color, color), -1)
        if text:
            cv2.putText(img, f"{l[2]:.2f}", coord, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    for start, end in get_lines_coords(np_coords):
        cv2.line(img,
                 (int(start[0] * img.shape[1] / scale + offset[0]), int(start[1] * img.shape[0] / scale + offset[1])),
                 (int(end[0] * img.shape[1] / scale + offset[0]), int(end[1] * img.shape[0] / scale + offset[1])),
                 (255, 0, 0), 2)

def get_lines_coords(coords: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    if len(coords) < 21:
        return []
    lines = []
    for i in range(0, 4):
        lines.append((coords[i], coords[i + 1]))
    for i in range(5, 8):
        lines.append((coords[i], coords[i + 1]))
    for i in range(9, 12):
        lines.append((coords[i], coords[i + 1]))
    for i in range(13, 16):
        lines.append((coords[i], coords[i + 1]))
    for i in range(17, 20):
        lines.append((coords[i], coords[i + 1]))

    lines.append((coords[0], coords[5]))
    lines.append((coords[5], coords[9]))
    lines.append((coords[9], coords[13]))
    lines.append((coords[13], coords[17]))
    lines.append((coords[0], coords[17]))
    return lines


def resize(img: np.ndarray, image_height: int, image_width: int) -> np.ndarray:
    """
    Вписывает изображение img в размер (image_height, image_width) с сохранением пропорций.
    Добавляет чёрные полосы (letterbox), если нужно.

    Параметры:
        img: np.ndarray — исходное изображение (H, W, C) в формате uint8
        image_height: int — целевая высота
        image_width: int — целевая ширина

    Возвращает:
        np.ndarray — новое изображение размера (image_height, image_width, C)
    """
    if img.ndim != 3 or img.shape[2] not in (1, 3, 4):
        raise ValueError("Изображение должно быть в формате (H, W, C) с 1, 3 или 4 каналами")

    h, w = img.shape[:2]
    target_h, target_w = image_height, image_width

    # Если размеры совпадают — возвращаем копию
    if h == target_h and w == target_w:
        return img.copy()

    # Вычисляем масштаб, чтобы изображение полностью влезло
    scale = min(target_h / h, target_w / w)
    new_h = int(h * scale)
    new_w = int(w * scale)

    # Ресайзим изображение с сохранением пропорций
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Создаём чёрный фон целевого размера
    canvas = np.zeros((target_h, target_w, img.shape[2]), dtype=img.dtype)

    # Вычисляем отступы, чтобы отцентрировать изображение
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2

    # Вставляем ресайзнутое изображение в центр канваса
    canvas[top:top + new_h, left:left + new_w] = resized

    return canvas