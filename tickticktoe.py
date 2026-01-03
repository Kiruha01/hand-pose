import os
import time
from distutils.command.build import build
from multiprocessing.spawn import old_main_modules
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from utils import draw_landmarks, norm_landmarks, draw_hand, resize

model_path = '/Users/lisovv/PycharmProjects/hands/models/hand_landmarker.task'

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 10) # Width
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 10) # Lenght
cap.set(10, 100) # Brightness

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

select_coords = np.zeros((21, 3), dtype=np.float32)

options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE)
with HandLandmarker.create_from_options(options) as landmarker:
    img = cv2.imread("selected/select.png")

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    hand_landmarker_result = landmarker.detect(mp_image)

    coords_np = np.zeros((21, 3), dtype=np.float32)
    has = False
    for hand in hand_landmarker_result.hand_world_landmarks:
        for i, l in enumerate(hand):
            # coords.append((l.x, l.y))
            coords_np[i] = [l.x, l.y, l.z]
            has = True

    select_coords = norm_landmarks(coords_np, hand_landmarker_result.handedness[0][0].index == 0)

def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    # print('hand landmarker result: {}'.format(result))
    global latest_result
    latest_result = result
    # print(output_image.numpy_view().shape)
    # cv2.imshow('python', output_image.numpy_view())


latest_result: HandLandmarkerResult | None = None

field = [None for _ in range(9)]

def check_winner(field: list[bool | None]) -> Literal[True, False, None]:
    """
    Возвращает:
        True  — выиграли крестики
        False — выиграли нолики
        None  — никто не выиграл (или ничья, или игра продолжается)
    """
    if len(field) != 9:
        raise ValueError("Поле должно содержать ровно 9 элементов")

    # Все возможные выигрышные комбинации (индексы)
    wins = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # строки
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # столбцы
        (0, 4, 8), (2, 4, 6)              # диагонали
    ]

    for a, b, c in wins:
        if field[a] is not None and field[a] == field[b] == field[c]:
            return field[a]  # True или False — в зависимости от того, кто выиграл

    return None  # никто не выиграл

def find_square(x: float, y: float,
                top_lefts: np.ndarray,  # shape (N, 2) — [[x1_0, y1_0], [x1_1, y1_1], ...]
                side: float) -> int:
    """
    Возвращает индекс квадрата, в котором находится точка (x, y).
    Если точка ни в одном квадрате — возвращает -1.
    """
    # Векторизуем проверку
    x1 = top_lefts[:, 0]
    y1 = top_lefts[:, 1]

    # Условия попадания (включая границы)
    in_x = (x1 <= x) & (x <= x1 + side)
    in_y = (y1 <= y) & (y <= y1 + side)

    inside = in_x & in_y

    if np.any(inside):
        index = np.where(inside)[0][0]  # берём первый найденный (если пересекаются — выберет один)
        return int(index)
    else:
        return -1

cur_sign = True

def cross(img: np.ndarray, x: int, y: int, size: int):
    cv2.line(img, (x - size, y - size), (x + size, y + size), (0, 255, 0), 10)
    cv2.line(img, (x - size, y + size), (x + size, y - size), (0, 255, 0), 10)

def circle(img: np.ndarray, x: int, y: int, size: int):
    cv2.circle(img, (x, y), size, (255, 0, 0), 10)


def draw_canvas(img: np.ndarray, hand_coords: np.ndarray, selected: bool):
    global field
    global cur_sign
    SIZE = img.shape[0]
    BORDER =  SIZE // 10
    block_size = (SIZE - 2 * BORDER) // 3
    blocks_coords = np.array([(BORDER + i // 3 * block_size, BORDER + i % 3 * block_size) for i in range(9)])

    for i in range(4):
        cv2.line(img, (BORDER + block_size * i, BORDER), (BORDER + block_size * i, SIZE - BORDER), (255, 255, 255), 10)
        cv2.line(img, (BORDER, BORDER + block_size * i), (SIZE - BORDER, BORDER + block_size * i), (255, 255, 255), 10)

    coord = (int(hand_coords[0] * img.shape[1]), int(hand_coords[1] * img.shape[0]))

    # cv2.circle(img, coord, 20, (0,0,255), -1)

    index = find_square(coord[0], coord[1], blocks_coords, block_size)

    winner = check_winner(field)
    if winner is not None:
        if winner:
            cross(img, SIZE // 2, SIZE // 2, (SIZE - BORDER * 2) // 2)
        else:
            circle(img, SIZE // 2, SIZE // 2, (SIZE - BORDER * 2) // 2)

        for i in range(9):
            if field[i] is not None:
                if field[i]:
                    cross(img, blocks_coords[i][0] + block_size // 2, blocks_coords[i][1] + block_size // 2,
                          block_size // 4)
                else:
                    circle(img, blocks_coords[i][0] + block_size // 2, blocks_coords[i][1] + block_size // 2,
                           block_size // 3)

        return

    if index != -1 and selected:
        cv2.rectangle(
            img,
            (blocks_coords[index][0],
             blocks_coords[index][1]),
            (blocks_coords[index][0] + block_size,
             blocks_coords[index][1] + block_size),
            (0, 0, 255),
            10
        )
        if field[index] is None:
            field[index] = cur_sign
            cur_sign = not cur_sign


    for i in range(9):
        if field[i] is not None:
            if field[i]:
                cross(img, blocks_coords[i][0] + block_size // 2, blocks_coords[i][1] + block_size // 2, block_size // 4)
            else:
                circle(img, blocks_coords[i][0] + block_size // 2, blocks_coords[i][1] + block_size // 2, block_size // 3)



options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=1,
    result_callback=print_result)
with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, img = cap.read()
        img = cv2.flip(img, 1)  # Mirror flip

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        landmarker.detect_async(mp_image, int(time.time() * 1000))

        if latest_result is not None:
            c = np.zeros((21, 3), dtype=np.float32)
            for hand in latest_result.hand_landmarks:
                for i, l in enumerate(hand):
                    c[i] = np.array([l.x, l.y, l.z])
            # draw_hand(c, img, (0, 0), 1)

            centroid = np.mean(c[[0,5,9,13,17], :], axis=0)

            coords = np.zeros((21, 3), dtype=np.float32)
            for hand in latest_result.hand_world_landmarks:
                for i, l in enumerate(hand):
                    coords[i] = np.array([l.x, l.y, l.z])

            normed_coords = norm_landmarks(coords, latest_result.handedness[0][
                                                       0].index == 0 if latest_result.handedness else False)

            distances = np.linalg.norm(select_coords.reshape(-1) - normed_coords.reshape(-1))
            draw_canvas(img, centroid, distances < 1.1)

        cv2.imshow('python', img)

        if cv2.waitKey(10) == 27:  # exit on ESC
            break