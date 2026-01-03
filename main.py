import os
import time
from distutils.command.build import build
from multiprocessing.spawn import old_main_modules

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

def prepare_targets() -> tuple[np.ndarray, list[str]]:
    coords = []
    paths = []
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE)
    with HandLandmarker.create_from_options(options) as landmarker:
        for file in os.listdir("images"):
            print(f"processing {file}")
            img = cv2.imread(f'images/{file}')

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            hand_landmarker_result = landmarker.detect(mp_image)

            coords_np = np.zeros((21, 3), dtype=np.float32)
            has = False
            for hand in hand_landmarker_result.hand_world_landmarks:
                for i, l in enumerate(hand):
                    # coords.append((l.x, l.y))
                    coords_np[i] = [l.x, l.y, l.z]
                    has = True

            # draw_landmarks(img, hand_landmarker_result)
            #
            # cv2.imshow("python", img)
            # cv2.waitKey(0)
            # cv2.destroyAllWindows()
            if not has:
                print(f"no hands in {file}")
                continue

            # coords = np.load("coords.npy")
            coord = norm_landmarks(coords_np, hand_landmarker_result.handedness[0][0].index == 0)
            coords.append(coord)
            paths.append(f"images/{file}")

        return np.array(coords), paths

# Create a hand landmarker instance with the live stream mode:
def print_result(result: HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    # print('hand landmarker result: {}'.format(result))
    global latest_result
    latest_result = result
    # print(output_image.numpy_view().shape)
    # cv2.imshow('python', output_image.numpy_view())

HAND_CANVAS_SIZE = 300

def generate_canvas(cam_img: np.ndarray, cam_head_coords: np.ndarray, target_hand_coords: np.ndarray, target_path: str, debug: bool = False) -> np.ndarray:
    cam_height = cam_img.shape[0]
    cam_width = cam_img.shape[1]

    image_height = cam_height
    image_width = cam_width

    canvas_height = cam_height
    canvas_width = cam_width + image_width

    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    canvas[:cam_height, :cam_width] = cam_img

    if debug:
        hand_image = np.ones((HAND_CANVAS_SIZE, HAND_CANVAS_SIZE, 3), dtype=np.uint8) * 255
        draw_hand(cam_head_coords, hand_image, (hand_image.shape[0] / 2, hand_image.shape[1] - 30), 3)
        canvas[:hand_image.shape[0], :hand_image.shape[1]] = hand_image

        hand_image = np.ones((HAND_CANVAS_SIZE, HAND_CANVAS_SIZE, 3), dtype=np.uint8) * 255
        draw_hand(target_hand_coords, hand_image, (hand_image.shape[0] / 2, hand_image.shape[1] - 30), 3)
        canvas[:hand_image.shape[0], hand_image.shape[1]:hand_image.shape[1] * 2] = hand_image

    if target_path is not None:
        photo = cv2.imread(target_path)
        canvas[:image_height, cam_width:] = resize(photo, image_height, image_width)

    return canvas


target_coords, targets_paths = prepare_targets()

latest_result: HandLandmarkerResult | None = None
latest_frame = None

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
            # ===== debug ======
            c = np.zeros((21, 3), dtype=np.float32)
            for hand in latest_result.hand_landmarks:
                for i, l in enumerate(hand):
                    color = (l.z + 0.5) * 255 * 2
                    c[i] = np.array([l.x, l.y, l.z])
            draw_hand(c, latest_frame, (0,0), 1)

            coords = np.zeros((21, 3), dtype=np.float32)
            for hand in latest_result.hand_world_landmarks:
                for i, l in enumerate(hand):
                    coords[i] = np.array([l.x, l.y, l.z])

            normed_coords = norm_landmarks(coords, latest_result.handedness[0][0].index == 0 if latest_result.handedness else False)

            distances = np.linalg.norm(target_coords.reshape((target_coords.shape[0], -1)) - normed_coords.reshape(-1), axis=1)
            index = np.argmin(distances)

            final_frame = generate_canvas(latest_frame, normed_coords, target_coords[index], targets_paths[index], True)


        else:
            final_frame = img

        latest_frame = img

        cv2.imshow('python', final_frame)

        if cv2.waitKey(1) == 27:  # exit on ESC
            break



cv2.destroyWindow("python")
cap.release()
cv2.waitKey(1)
