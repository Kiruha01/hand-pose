import time
from multiprocessing.spawn import old_main_modules

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import ImageProcessingOptions

from utils import norm_landmarks, draw_landmarks, get_lines_coords, draw_hand

model_path = '/Users/lisovv/PycharmProjects/hands/models/hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# Load the input image from an image file.

# Load the input image from a numpy array.
# mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE)
with HandLandmarker.create_from_options(options) as landmarker:
    img = cv2.imread('images/5e40bc74003c41bda1e6eba0842ab1da.jpeg')
    # s = img.shape[0]
    # img = cv2.resize(img, (s, s))

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    hand_landmarker_result = landmarker.detect(mp_image)
    print(hand_landmarker_result)

    # coords = []
    coords_np = np.zeros((21, 3), dtype=np.float32)
    for hand in hand_landmarker_result.hand_landmarks:
        for i, l in enumerate(hand):
            # coords.append((l.x, l.y))
            coords_np[i] = [l.x, l.y, l.z]


    draw_hand(coords_np, img, (0,0), 1)

    cv2.imshow("python", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # coords = np.load("coords.npy")
    coords = norm_landmarks(coords_np)

    # for i, l in enumerate(coords):
    #     # print(l)
    #     coord = (int(l[0] * img.shape[0] + img.shape[0] / 2), int(l[1] * img.shape[1] + img.shape[1] / 2))
    #     cv2.circle(img, coord, 5, (255, 0, 0), -1)
    #     cv2.putText(img, str(i), coord, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    #
    # for start, end in get_lines_coords(coords):
    #     cv2.line(img,
    #              (int(start[0] * img.shape[0] + img.shape[0] / 2), int(start[1] * img.shape[1] + img.shape[1] / 2)),
    #              (int(end[0] * img.shape[0] + img.shape[0] / 2), int(end[1] * img.shape[1] + img.shape[1] / 2)),
    #              (255, 0, 0), 2)
    #
    #
    np.save("coords.npy", coords)
#
# import pandas as pd
# import plotly.express as px
#
# # Sample data (using a pandas DataFrame is common with Plotly Express)
# df = pd.DataFrame({
#     'X': coords_np[:, 0],
#     'Y': coords_np[:, 1],
#     'Z': coords_np[:, 2],
#     # 'Label': ['A', 'B', 'C', 'D', 'E'] # Optional: use for coloring or hover info
# })
#
# # Create the 3D scatter plot
# fig = px.scatter_3d(df, x='X', y='Y', z='Z',
#                     # color='Label', # Color points based on 'Label'
#                     title='Interactive 3D Scatter Plot with Plotly')
#
# # Display the figure
# fig.show()
