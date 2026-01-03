import time
import cv2
import mediapipe as mp
import numpy as np

# =======================
# CONFIG
# =======================
MODEL_PATH = "models/hand_landmarker.task"

GRAVITY = 3000.0
SQUARE_SIZE = 120
GRAB_RADIUS = 150
MAX_HANDS = 4

# =======================
# MEDIAPIPE INIT
# =======================
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

latest_result = None


def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result


options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=MAX_HANDS,
    result_callback=result_callback
)

# =======================
# UTILS
# =======================
def is_fist(lm):
    tips = [8, 12, 16, 20]
    mcp = [5, 9, 13, 17]
    d = sum(np.linalg.norm(lm[t][:2] - lm[m][:2]) for t, m in zip(tips, mcp))
    return d < 0.28


def hand_angle(lm):
    wrist = lm[0][:2]
    middle = lm[9][:2]
    v = middle - wrist
    return np.arctan2(v[1], v[0])


# =======================
# SQUARE (OBB)
# =======================
class Square:
    def __init__(self, x, y, size=SQUARE_SIZE):
        self.pos = np.array([x, y], np.float32)
        self.vel = np.zeros(2, np.float32)
        self.size = size

        self.angle = 0.0
        self.ang_vel = 0.0

        self.grabbed_by = None
        self.grab_offset = np.zeros(2, np.float32)

    def center(self):
        return self.pos + self.size / 2

    def get_vertices(self):
        half = self.size / 2
        local = np.array([
            [-half, -half],
            [ half, -half],
            [ half,  half],
            [-half,  half]
        ])

        rot = np.array([
            [np.cos(self.angle), -np.sin(self.angle)],
            [np.sin(self.angle),  np.cos(self.angle)]
        ])

        return local @ rot.T + self.center()

    def update(self, dt, w, h):
        if self.grabbed_by is not None:
            return

        self.vel[1] += GRAVITY * dt
        self.pos += self.vel * dt
        self.angle += self.ang_vel * dt

        # WALLS (real angle)
        verts = self.get_vertices()
        min_x, max_x = verts[:, 0].min(), verts[:, 0].max()
        min_y, max_y = verts[:, 1].min(), verts[:, 1].max()

        if min_x < 0:
            self.pos[0] += -min_x
            self.vel[0] = 0

        if max_x > w:
            self.pos[0] -= max_x - w
            self.vel[0] = 0

        if max_y > h:
            self.pos[1] -= max_y - h
            self.vel[1] = 0
            self.ang_vel *= 0.9

    def draw(self, img):
        pts = self.get_vertices().astype(int)
        cv2.fillConvexPoly(img, pts, (0, 255, 0))


# =======================
# SAT COLLISION
# =======================
def sat_collision(a: Square, b: Square):
    axes = []
    va = a.get_vertices()
    vb = b.get_vertices()

    for verts in (va, vb):
        for i in range(4):
            edge = verts[(i + 1) % 4] - verts[i]
            axis = np.array([-edge[1], edge[0]])
            axis /= np.linalg.norm(axis)
            axes.append(axis)

    min_overlap = float("inf")
    smallest_axis = None

    for axis in axes:
        proj_a = va @ axis
        proj_b = vb @ axis
        overlap = min(proj_a.max(), proj_b.max()) - max(proj_a.min(), proj_b.min())

        if overlap <= 0:
            return False, None, 0

        if overlap < min_overlap:
            min_overlap = overlap
            smallest_axis = axis

    return True, smallest_axis, min_overlap


def resolve_collision(a: Square, b: Square, axis, depth):
    correction = axis * (depth / 2)
    a.pos -= correction
    b.pos += correction

    a.vel -= axis * np.dot(a.vel, axis)
    b.vel -= axis * np.dot(b.vel, axis)

    a.ang_vel += np.random.uniform(-2, 2)
    b.ang_vel += np.random.uniform(-2, 2)


# =======================
# GRAB LOGIC
# =======================
def try_grab(hid, pos, hands_state, squares):
    if hands_state[hid]["grab"] is not None:
        return

    for sq in squares:
        if sq.grabbed_by is not None:
            continue

        if np.linalg.norm(sq.center() - pos) < GRAB_RADIUS:
            sq.grabbed_by = hid
            sq.grab_offset = sq.pos - pos
            hands_state[hid]["grab"] = sq
            return


def release(hid, hands_state):
    sq = hands_state[hid]["grab"]
    if sq is None:
        return

    sq.grabbed_by = None
    sq.vel = hands_state[hid]["velocity"].copy()
    sq.ang_vel = hands_state[hid]["ang_vel"]
    hands_state[hid]["grab"] = None


# =======================
# MAIN
# =======================
cap = cv2.VideoCapture(0)
prev_time = time.time()

squares = [
    Square(200, 100),
    Square(400, 100),
    Square(600, 100),
    Square(800, 100),
]

with HandLandmarker.create_from_options(options) as landmarker:
    hands_state = {
        i: {
            "grab": None,
            "prev_pos": None,
            "velocity": np.zeros(2, np.float32),
            "prev_angle": None,
            "ang_vel": 0.0
        } for i in range(MAX_HANDS)
    }

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        landmarker.detect_async(mp_image, int(time.time() * 1000))

        dt = time.time() - prev_time
        prev_time = time.time()

        if latest_result:
            for hid, hand in enumerate(latest_result.hand_landmarks or []):
                lm = np.array([[p.x, p.y, p.z] for p in hand])
                pos = np.mean(lm[[0, 5, 9, 13, 17]], axis=0)[:2] * [w, h]
                angle = hand_angle(lm)
                fist = is_fist(lm)

                state = hands_state[hid]

                if state["prev_pos"] is not None:
                    state["velocity"] = (pos - state["prev_pos"]) / max(dt, 1e-6)

                if state["prev_angle"] is not None:
                    state["ang_vel"] = (angle - state["prev_angle"]) / max(dt, 1e-6)

                state["prev_pos"] = pos
                state["prev_angle"] = angle

                if fist:
                    try_grab(hid, pos, hands_state, squares)
                else:
                    release(hid, hands_state)

                if state["grab"] is not None:
                    sq = state["grab"]
                    sq.pos = pos + sq.grab_offset
                    sq.angle = angle
                    sq.vel[:] = 0

                cv2.circle(frame, pos.astype(int), 10,
                           (0, 0, 255) if fist else (255, 0, 0), -1)

        for sq in squares:
            sq.update(dt, w, h)

        for i in range(len(squares)):
            for j in range(i + 1, len(squares)):
                a, b = squares[i], squares[j]
                if a.grabbed_by is not None or b.grabbed_by is not None:
                    continue
                hit, axis, depth = sat_collision(a, b)
                if hit:
                    resolve_collision(a, b, axis, depth)

        for sq in squares:
            sq.draw(frame)

        cv2.imshow("Hands Physics SAT", frame)
        if cv2.waitKey(1) == 27:
            break

cap.release()
cv2.destroyAllWindows()
