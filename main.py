
import cv2
import mediapipe as mp
import numpy as np
import random
import math
import time

# ==========================================
# KONFIGURASI MEDIAPIPE
# ==========================================

mp_hands = mp.solutions.hands
mp_selfie = mp.solutions.selfie_segmentation

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

segmentation = mp_selfie.SelfieSegmentation(
    model_selection=1
)

# Membuka kamera
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

hearts = []
raindrops = []

active_effect = "NORMAL"
candidate = "NORMAL"
candidate_since = time.monotonic()
last_detection = 0


# ==========================================
# DETEKSI GESTURE TANGAN
# ==========================================

def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def finger_open(lm, tip, pip):
    return distance(lm[tip], lm[0]) > (
        distance(lm[pip], lm[0]) * 1.15
    )


def detect_gesture(hand_landmarks):

    if not hand_landmarks:
        return "NORMAL"

    # Deteksi love menggunakan dua tangan
    if len(hand_landmarks) == 2:

        h1 = hand_landmarks[0].landmark
        h2 = hand_landmarks[1].landmark

        scale = (
            distance(h1[0], h1[9]) +
            distance(h2[0], h2[9])
        ) / 2

        index_distance = distance(h1[8], h2[8])
        thumb_distance = distance(h1[4], h2[4])

        index_y = (h1[8].y + h2[8].y) / 2
        thumb_y = (h1[4].y + h2[4].y) / 2

        if (
            index_distance < scale * 0.65
            and thumb_distance < scale * 0.65
            and thumb_y > index_y + scale * 0.15
        ):
            return "LOVE"

    for hand in hand_landmarks:

        lm = hand.landmark

        index = finger_open(lm, 8, 6)
        middle = finger_open(lm, 12, 10)
        ring = finger_open(lm, 16, 14)
        pinky = finger_open(lm, 20, 18)

        # Gesture metal
        if index and not middle and not ring and pinky:
            return "DISCO"

        # Gesture jempol ke bawah
        palm_size = distance(lm[0], lm[9])

        thumb_down = (
            lm[4].y > lm[3].y
            and lm[4].y > lm[2].y + palm_size * 0.3
            and distance(lm[4], lm[2]) > palm_size * 0.45
        )

        if (
            thumb_down
            and not index
            and not middle
            and not ring
            and not pinky
        ):
            return "RAIN"

    return "NORMAL"


# ==========================================
# EFEK HUJAN
# ==========================================

def rain_effect(frame):

    h, w = frame.shape[:2]

    # Membuat suasana mendung kebiruan
    blue_layer = np.full_like(frame, (100, 65, 35))

    frame = cv2.addWeighted(
        frame, 0.72,
        blue_layer, 0.28, 0
    )

    # Membuat partikel hujan
    while len(raindrops) < 250:

        raindrops.append([
            random.randint(0, w),
            random.randint(-h, h),
            random.randint(12, 28),
            random.randint(10, 25)
        ])

    for drop in raindrops:

        x, y, speed, length = drop

        cv2.line(
            frame,
            (x, y),
            (x - 5, y + length),
            (230, 200, 170),
            1,
            cv2.LINE_AA
        )

        drop[0] -= 3
        drop[1] += speed

        if drop[1] > h or drop[0] < 0:

            drop[0] = random.randint(0, w)
            drop[1] = random.randint(-100, 0)

    # Membuat awan mendung
    overlay = frame.copy()

    for x in range(0, w + 100, 100):

        cv2.circle(
            overlay,
            (x, 0),
            85,
            (55, 55, 65),
            -1,
            cv2.LINE_AA
        )

    frame = cv2.addWeighted(
        overlay, 0.65,
        frame, 0.35, 0
    )

    return frame


# ==========================================
# MEMBUAT BENTUK LOVE
# ==========================================

def draw_heart(frame, x, y, size, color):

    points = []

    for t in np.linspace(0, 2 * math.pi, 80):

        px = 16 * math.sin(t) ** 3

        py = (
            13 * math.cos(t)
            - 5 * math.cos(2 * t)
            - 2 * math.cos(3 * t)
            - math.cos(4 * t)
        )

        points.append([
            int(x + px * size / 32),
            int(y - py * size / 32)
        ])

    points = np.array(points, dtype=np.int32)

    cv2.fillPoly(
        frame,
        [points],
        color,
        lineType=cv2.LINE_AA
    )


# ==========================================
# EFEK LOVE
# ==========================================

def love_effect(frame):

    h, w = frame.shape[:2]

    colors = [
        (80, 50, 255),
        (150, 100, 255),
        (200, 150, 255),
        (120, 20, 230),
        (180, 80, 255)
    ]

    # Membuat banyak love dari bawah
    for i in range(5):

        hearts.append({
            "x": random.randint(0, w),
            "y": h + 30,
            "size": random.randint(15, 65),
            "speed": random.uniform(2, 8),
            "color": random.choice(colors),
            "phase": random.uniform(0, 6.28)
        })

    overlay = frame.copy()

    for heart in hearts[:]:

        heart["y"] -= heart["speed"]

        heart["x"] += math.sin(
            time.monotonic() * 3 + heart["phase"]
        ) * 2

        draw_heart(
            overlay,
            heart["x"],
            heart["y"],
            heart["size"],
            heart["color"]
        )

        if heart["y"] < -80:
            hearts.remove(heart)

    frame = cv2.addWeighted(
        overlay, 0.85,
        frame, 0.15, 0
    )

    return frame


# ==========================================
# EFEK BACKGROUND DISKO
# ==========================================

def disco_effect(frame, rgb):

    h, w = frame.shape[:2]
    t = time.monotonic()

    # Memisahkan orang dan background
    result = segmentation.process(rgb)

    mask = result.segmentation_mask

    mask = np.clip(
        (mask - 0.3) / 0.4, 0, 1
    )

    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    mask = mask[:, :, np.newaxis]

    # Membuat background gelap
    background = np.zeros_like(frame)
    background[:] = (25, 5, 35)

    colors = [
        (255, 0, 180),
        (255, 100, 0),
        (180, 0, 255),
        (0, 255, 100),
        (0, 180, 255)
    ]

    # Lampu disko berputar
    lights = background.copy()

    for i in range(12):

        angle = t * 0.7 + i * math.pi / 6

        x = int(w / 2 + math.cos(angle) * w)
        y = int(h / 2 + math.sin(angle) * h)

        cv2.line(
            lights,
            (w // 2, h // 3),
            (x, y),
            colors[i % len(colors)],
            25,
            cv2.LINE_AA
        )

    glow = cv2.GaussianBlur(
        lights, (51, 51), 0
    )

    background = cv2.addWeighted(
        lights, 0.6,
        glow, 0.8, 0
    )

    # Membuat lampu neon bergerak
    for i in range(35):

        x = int(
            (math.sin(t * 0.6 + i * 7) + 1)
            * w / 2
        )

        y = int(
            (math.cos(t * 0.5 + i * 3) + 1)
            * h / 2
        )

        radius = int(
            10 + 8 * math.sin(t + i)
        )

        cv2.circle(
            background,
            (x, y),
            radius,
            colors[i % len(colors)],
            -1,
            cv2.LINE_AA
        )

    # Bola disko
    cx, cy = w // 2, 85
    radius = 65

    cv2.circle(
        background,
        (cx, cy),
        radius,
        (170, 170, 170),
        -1
    )

    for yy in range(-60, 61, 12):

        for xx in range(-60, 61, 12):

            if xx * xx + yy * yy < 55 ** 2:

                brightness = int(
                    140 + 100 * math.sin(
                        t * 2 + xx + yy
                    )
                )

                cv2.rectangle(
                    background,
                    (cx + xx, cy + yy),
                    (cx + xx + 9, cy + yy + 9),
                    (
                        brightness,
                        brightness,
                        brightness
                    ),
                    -1
                )

    # Menggabungkan orang dengan background disko
    output = (
        frame.astype(np.float32) * mask
        + background.astype(np.float32) * (1 - mask)
    )

    return output.astype(np.uint8)


# ==========================================
# PROGRAM UTAMA
# ==========================================

if not cap.isOpened():
    print("Kamera tidak dapat dibuka!")
    exit()

while True:

    success, frame = cap.read()

    if not success:
        break

    # Membuat kamera seperti cermin
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    gesture = detect_gesture(
        results.multi_hand_landmarks
    )

    now = time.monotonic()

    # Menstabilkan deteksi gesture
    if gesture != candidate:

        candidate = gesture
        candidate_since = now

    if gesture != "NORMAL":

        if now - candidate_since > 0.2:

            active_effect = gesture
            last_detection = now

    # Efek bertahan 3 detik setelah gesture dilepas
    if now - last_detection > 3:

        active_effect = "NORMAL"

    # Menampilkan efek sesuai gesture
    if active_effect == "RAIN":

        frame = rain_effect(frame)

    elif active_effect == "LOVE":

        frame = love_effect(frame)

    elif active_effect == "DISCO":

        frame = disco_effect(frame, rgb)

    # Reset partikel saat efek berganti
    if active_effect != "LOVE":
        hearts.clear()

    if active_effect != "RAIN":
        raindrops.clear()

    # Menampilkan hasil kamera
    cv2.imshow("Gesture Effects", frame)

    # Tekan Q atau ESC untuk keluar
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break

cap.release()
hands.close()
segmentation.close()
cv2.destroyAllWindows()
