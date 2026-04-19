import cv2, time, numpy as np
import mediapipe as mp


H = mp.solutions.hands
TIP = H.HandLandmark

ids = {
    'thumb': TIP.THUMB_TIP,
    'index': TIP.INDEX_FINGER_TIP,
    'middle': TIP.MIDDLE_FINGER_TIP,
    'ring': TIP.RING_FINGER_TIP,
    'pinky': TIP.PINKY_TIP
}

hands = H.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
draw = mp.solutions.drawing_utils

pairs = {
    "middle": ("SEPIA", "NEGATIVE"),
    "ring": ("BLUR", "GLITCH"),
    "pinky": ("EDGE", "CARTOON")
}

st = {k: 0 for k in pairs}
cur = "SEPIA"

# Separate thresholds (fixed)
DEBOUNCE_TIME = 0.6
DIST_THRESH = 0.2
CAPTURE_DELAY = 1.2
PINCH_THRESH = 30

last_action = 0
last_capture = 0
pinch_on = False

MAIN = "Gesture controlled photo app"
POP = "capture (esc to resume)"

paused = False
freeze = None

SEPIA_M = np.array([
    [0.272, 0.534, 0.131],
    [0.349, 0.686, 0.168],
    [0.393, 0.769, 0.189]
])

# Filters
def apply(img, t):
    if t == "SEPIA":
        return np.clip(cv2.transform(img, SEPIA_M), 0, 255).astype(np.uint8)
    if t == "NEGATIVE":
        return cv2.bitwise_not(img)
    if t == "BLUR":
        return cv2.GaussianBlur(img, (15, 15), 0)
    if t == "GLITCH":
        h, w = img.shape[:2]
        dx, dy = np.random.randint(-20, 20, 2)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(img, M, (w, h))
    if t == "EDGE":
        return cv2.Canny(img, 100, 200)
    if t == "CARTOON":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 9, 9
        )
        color = cv2.bilateralFilter(img, 9, 250, 250)
        return cv2.bitwise_and(color, color, mask=edges)
    return img

# Camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

cv2.namedWindow(MAIN, cv2.WINDOW_NORMAL)

# Main loop
while True:
    if paused:
        if freeze is not None:
            cv2.imshow(MAIN, freeze)

        k = cv2.waitKey(50) & 0xFF
        if k == ord('q'):
            break
        if k == 27:  # ESC
            paused = False
            pinch_on = False
            try:
                cv2.destroyWindow(POP)
            except:
                pass
        continue

    ok, img = cap.read()
    if not ok:
        break

    img = cv2.flip(img, 1)
    h, w = img.shape[:2]

    res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    now = time.time()
    captured = False

    if res.multi_hand_landmarks:
        hand = res.multi_hand_landmarks[0]
        draw.draw_landmarks(img, hand, H.HAND_CONNECTIONS)

        lm = hand.landmark
        tips = {k: (int(lm[v].x * w), int(lm[v].y * h)) for k, v in ids.items()}

        tx, ty = tips["thumb"]
        ix, iy = tips["index"]

        # Better pinch detection
        pinch = np.hypot(tx - ix, ty - iy) < PINCH_THRESH

        if pinch and not pinch_on and now - last_capture > CAPTURE_DELAY:
            pinch_on = True
            last_capture = now
            captured = True

        if not pinch and pinch_on:
            pinch_on = False

        # Filter switching
        if not pinch:
            t = next(
                (k for k in pairs
                 if abs(tx - tips[k][0]) < DIST_THRESH * w and
                    abs(ty - tips[k][1]) < DIST_THRESH * h),
                None
            )

            if t and now - last_action > DEBOUNCE_TIME:
                cur = pairs[t][0] if st[t] % 2 == 0 else pairs[t][1]
                st[t] += 1
                last_action = now
                print("Filter:", cur)

    # Apply filter
    out = apply(img, cur)

    if cur == "EDGE":
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    # Capture image
    if captured:
        name = f"capture_{int(time.time())}.png"
        cv2.imwrite(name, out)
        print("Captured:", name)

        paused, freeze = True, out.copy()
        cv2.imshow(POP, freeze)

    cv2.imshow(MAIN, out)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
