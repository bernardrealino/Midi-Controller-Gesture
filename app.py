import cv2
import mediapipe as mp
import mido
import time

# ================= MIDI =================
MIDI_PORT = "Two Hand Camera MIDI"
midi_out = mido.open_output(
    MIDI_PORT, virtual=True, backend="mido.backends.rtmidi"
)

BASE_KEY = 60
key_offset = 0

CHORDS = {
    "I":   [0, 4, 7],
    "ii":  [2, 5, 9],
    "iii": [4, 7, 11],
    "IV":  [5, 9, 12],
    "V":   [7, 11, 14],
    "vi":  [9, 12, 16],
}

FINGER_TIPS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(1)

# ================= STATE =================
active_chord = None
chord_playing = False
right_index_up = False

raw_velocity = 80
smooth_velocity = 80

SMOOTHING_ALPHA = 0.25  # lower = smoother, higher = faster response

COOLDOWN = 0.25
last_time = 0

print("🎹 TWO HAND CAMERA MIDI (SMOOTH VELOCITY) READY")

# ================= HELPERS =================
def fingers_up(hand, label):
    lm = hand.landmark
    f = {}

    # Thumb uses X axis
    if label == "Left":
        f["thumb"] = lm[4].x > lm[3].x
    else:
        f["thumb"] = lm[4].x < lm[3].x

    # Other fingers use Y axis
    for name in ["index", "middle", "ring", "pinky"]:
        tip = FINGER_TIPS[name]
        f[name] = lm[tip].y < lm[tip - 2].y

    return f

def chord_notes(name):
    return [BASE_KEY + key_offset + n for n in CHORDS[name]]

def play_chord(name, velocity):
    for n in chord_notes(name):
        midi_out.send(mido.Message("note_on", note=n, velocity=velocity))

def stop_chord(name):
    for n in chord_notes(name):
        midi_out.send(mido.Message("note_off", note=n))

def map_velocity(y):
    # y: 0 (top) -> loud | 1 (bottom) -> soft
    vel = int((1 - y) * 127)
    return max(30, min(127, vel))

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    left_chord = None
    trigger_play = False

    if res.multi_hand_landmarks:
        for i, hand in enumerate(res.multi_hand_landmarks):
            label = res.multi_handedness[i].classification[0].label
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            f = fingers_up(hand, label)

            # ===== LEFT HAND: CHORD =====
            if label == "Left":
                if f["index"] and not any(f[x] for x in ["middle","ring","pinky","thumb"]):
                    left_chord = "I"
                elif f["index"] and f["middle"] and not any(f[x] for x in ["ring","pinky","thumb"]):
                    left_chord = "ii"
                elif f["index"] and f["middle"] and f["ring"] and not any(f[x] for x in ["pinky","thumb"]):
                    left_chord = "iii"
                elif f["index"] and f["middle"] and f["ring"] and f["pinky"] and not f["thumb"]:
                    left_chord = "IV"
                elif all(f.values()):
                    left_chord = "V"
                elif f["thumb"] and not any(f[x] for x in ["index","middle","ring","pinky"]):
                    left_chord = "vi"

            # ===== RIGHT HAND: VELOCITY + TRIGGER =====
            if label == "Right":
                index_y = hand.landmark[8].y

                raw_velocity = map_velocity(index_y)

                # Exponential smoothing
                smooth_velocity = int(
                    SMOOTHING_ALPHA * raw_velocity +
                    (1 - SMOOTHING_ALPHA) * smooth_velocity
                )

                index_up = f["index"]

                if index_up and not right_index_up:
                    trigger_play = True

                right_index_up = index_up

    now = time.time()

    if left_chord:
        active_chord = left_chord

    if active_chord and trigger_play and not chord_playing and now - last_time > COOLDOWN:
        play_chord(active_chord, smooth_velocity)
        chord_playing = True
        last_time = now
        print(f"PLAY {active_chord} vel={smooth_velocity}")

    if chord_playing and not right_index_up:
        stop_chord(active_chord)
        chord_playing = False
        print("STOP")

    # ===== UI =====
    cv2.putText(
        frame,
        f"Chord: {active_chord or '-'}  Key: {BASE_KEY + key_offset}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0,255,0),
        2
    )
    cv2.putText(
        frame,
        f"Velocity: {smooth_velocity}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,0),
        2
    )

    cv2.imshow("Two Hand Camera MIDI", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == 27:
        break
    elif k == ord("z"):
        key_offset -= 1
    elif k == ord("x"):
        key_offset += 1
    elif k == ord("c"):
        key_offset = 0

cap.release()
cv2.destroyAllWindows()
midi_out.close()
