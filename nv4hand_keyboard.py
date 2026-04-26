import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import webbrowser

# ─── SETTINGS ────────────────────────────────────────────────────────────────
CAMERA_INDEX        = 0
SCREEN_W, SCREEN_H  = pyautogui.size()
CLICK_COOLDOWN      = 0.4
HOLD_TO_SELECT      = 0.4
MOUSE_SMOOTHING     = 4
DETECTION_CONF      = 0.85
TRACKING_CONF       = 0.75
KEY_COOLDOWN        = 0.35
KEY_HOLD_REPEAT     = 1.1
KEY_REPEAT_RATE     = 0.08
ZONE_COOLDOWN       = 0.2
RC_HOLD_TIME        = 0.6    # under = single right click, over = hold right click
TWITTER_HOLD_TIME   = 0.5    # hold middle finger down alone to open twitter
TWITTER_URL         = "https://trainjazz.com"
# ─────────────────────────────────────────────────────────────────────────────

pyautogui.FAILSAFE = False
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

ROWS = [
    list("`1234567890-="),
    ["BKSP"],
    list("qwertyuiop[]\\"),
    list("asdfghjkl;'"),
    ["ENTR"],
    list("zxcvbnm,./"),
    ["SPACE"],
]
SPECIAL_KEYS = {
    "SPACE": "space",
    "BKSP":  "backspace",
    "ENTR":  "return",
    "TAB":   "tab",
}
FINGER_TIPS  = [8, 12, 16, 20]
FINGER_PIPS  = [6, 10, 14, 18]
FINGER_MCPS  = [5,  9, 13, 17]

def build_key_zones(fw, fh):
    zones    = []
    key_h    = fh // 9
    y_base   = fh // 3
    y_offs   = [y_base + key_h * i for i in range(len(ROWS))]
    max_cols = max(len(r) for r in ROWS)
    for ri, row in enumerate(ROWS):
        if row in (["SPACE"], ["ENTR"], ["BKSP"]):
            label = row[0]
            x1    = fw // 6
            x2    = fw * 5 // 6
            zones.append((label, x1, y_offs[ri], x2, y_offs[ri] + key_h))
        else:
            kw      = fw // max_cols
            x_start = (fw - kw * len(row)) // 2
            for ci, key in enumerate(row):
                x1 = x_start + ci * kw
                zones.append((key, x1, y_offs[ri], x1+kw, y_offs[ri]+key_h))
    return zones

def get_angle(a, b, c):
    v1    = np.array([a.x-b.x, a.y-b.y])
    v2    = np.array([c.x-b.x, c.y-b.y])
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))

def finger_bent(lm, tip, mid, base, min_bend=40):
    return (180 - get_angle(lm[tip], lm[mid], lm[base])) > min_bend

def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y

def is_fist(lm):
    """All 4 fingers curled — tips clearly below their PIPs."""
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if lm[tip].y < lm[pip].y - 0.02:
            return False
    return True

def is_quiet_coyote(lm):
    """
    Index up, pinky up, middle AND ring bent 90 degrees.
    Stricter — checks spread between index and pinky too.
    """
    index_up  = lm[8].y  < lm[6].y
    pinky_up  = lm[20].y < lm[18].y
    middle_90 = lm[12].y > lm[9].y
    ring_90   = lm[16].y > lm[13].y
    # index and pinky should both be clearly up — not just barely
    index_clearly_up = lm[8].y < lm[5].y   # tip above MCP
    pinky_clearly_up = lm[20].y < lm[17].y  # tip above MCP
    # middle and ring must be clearly down past their MCPs
    middle_clearly_down = lm[12].y > lm[9].y + 0.03
    ring_clearly_down   = lm[16].y > lm[13].y + 0.03
    return (index_up and pinky_up and middle_90 and ring_90
            and index_clearly_up and pinky_clearly_up
            and middle_clearly_down and ring_clearly_down)

def is_middle_only(lm):
    """
    Only middle finger up, everything else down —
    used for twitter shortcut.
    """
    middle_up = finger_up(lm, 12, 10)
    index_dn  = not finger_up(lm, 8,  6)
    ring_dn   = not finger_up(lm, 16, 14)
    pinky_dn  = not finger_up(lm, 20, 18)
    return middle_up and index_dn and ring_dn and pinky_dn

def is_pointing(lm):
    """
    Only index up — explicitly require pinky is also DOWN
    so it never conflicts with coyote.
    """
    index_up  = lm[8].y  < lm[6].y
    mid_dn    = lm[12].y > lm[10].y
    ring_dn   = lm[16].y > lm[14].y
    pinky_dn  = lm[20].y > lm[18].y   # pinky must be down
    return index_up and mid_dn and ring_dn and pinky_dn

def all_fingers_up(lm):
    return all(lm[t].y < lm[p].y for t, p in zip(FINGER_TIPS, FINGER_PIPS))

def is_valid_hand(lm, fw, fh):
    xs = [p.x for p in lm]; ys = [p.y for p in lm]
    return (max(xs)-min(xs))*fw > 60 and (max(ys)-min(ys))*fh > 60

def get_bent_fingers(lm):
    sets = [(8,7,6),(12,11,10),(16,15,14),(20,19,18)]
    return [i for i,(tip,mid,base) in enumerate(sets)
            if get_angle(lm[tip], lm[mid], lm[base]) < 135]

def get_hand_label(handedness):
    label = handedness.classification[0].label.lower()
    return "right" if label == "left" else "left"

def draw_keyboard(frame, zones, active_keys):
    overlay = frame.copy()
    for (key, x1, y1, x2, y2) in zones:
        color = (60, 180, 60) if key in active_keys else (40, 40, 60)
        cv2.rectangle(overlay, (x1+1,y1+1), (x2-1,y2-1), color, -1)
        cv2.rectangle(overlay, (x1,y1), (x2,y2), (180,180,200), 1)
        label  = key if len(key)==1 else key[:4]
        fsc    = 0.32 if len(key)>1 else 0.42
        tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fsc, 1)[0]
        cv2.putText(overlay, label,
                    (x1+(x2-x1-tw)//2, y1+(y2-y1+th)//2),
                    cv2.FONT_HERSHEY_SIMPLEX, fsc, (220,220,220), 1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

def draw_hud(frame, mode, gesture, scroll_on, selecting, rc_held):
    lines = [
        f"MODE: {'KEYBOARD' if mode=='keyboard' else 'MOUSE'}  [K to switch]",
        f"Gesture: {gesture}",
        f"Selecting:{'ON' if selecting else 'off'}  "
        f"R-hold:{'ON' if rc_held else 'off'}  "
        f"Scroll:{'ON' if scroll_on else 'off'}",
        "Point=move  Fist=click/select  Coyote=right click",
        "[L/R]=mouse hand  Q/ESC=quit",
    ]
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 22+i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,255,200), 1)

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    hands_mouse = mp_hands.Hands(
        static_image_mode=False, max_num_hands=1,
        min_detection_confidence=DETECTION_CONF,
        min_tracking_confidence=TRACKING_CONF)
    hands_kb = mp_hands.Hands(
        static_image_mode=False, max_num_hands=2,
        min_detection_confidence=DETECTION_CONF,
        min_tracking_confidence=TRACKING_CONF)

    mode             = "mouse"
    mouse_hand       = "right"
    mouse_history    = []
    smooth_x         = SCREEN_W // 2
    smooth_y         = SCREEN_H // 2

    # left click / select state
    was_fist         = False
    fist_start       = 0.0
    is_selecting     = False
    last_lc_release  = 0.0

    # right click state
    was_coyote       = False
    coyote_start     = 0.0
    rc_held          = False
    last_rc_release  = 0.0

    # twitter shortcut state
    was_middle       = False
    middle_start     = 0.0
    twitter_opened   = False

    scroll_active    = False
    current_gesture  = "none"

    # keyboard state
    key_last_press   = {}
    key_held_since   = {}
    zone_last_press  = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera not found!")
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        detector = hands_kb if mode == "keyboard" else hands_mouse
        results  = detector.process(rgb)

        key_zones       = build_key_zones(w, h)
        active_keys     = set()
        scroll_active   = False
        current_gesture = "none"

        if results.multi_hand_landmarks:
            handedness_list = results.multi_handedness or []

            for idx, hand_lm in enumerate(results.multi_hand_landmarks):
                lm = hand_lm.landmark

                if not is_valid_hand(lm, w, h):
                    continue

                hand_label = "right"
                if idx < len(handedness_list):
                    hand_label = get_hand_label(handedness_list[idx])

                mp_draw.draw_landmarks(
                    frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(100,220,100), thickness=1, circle_radius=2),
                    mp_draw.DrawingSpec(color=(50,150,50), thickness=1))

                ix  = int(lm[8].x * w)
                iy  = int(lm[8].y * h)
                now = time.time()

                # ── MOUSE MODE ────────────────────────────────────────────
                if mode == "mouse":
                    fist     = is_fist(lm)
                    coyote   = is_quiet_coyote(lm)
                    wave     = all_fingers_up(lm)
                    pointing = is_pointing(lm)
                    middle   = is_middle_only(lm)

                    if is_selecting:     current_gesture = "SELECTING"
                    elif rc_held:        current_gesture = "R-HOLDING"
                    elif fist:           current_gesture = "FIST (left)"
                    elif coyote:         current_gesture = "COYOTE (right)"
                    elif middle:         current_gesture = "MIDDLE (twitter)"
                    elif wave:           current_gesture = "WAVE (scroll)"
                    elif pointing:       current_gesture = "POINTING (move)"
                    else:                current_gesture = "..."

                    # ── scroll ────────────────────────────────────────────
                    if wave:
                        mouse_history.append((ix, iy))
                        if len(mouse_history) > 8:
                            mouse_history.pop(0)
                        if len(mouse_history) >= 5:
                            dx = mouse_history[-1][0] - mouse_history[-5][0]
                            dy = mouse_history[-1][1] - mouse_history[-5][1]
                            if np.hypot(dx, dy) > 15:
                                scroll_active = True
                                if abs(dy) > abs(dx):
                                    pyautogui.scroll(85 if dy < 0 else -85)
                                else:
                                    pyautogui.hscroll(85 if dx > 0 else -85)
                    else:
                        mouse_history.clear()

                    # ── twitter shortcut — middle finger only ─────────────
                    if middle and not fist and not coyote:
                        if not was_middle:
                            middle_start  = now
                            was_middle    = True
                            twitter_opened = False
                        elif (now - middle_start > TWITTER_HOLD_TIME
                                and not twitter_opened):
                            webbrowser.open(TWITTER_URL)
                            twitter_opened = True
                    else:
                        was_middle = False

                    # ── left click / select — fist ────────────────────────
                    if fist and not scroll_active:
                        if not was_fist:
                            fist_start = now
                            was_fist   = True
                        fist_dur = now - fist_start
                        if fist_dur >= HOLD_TO_SELECT and not is_selecting:
                            pyautogui.mouseDown(button='left')
                            is_selecting = True
                    else:
                        if was_fist:
                            if is_selecting:
                                pyautogui.mouseUp(button='left')
                                is_selecting = False
                            else:
                                if now - last_lc_release > CLICK_COOLDOWN:
                                    pyautogui.click()
                                    last_lc_release = now
                        was_fist = False

                    # ── right click / hold — quiet coyote ─────────────────
                    if coyote and not fist and not scroll_active:
                        if not was_coyote:
                            coyote_start = now
                            was_coyote   = True
                        coyote_dur = now - coyote_start
                        # held long enough — start right hold
                        if coyote_dur >= RC_HOLD_TIME and not rc_held:
                            pyautogui.mouseDown(button='right')
                            rc_held = True
                    else:
                        if was_coyote:
                            if rc_held:
                                # release right hold
                                pyautogui.mouseUp(button='right')
                                rc_held = False
                                last_rc_release = now
                            else:
                                # quick coyote = single right click
                                if now - last_rc_release > CLICK_COOLDOWN:
                                    pyautogui.click(button='right')
                                    last_rc_release = now
                        was_coyote = False

                    # ── cursor always follows index tip ───────────────────
                    if not scroll_active:
                        target_x = int(lm[8].x * SCREEN_W)
                        target_y = int(lm[8].y * SCREEN_H)
                        smooth_x += (target_x - smooth_x) // MOUSE_SMOOTHING
                        smooth_y += (target_y - smooth_y) // MOUSE_SMOOTHING
                        pyautogui.moveTo(smooth_x, smooth_y)

                    tip_color = (0,80,255) if is_selecting else (
                                 (0,0,255) if rc_held else (0,200,255))
                    cv2.circle(frame, (ix,iy), 10, tip_color, 2)
                    cv2.circle(frame, (ix,iy),  3, tip_color, -1)

                # ── KEYBOARD MODE ─────────────────────────────────────────
                elif mode == "keyboard":
                    bent = get_bent_fingers(lm)

                    for fi in bent:
                        fx  = int(lm[FINGER_TIPS[fi]].x * w)
                        fy  = int(lm[FINGER_TIPS[fi]].y * h)
                        cv2.circle(frame, (fx,fy), 12, (0,255,100), 2)

                        for zone_idx, (key, x1, y1, x2, y2) in enumerate(key_zones):
                            if x1 <= fx <= x2 and y1 <= fy <= y2:
                                active_keys.add(key)
                                press_id   = f"{hand_label}_{fi}_{key}"
                                zone_id    = zone_idx
                                last_key   = key_last_press.get(press_id, 0)
                                last_zone  = zone_last_press.get(zone_id, 0)

                                if press_id not in key_held_since:
                                    key_held_since[press_id] = now

                                held_dur        = now - key_held_since[press_id]
                                time_since_key  = now - last_key
                                time_since_zone = now - last_zone

                                if (time_since_key > KEY_COOLDOWN
                                        and time_since_zone > ZONE_COOLDOWN
                                        and held_dur < KEY_HOLD_REPEAT):
                                    pyautogui.press(SPECIAL_KEYS.get(key, key.lower()))
                                    key_last_press[press_id] = now
                                    zone_last_press[zone_id] = now
                                elif (held_dur >= KEY_HOLD_REPEAT
                                        and time_since_key > KEY_REPEAT_RATE):
                                    pyautogui.press(SPECIAL_KEYS.get(key, key.lower()))
                                    key_last_press[press_id] = now
                                    zone_last_press[zone_id] = now
                                break
                        else:
                            for k in list(key_held_since.keys()):
                                if k.startswith(f"{hand_label}_{fi}_"):
                                    del key_held_since[k]

        if mode == "keyboard":
            draw_keyboard(frame, key_zones, active_keys)
        draw_hud(frame, mode, current_gesture,
                 scroll_active, is_selecting, rc_held)

        cv2.imshow("Hand Keyboard + Mouse", frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break
        elif k == ord('k'):
            mode = "keyboard" if mode == "mouse" else "mouse"
            mouse_history.clear()
            key_held_since.clear()
        elif k == ord('l'):
            mouse_hand = "left"
            mouse_history.clear()
        elif k == ord('r'):
            mouse_hand = "right"
            mouse_history.clear()

    hands_mouse.close()
    hands_kb.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()