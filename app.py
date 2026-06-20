"""
NPC 猜拳遊戲
=====================
流程：
    前置.mp4 → 猜拳.mp4(倒數，期間用鏡頭辨識玩家手勢) → NPC出拳影片(石頭/剪刀/布隨機)
    → 判斷勝負 → 玩家贏播 輸了.mp4 / 玩家輸播 贏了.mp4 或 贏了2.mp4(隨機) / 平手重播 猜拳.mp4

操作：
    python3 test.py
    遊戲全程不需要按鍵，影片播完會自動接續。
    若想中途離開，按 q。

需求套件：
    pip install opencv-python mediapipe
"""

import cv2
import mediapipe as mp
import random
import os
import sys
import pygame

# ====== 路徑設定（支援 PyInstaller 打包後執行）======
def resource_path(*relative_parts):
    """打包成執行檔後，影片會被放進 sys._MEIPASS 暫存資料夾；
    沒打包時（直接 python3 跑）則用程式所在資料夾。"""
    if getattr(sys, "_MEIPASS", None):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, *relative_parts)

VIDEO_DIR = resource_path("assets")
BGM_PATH = os.path.join(VIDEO_DIR, "BGM.mp3")
CAMERA_INDEX = 1  # 依你機器確認過 /dev/video1 才是真實鏡頭

VIDEOS = {
    "intro": os.path.join(VIDEO_DIR, "前置.mp4"),
    "countdown": os.path.join(VIDEO_DIR, "猜拳.mp4"),
    "rock": os.path.join(VIDEO_DIR, "石頭.mp4"),
    "scissors": os.path.join(VIDEO_DIR, "剪刀.mp4"),
    "paper": os.path.join(VIDEO_DIR, "布.mp4"),
    "win": [os.path.join(VIDEO_DIR, "贏了.mp4"), os.path.join(VIDEO_DIR, "贏了2.mp4")],  # NPC 贏
    "lose": os.path.join(VIDEO_DIR, "輸了.mp4"),  # NPC 輸
}

WINDOW_NAME = "猜拳對戰"

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles
FINGER_TIPS = [4, 8, 12, 16, 20]

CHOICES = ["rock", "scissors", "paper"]
CHOICE_LABEL = {"rock": "石頭", "scissors": "剪刀", "paper": "布"}

# 玩家手勢辨識結果 -> 對應到 rock/scissors/paper 的 key
GESTURE_MAP = {
    "石頭 Rock": "rock",
    "剪刀 Scissors": "scissors",
    "布 Paper": "paper",
}


# ---------- 手勢辨識（沿用先前的規則式判斷） ----------
def finger_is_open(landmarks, tip_id, handedness_label):
    if tip_id == 4:
        if handedness_label == "Right":
            return landmarks[tip_id].x < landmarks[tip_id - 1].x
        else:
            return landmarks[tip_id].x > landmarks[tip_id - 1].x
    else:
        return landmarks[tip_id].y < landmarks[tip_id - 2].y


def classify_gesture(landmarks, handedness_label):
    fingers_open = [finger_is_open(landmarks, tip, handedness_label) for tip in FINGER_TIPS]
    open_count = sum(fingers_open)
    thumb, index, middle, ring, pinky = fingers_open

    if open_count == 0:
        return "石頭 Rock"
    if open_count >= 4:
        return "布 Paper"
    if index and middle and not ring and not pinky:
        return "剪刀 Scissors"
    return None  # 不確定 / 過渡動作


# ---------- 播放影片（無聲，純畫面） ----------
def play_video(path, window_name=WINDOW_NAME, loop=False):
    """播放一支影片直到結束。回傳 False 代表使用者按了 q 要離開遊戲。"""
    if not os.path.exists(path):
        print(f"⚠️ 找不到影片檔案：{path}（跳過）")
        return True

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    delay = max(1, int(1000 / fps))

    while True:
        ok, frame = cap.read()
        if not ok:
            if loop:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break

        cv2.imshow(window_name, frame)
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            cap.release()
            return False

    cap.release()
    return True


# ---------- 倒數期間用鏡頭辨識玩家手勢 ----------
def capture_player_gesture(countdown_video_path, camera_index=CAMERA_INDEX):
    """
    一邊播放倒數影片，一邊用鏡頭擷取玩家手勢，並在畫面上疊加倒數數字(3→2→1)。
    取「倒數影片播放期間，最後一次成功辨識到的手勢」當作玩家最終出拳。
    若全程都沒辨識到，回傳 None。
    """
    video_cap = cv2.VideoCapture(countdown_video_path)
    cam_cap = cv2.VideoCapture(camera_index)

    if not cam_cap.isOpened():
        print("⚠️ 無法開啟攝影機，無法辨識玩家手勢")
        video_cap.release()
        return None

    fps = video_cap.get(cv2.CAP_PROP_FPS) or 30
    delay = max(1, int(1000 / fps))
    total_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    last_gesture = None
    frame_idx = 0

    with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:
        while True:
            ok, frame = video_cap.read()
            if not ok:
                break

            cam_ok, cam_frame = cam_cap.read()
            if cam_ok:
                cam_frame = cv2.flip(cam_frame, 1)
                rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                if result.multi_hand_landmarks:
                    hand_landmarks = result.multi_hand_landmarks[0]
                    handedness = result.multi_handedness[0].classification[0].label
                    gesture_text = classify_gesture(hand_landmarks.landmark, handedness)
                    if gesture_text in GESTURE_MAP:
                        last_gesture = GESTURE_MAP[gesture_text]

            # 依目前播放進度，把整支倒數影片平分成 3 段，顯示 3 -> 2 -> 1
            progress = frame_idx / total_frames  # 0.0 ~ 1.0
            if progress < 1 / 3:
                countdown_num = "3"
            elif progress < 2 / 3:
                countdown_num = "2"
            else:
                countdown_num = "1"

            display_frame = frame.copy()
            h, w = display_frame.shape[:2]

            # 大數字置中偏上，加陰影讓文字在各種背景下都清楚
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 6
            thickness = 10
            text_size = cv2.getTextSize(countdown_num, font, font_scale, thickness)[0]
            text_x = (w - text_size[0]) // 2
            text_y = h // 3

            cv2.putText(display_frame, countdown_num, (text_x + 4, text_y + 4),
                        font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)  # 陰影
            cv2.putText(display_frame, countdown_num, (text_x, text_y),
                        font, font_scale, (0, 255, 255), thickness, cv2.LINE_AA)  # 主文字

            if last_gesture:
                cv2.putText(
                    display_frame,
                    f"偵測到: {CHOICE_LABEL[last_gesture]}",
                    (20, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(WINDOW_NAME, display_frame)
            if cv2.waitKey(delay) & 0xFF == ord("q"):
                last_gesture = "QUIT"
                break

            frame_idx += 1

    video_cap.release()
    cam_cap.release()
    return last_gesture


# ---------- 勝負判斷 ----------
def judge(player, npc):
    """回傳 'player' / 'npc' / 'draw'"""
    if player == npc:
        return "draw"
    beats = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
    if beats[player] == npc:
        return "player"
    return "npc"


# ---------- 主遊戲流程 ----------
def play_round():
    # 1. 前置
    if not play_video(VIDEOS["intro"]):
        return False

    # 2. 猜拳倒數，期間辨識玩家手勢
    player_choice = capture_player_gesture(VIDEOS["countdown"])

    if player_choice == "QUIT":
        return False

    if player_choice is None:
        print("沒有偵測到有效手勢，重新這一回合")
        return True  # 繼續下一輪（等同重播猜拳）

    # 3. NPC 隨機出拳
    npc_choice = random.choice(CHOICES)
    print(f"玩家出: {CHOICE_LABEL[player_choice]}　NPC出: {CHOICE_LABEL[npc_choice]}")

    if not play_video(VIDEOS[npc_choice]):
        return False

    # 4. 判斷勝負並播放對應影片
    result = judge(player_choice, npc_choice)

    if result == "draw":
        print("平手，重新猜拳")
        return True  # 回到迴圈重播 intro+countdown
    elif result == "player":
        print("玩家贏，NPC輸了")
        if not play_video(VIDEOS["lose"]):
            return False
    else:
        print("NPC贏，玩家輸了")
        win_video = random.choice(VIDEOS["win"])
        if not play_video(win_video):
            return False

    return True


def start_bgm():
    if not os.path.exists(BGM_PATH):
        print(f"⚠️ 找不到背景音樂：{BGM_PATH}（跳過，遊戲照常進行）")
        return
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(BGM_PATH)
        pygame.mixer.music.play(loops=-1)  # 無限循環播放
    except Exception as e:
        print(f"⚠️ BGM 播放失敗：{e}")


def main():
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    start_bgm()
    try:
        while True:
            keep_going = play_round()
            if not keep_going:
                break
    finally:
        cv2.destroyAllWindows()
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()


if __name__ == "__main__":
    main()
