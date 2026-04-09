import cv2
from collections import defaultdict

track_history = defaultdict(list)

def draw_tracks(frame, track_id, box):
    x1, y1, x2, y2 = map(int, box)

    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)

    track = track_history[track_id]
    track.append((cx, cy))

    if len(track) > 30:
        track.pop(0)

    for i in range(1, len(track)):
        cv2.line(frame, track[i-1], track[i], (0,255,255), 2)

    return cx, cy