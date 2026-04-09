import pandas as pd
from datetime import datetime

counted_ids = set()
in_count = 0
out_count = 0

def log_event(obj_name, track_id):

    data = {
        "Time": datetime.now(),
        "Object": obj_name,
        "TrackID": track_id
    }

    df = pd.DataFrame([data])

    df.to_csv(
        "logs/detections.csv",
        mode='a',
        header=False,
        index=False
    )


def count_object(track_id, cy, line_y):

    global in_count, out_count

    if track_id not in counted_ids:

        if cy < line_y:
            in_count += 1
        else:
            out_count += 1

        counted_ids.add(track_id)

    return in_count, out_count