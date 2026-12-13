#!/usr/bin/env python3
import numpy as np

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


class IoUTracker:
    def __init__(self, track_iou, max_age):
        self.track_iou = track_iou
        self.max_age = max_age
        self.boxes = []
        self.last_seen = []
        self.ids = []
        self._next_id = 0

    def update(self, boxes, frame_idx):
        assigned = [None] * len(boxes)
        pairs = []
        for ti, tb in enumerate(self.boxes):
            for di, db in enumerate(boxes):
                s = iou(tb, db)
                if s >= self.track_iou:
                    pairs.append((s, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.boxes[ti] = boxes[di]
            self.last_seen[ti] = frame_idx
            assigned[di] = self.ids[ti]
        for di, box in enumerate(boxes):
            if assigned[di] is None:
                self.boxes.append(box)
                self.last_seen.append(frame_idx)
                self.ids.append(self._next_id)
                assigned[di] = self._next_id
                self._next_id += 1
        keep = [
            i for i in range(len(self.boxes))
            if frame_idx - self.last_seen[i] <= self.max_age
        ]
        self.boxes = [self.boxes[i] for i in keep]
        self.last_seen = [self.last_seen[i] for i in keep]
        self.ids = [self.ids[i] for i in keep]
        return [int(a) for a in assigned]
    
def dedup_iou(detections,cfg):
    cup_of_det = [-1] * len(detections)
    tracker = IoUTracker(cfg["track_iou"], cfg["max_age"])
    by_frame = {}
    for di, (frame_idx, *_rest) in enumerate(detections):
        by_frame.setdefault(frame_idx, []).append(di)
    for frame_idx in sorted(by_frame):
        idxs = by_frame[frame_idx]
        boxes = np.array([detections[di][2] for di in idxs])
        tids = tracker.update(boxes, frame_idx)
        for di, tid in zip(idxs, tids):
            cup_of_det[di] = tid
    cups = [
        {"pos": None, "views": 0, "det_indices": set()}
        for _ in range(tracker._next_id)
    ]
    for di, cid in enumerate(cup_of_det):
        if cid >= 0:
            cups[cid]["det_indices"].add(di)
    for cup in cups:
        cup["views"] = len({detections[di][0] for di in cup["det_indices"]})
    return cup_of_det, cups
