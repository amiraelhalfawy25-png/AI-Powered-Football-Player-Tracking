"""Unsupervised team assignment from jersey colour (KMeans in Lab space)."""
import cv2
import numpy as np
from sklearn.cluster import KMeans


def _lab(rgb):
    arr = np.clip(rgb, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)


def assign_teams(df, k=2, min_frames=10):
    """Adds a `team` column (0/1, -1 = unknown/ball). Colour is aggregated per track (median)
    so one bad frame cannot flip a player's team."""
    df = df.copy()
    df["team"] = -1
    p = df[(df.cls == "player") & df.r.notna() & (df.track_id >= 0)]
    if p.empty:
        return df
    per_track = p.groupby("track_id")[["r", "g", "b"]].median()
    long = p.groupby("track_id").size() >= min_frames
    if long.sum() < k:
        return df
    km = KMeans(k, n_init=10, random_state=0).fit(_lab(per_track[long].values))
    labels = km.predict(_lab(per_track.values))
    mapping = dict(zip(per_track.index, labels))
    mask = df.cls == "player"
    df.loc[mask, "team"] = df.loc[mask, "track_id"].map(mapping).fillna(-1).astype(int)
    return df
