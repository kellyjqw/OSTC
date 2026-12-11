''' usage:
dataset = HowToChangeDataLoader(split="train")   # or split="test"
dataloader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=custom_collate)
for batch in dataloader:
    batch["frames"]   # (B, T, C, H, W), zero-padded to the longest video in the batch
    batch["labels"]   # (B, T), 0 = background, 1 = initial/transitioning, 2 = end, -1 = padding
    batch["lengths"]  # (B,), number of valid frames per video
'''

import ast
import torch
from torchvision.io import read_video
import pandas as pd
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import os


class HowToChangeDataLoader(Dataset):
    def __init__(self, split='train'):
        self.base_path = "data_samples"
        self.video_path = os.path.join(self.base_path, "clips_cropped")
        self.split = split
        csv_path = os.path.join(self.base_path, f"{self.split}.csv")

        if not os.path.exists(csv_path):
             print(f"Warning: {csv_path} not found.")
             self.annotations = pd.DataFrame(columns=["video_name", "initial_state", "transitioning_state", "end_state", "osc"])
        else:
            self.annotations = pd.read_csv(csv_path)

            def safe_eval(x):
                try:
                    return ast.literal_eval(x) if isinstance(x, str) else x
                except:
                    return []

            for col in ["initial_state", "transitioning_state", "end_state"]:
                if col in self.annotations.columns:
                    self.annotations[col] = self.annotations[col].apply(safe_eval)
                else:
                    self.annotations[col] = [[] for _ in range(len(self.annotations))]

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        row = self.annotations.iloc[idx]
        video_name = row["video_name"]
        osc = row["osc"]
        duration = row["duration"]

        init_intervals = row["initial_state"] if isinstance(row["initial_state"], list) else []
        trans_intervals = row["transitioning_state"] if isinstance(row["transitioning_state"], list) else []
        end_intervals = row["end_state"] if isinstance(row["end_state"], list) else []

        video_file = os.path.join(self.video_path, f"{video_name}.mp4")

        if not os.path.exists(video_file):
             print("cannot fine video", video_file)
             return {
                 "valid": False, "osc": osc,
                 "frames": torch.zeros(1), "labels": torch.zeros(1),
                 "video_name": video_name
             }

        video, _, info = read_video(video_file, pts_unit="sec")
        frames = video.permute(0, 3, 1, 2)
        fps = frames.shape[0] / duration

        labels = []
        num_frames = frames.shape[0]
        for i in range(num_frames):
            t = i / fps
            label = 0
            if any((t >= s) and (t <= e) for (s, e) in trans_intervals):
                label = 1
            if any((t >= s) and (t <= e) for (s, e) in init_intervals):
                label = 1
            if any((t >= s) and (t <= e) for (s, e) in end_intervals):
                label = 2
            labels.append(label)

        labels = torch.tensor(labels, dtype=torch.long)

        return {
            "valid": True,
            "fps": fps,
            "frames": frames,
            "labels": labels,
            "osc": osc,
            "duration": duration,
            "video_name": video_name,
            "is_novel": row["is_novel_osc"]

        }

def custom_collate(batch):
    batch = [b for b in batch if b["valid"]]
    if len(batch) == 0:
        return None

    max_t = max([b["frames"].shape[0] for b in batch])

    padded_frames = []
    padded_labels = []
    lengths = []
    oscs = []
    fps = []
    durations = []
    video_names = []
    is_novel = []

    for b in batch:
        t = b["frames"].shape[0]
        lengths.append(t)
        oscs.append(b["osc"])
        p_frame = torch.zeros(max_t, 3, 224, 224)
        p_frame[:t] = b["frames"]
        padded_frames.append(p_frame)
        p_label = torch.full((max_t,), -1, dtype=torch.long)
        p_label[:t] = b["labels"]
        padded_labels.append(p_label)
        fps.append(b["fps"])
        durations.append(b["duration"])
        video_names.append(b["video_name"])
        is_novel.append(b["is_novel"])

    return {
        "frames": torch.stack(padded_frames),
        "labels": torch.stack(padded_labels),
        "lengths": torch.tensor(lengths),
        "osc": oscs, 
        "fps": fps,
        "durations":  durations, 
        "video_names": video_names,
        "is_novel": is_novel
    }
