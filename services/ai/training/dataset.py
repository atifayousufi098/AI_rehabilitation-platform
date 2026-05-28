import os
import numpy as np
import torch
from torch.utils.data import Dataset


class RehabDataset(Dataset):
    """Loads rehab sequence samples from datasets/processed/*.npy.

    Expected .npy structure (allow_pickle=True):
        [ {"x": np.array(30,99), "y": int}, ... ]

    Returns:
        x: FloatTensor [seq_len, feature_dim]
        y: LongTensor []
    """

    def __init__(
        self,
        processed_dir: str,
        seq_len: int = 30,
        feature_dim: int = 99,
    ):
        super().__init__()

        self.seq_len = seq_len
        self.feature_dim = feature_dim

        if not os.path.isdir(processed_dir):
            raise FileNotFoundError(
                f"Processed dataset directory not found: {processed_dir}"
            )

        npy_files = [
            os.path.join(processed_dir, f)
            for f in os.listdir(processed_dir)
            if f.lower().endswith(".npy")
        ]
        npy_files.sort()

        if not npy_files:
            raise FileNotFoundError(
                f"No .npy files found in processed directory: {processed_dir}"
            )

        xs = []
        ys = []

        for path in npy_files:
            payload = np.load(path, allow_pickle=True)
            # Expected: numpy object array containing a Python list
            # but allow_pickle returns whatever was saved.
            # Normalize to list.
            if isinstance(payload, np.ndarray) and payload.dtype == object:
                records = payload.tolist()
            elif isinstance(payload, (list, tuple)):
                records = payload
            else:
                # If the .npy was saved as a dict or other structure, it's not compliant.
                raise ValueError(
                    f"Unsupported dataset format in {path}. Expected list of dicts with keys 'x' and 'y'."
                )

            for rec in records:
                if not isinstance(rec, dict):
                    raise ValueError(f"Invalid record type in {path}: {type(rec)}")
                if "x" not in rec or "y" not in rec:
                    raise ValueError(f"Missing keys 'x'/'y' in record from {path}")

                x = np.asarray(rec["x"], dtype=np.float32)
                y = int(rec["y"])

                if x.shape != (self.seq_len, self.feature_dim):
                    raise ValueError(
                        f"Invalid x shape in {path}. Expected {(self.seq_len, self.feature_dim)}, got {x.shape}"
                    )
                if y not in (0, 1):
                    raise ValueError(f"Invalid label y in {path}. Expected 0/1, got {y}")

                xs.append(x)
                ys.append(y)

        self.X = torch.from_numpy(np.stack(xs, axis=0)).float()  # [N, 30, 99]
        self.y = torch.tensor(ys, dtype=torch.long)  # [N]

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_default_processed_dir() -> str:
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    return os.path.join(base_dir, "datasets", "processed")

