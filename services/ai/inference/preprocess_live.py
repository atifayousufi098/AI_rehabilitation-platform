import numpy as np


def landmarks_to_feature_vector(landmarks, seq_len: int = 30, feature_dim: int = 99):
    """Convert pose landmarks to a single feature vector frame.

    Expected feature_dim=99 => 33 landmarks * 3 coords.

    Returns:
        np.ndarray shape (seq_len, feature_dim) ready for model.
        If landmarks is missing, returns None.
    """
    if landmarks is None:
        return None

    arr = np.asarray(landmarks, dtype=np.float32)  # [33,3]
    if arr.shape != (33, 3):
        raise ValueError(f"Expected landmarks shape (33,3), got {arr.shape}")

    flat = arr.reshape(-1)  # [99]
    if flat.shape[0] != feature_dim:
        raise ValueError(f"Expected feature_dim={feature_dim}, got {flat.shape[0]}")

    # Make a (seq_len, feature_dim) tensor by repeating the latest frame.
    # This is real inference logic for single-frame landmarks.
    out = np.repeat(flat[None, :], repeats=seq_len, axis=0)
    return out

