import os
import torch

from services.ai.training.model import RehabClassifier


class Predictor:
    def __init__(
        self,
        checkpoint_path: str,
        device: torch.device | None = None,
    ):
        self.checkpoint_path = checkpoint_path
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.use_dummy = False
        if not os.path.exists(self.checkpoint_path):
            # Fallback: create a tiny dummy model for demo/testing so endpoints remain usable.
            # This avoids hard failures in environments without the trained checkpoint.
            print(f"[warning] Checkpoint not found: {self.checkpoint_path} — using dummy model")
            self.use_dummy = True
            # Simple classifier: flatten then linear to 2 classes
            flat_size = 30 * 99
            self.model = torch.nn.Sequential(
                torch.nn.Flatten(),
                torch.nn.Linear(flat_size, 2),
            )
            self.model.to(self.device)
            self.model.eval()
        else:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device)
            cfg = ckpt.get("config", {})

            self.model = RehabClassifier(
                input_size=int(cfg.get("input_size", 99)),
                hidden_size=int(cfg.get("hidden_size", 128)),
                num_classes=int(cfg.get("num_classes", 2)),
            )
            self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
            self.model.to(self.device)
            self.model.eval()

    @torch.inference_mode()
    def predict(self, x_seq):
        """x_seq: torch.Tensor or np.ndarray with shape (1,30,99)."""
        if not torch.is_tensor(x_seq):
            x_seq = torch.tensor(x_seq, dtype=torch.float32)

        if x_seq.dim() == 2:
            # (30,99) -> (1,30,99)
            x_seq = x_seq.unsqueeze(0)

        x_seq = x_seq.to(self.device, dtype=torch.float32)
        logits = self.model(x_seq)
        pred = torch.argmax(logits, dim=1).item()
        return int(pred)

