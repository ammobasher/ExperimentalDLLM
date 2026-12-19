import torch
import numpy as np
import os

class CachedDataLoader:
    """Fast data loader from pre-cached npz files."""
    
    def __init__(self, cache_dir, device):
        self.device = device
        self.step = 0
        
        # Load text cache
        text_path = os.path.join(cache_dir, "text_cache.npz")
        if os.path.exists(text_path):
            print(f">> Loading text cache from {text_path}...")
            data = np.load(text_path)
            self.text_batches = data['batches']  # [N, B, SeqLen]
            self.n_text_steps = len(self.text_batches)
            print(f"   Loaded {self.n_text_steps} text batches")
        else:
            raise FileNotFoundError(f"Text cache not found: {text_path}")
        
        # Load vision cache
        vision_path = os.path.join(cache_dir, "vision_cache.npz")
        if os.path.exists(vision_path):
            print(f">> Loading vision cache from {vision_path}...")
            data = np.load(vision_path)
            self.vision_latents = data['latents']  # [N, B, C, H, W]
            self.vision_input_ids = data['input_ids']  # [N, B, SeqLen]
            self.n_vision_steps = len(self.vision_latents)
            self.has_vision = True
            print(f"   Loaded {self.n_vision_steps} vision batches")
        else:
            print(f"   Vision cache not found, using text-only mode")
            self.has_vision = False
    
    def get_train_batch(self):
        """Get multimodal training batch (inner loop)."""
        idx = self.step % self.n_vision_steps if self.has_vision else 0
        
        if self.has_vision:
            latents = torch.from_numpy(self.vision_latents[idx]).float().to(self.device)
            input_ids = torch.from_numpy(self.vision_input_ids[idx]).long().to(self.device)
        else:
            latents = None
            input_ids = torch.from_numpy(self.text_batches[self.step % self.n_text_steps]).long().to(self.device)
        
        return input_ids, latents
    
    def get_val_batch(self):
        """Get text validation batch (outer loop)."""
        # Use different indices for validation
        idx = (self.step + self.n_text_steps // 2) % self.n_text_steps
        return torch.from_numpy(self.text_batches[idx]).long().to(self.device)
    
    def advance(self):
        self.step += 1
