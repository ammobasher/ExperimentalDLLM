"""
Training script for Episodic-Centric Small Language Model.

This script demonstrates the novel training approach:
1. Pre-train base model (optional, can load pretrained)
2. Freeze model weights
3. Personalize via episodic memory only
4. Trigger sleep consolidation when memory fills
5. Zero catastrophic forgetting

Usage:
    python train_episodic.py --config small --mode personalize
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import time
from pathlib import Path
import os

from src.model import PCModel
from src.config import Config, ConfigSmall, ConfigMicro
from src.memory import EpisodicMemory
from src.sleep import SleepConsolidation, SleepScheduler
from src.cached_loader import CachedDataLoader

# --- Helper Classes (Polyfills for missing files) ---

class MemoryAugmentedModel:
    """Wrapper to handle interaction between Model and EpisodicMemory."""
    def __init__(self, model, memory, config):
        self.model = model
        self.memory = memory
        self.config = config
        
    def add_memory(self, batch, surprise_score):
        """Add batch to memory if surprising."""
        with torch.no_grad():
            # Get embedding for storage (mean of sequence)
            embed = self.model(batch, return_embeds=True).mean(dim=1)
            
        # Add to memory
        return self.memory.add(embed[0], batch[0].cpu().tolist(), surprise_score)

def compute_surprise(model, batch):
    """Compute predictive coding loss as surprise metric."""
    with torch.no_grad():
        _, pc_loss = model(batch, inference=False)
    return pc_loss.mean().item()

# ----------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description='Train episodic-centric LLM')
    parser.add_argument('--config', type=str, default='small',
                       choices=['base', 'small', 'micro'],
                       help='Model configuration')
    parser.add_argument('--mode', type=str, default='personalize',
                       choices=['pretrain', 'personalize', 'full'],
                       help='Training mode')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Load model from checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--steps', type=int, default=10000,
                       help='Number of training steps')
    parser.add_argument('--log_interval', type=int, default=100,
                       help='Logging interval')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--cache_dir', type=str, default='cached_data',
                       help='Directory with cached data')
    return parser.parse_args()


def get_config(config_name: str):
    """Get configuration by name."""
    configs = {
        'base': Config,
        'small': ConfigSmall,
        'micro': ConfigMicro,
    }
    return configs[config_name]


def pretrain_model(model, data_loader, device, config, steps, log_interval):
    """
    Pre-training phase: Standard training with PC loss.

    This creates the base model with general knowledge.
    """
    print("\n" + "="*60)
    print("PRE-TRAINING PHASE")
    print("="*60)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr_llm)
    
    start_time = time.time()

    for step in range(steps):
        # Get batch from real data loader
        batch, _ = data_loader.get_train_batch()
        # Advance loader
        data_loader.advance()
        
        # Ensure batch is on device
        batch = batch.to(device)

        # Forward pass
        logits, pc_loss = model(batch, inference=False)

        # Compute cross-entropy loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = batch[..., 1:].contiguous()

        ce_loss = nn.CrossEntropyLoss()(
            shift_logits.view(-1, config.vocab_size),
            shift_labels.view(-1)
        )

        # Combined loss (CE + PC)
        loss = ce_loss + 0.1 * pc_loss

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Logging
        if (step + 1) % log_interval == 0:
            elapsed = time.time() - start_time
            print(f"Step {step+1}/{steps}: Loss={loss.item():.4f}, CE={ce_loss.item():.4f}, PC={pc_loss.item():.4f} ({elapsed:.2f}s)")
            start_time = time.time()

    print("\n✓ Pre-training complete\n")
    return model


def personalize_model(model, memory, data_loader, device, config, steps, log_interval):
    """
    Personalization phase: Frozen model + episodic memory.

    This demonstrates the novel episodic-centric approach:
    - Model weights are frozen
    - New experiences stored in episodic memory
    - Sleep consolidation triggered automatically
    - Zero catastrophic forgetting
    """
    print("\n" + "="*60)
    print("PERSONALIZATION PHASE (Episodic-Centric)")
    print("="*60)

    # Ensure model is frozen
    model.freeze()

    # Create memory-augmented wrapper
    mem_model = MemoryAugmentedModel(model, memory, config)

    # Initialize sleep consolidation
    print("\nInitializing sleep consolidation...")
    sleep = SleepConsolidation(model, memory, config)
    print("✓ Sleep consolidation initialized")

    # Setup sleep scheduler
    scheduler = SleepScheduler(sleep, strategy='threshold')

    # Statistics
    stats = {
        'memories_added': 0,
        'memories_rejected': 0,
        'sleep_cycles': 0,
        'total_surprise': 0.0,
    }

    start_time = time.time()

    for step in range(steps):
        # Simulate user interaction using real data
        batch, _ = data_loader.get_train_batch()
        data_loader.advance()
        
        batch = batch.to(device)

        # Compute surprise for this interaction
        surprise = compute_surprise(model, batch)
        stats['total_surprise'] += surprise

        # Try to add to episodic memory
        added = mem_model.add_memory(batch, surprise)

        if added:
            stats['memories_added'] += 1
        else:
            stats['memories_rejected'] += 1

        # Check if sleep should be triggered
        if config.enable_sleep:
             sleep_result = scheduler.check_and_consolidate()
             if sleep_result:
                 stats['sleep_cycles'] += 1
                 # Note: model is re-frozen automatically by sleep.consolidate

        # Logging
        if (step + 1) % log_interval == 0:
            # Re-calculate usage
            mem_stats = memory.get_stats()
            avg_surprise = stats['total_surprise'] / (step + 1)
            elapsed = time.time() - start_time

            print(f"\nStep {step+1}/{steps}:")
            print(f"  Memories: {mem_stats['count']}/{mem_stats['capacity']} ({mem_stats['usage_percent']:.1f}%)")
            print(f"  Added: {stats['memories_added']}, Rejected: {stats['memories_rejected']}")
            print(f"  Avg Surprise: {avg_surprise:.4f}, Threshold: {mem_stats['threshold']:.4f}")
            print(f"  Sleep Cycles: {stats['sleep_cycles']}")
            
            start_time = time.time()

    print("\n✓ Personalization complete\n")
    print(f"Final Statistics:")
    print(f"  Total memories: {memory.count}")
    print(f"  Sleep cycles: {stats['sleep_cycles']}")
    print(f"  Memories added: {stats['memories_added']}")

    return model, memory


def main():
    args = parse_args()

    print("="*60)
    print("EPISODIC-CENTRIC SMALL LLM TRAINING")
    print("="*60)
    print(f"Config: {args.config}")
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print(f"Steps: {args.steps}")
    print("="*60)

    # Get configuration
    config_class = get_config(args.config)
    config = config_class()

    # Initialize model
    device = torch.device(args.device)

    if args.checkpoint:
        print(f"\nLoading model from {args.checkpoint}...")
        model = PCModel(config=config)
        # Handle state dict loading
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        print("✓ Model loaded")
    else:
        print(f"\nInitializing new model...")
        model = PCModel(config=config)
        print("✓ Model initialized")

    model = model.to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.1f}M")

    # Initialize episodic memory
    print(f"\nInitializing episodic memory (capacity: {config.memory_capacity})...")
    # Using standard EpisodicMemory from src.memory
    memory = EpisodicMemory(
        dim=config.memory_dim,
        capacity=config.memory_capacity
    )
    print("✓ Memory initialized")
    
    # Initialize CachedDataLoader
    print(f"\nInitializing CachedDataLoader from {args.cache_dir}...")
    try:
        data_loader = CachedDataLoader(args.cache_dir, device)
        print(f"✓ Data loader initialized with {data_loader.n_text_steps} batches")
    except Exception as e:
        print(f"!! Error initializing data loader: {e}")
        print("Please run cache_data.py first!")
        return

    # Training modes
    if args.mode == 'pretrain':
        # Pre-training only
        model = pretrain_model(
            model, data_loader, device, config,
            steps=args.steps,
            log_interval=args.log_interval
        )

    elif args.mode == 'personalize':
        # Personalization only (assumes pretrained model)
        model, memory = personalize_model(
            model, memory, data_loader, device, config,
            steps=args.steps,
            log_interval=args.log_interval
        )

    elif args.mode == 'full':
        # Full pipeline: pretrain then personalize
        pretrain_steps = args.steps // 2
        personalize_steps = args.steps - pretrain_steps

        # Pre-train
        model = pretrain_model(
            model, data_loader, device, config,
            steps=pretrain_steps,
            log_interval=args.log_interval
        )

        # Personalize
        model, memory = personalize_model(
            model, memory, data_loader, device, config,
            steps=personalize_steps,
            log_interval=args.log_interval
        )

    # Save checkpoint
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)

    model_path = save_dir / f"model_{args.config}_{args.mode}.pt"
    memory_path = save_dir / f"memory_{args.config}_{args.mode}.npz"

    print(f"\nSaving checkpoint...")
    torch.save(model.state_dict(), model_path)
    memory.save(str(memory_path))
    print(f"✓ Model saved to {model_path}")
    print(f"✓ Memory saved to {memory_path}")

    # Final statistics
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Model: {n_params/1e6:.1f}M params")
    print(f"Memory: {memory.count} experiences")
    print("="*60)


if __name__ == "__main__":
    main()
