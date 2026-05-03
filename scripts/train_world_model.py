#!/usr/bin/env python3
import argparse
import yaml
import wandb
import sys
sys.path.insert(0, '.')
from src.training.trainer import PhysicsWorldModelTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='Train Physics Neural World Model')
    parser.add_argument('--config', type=str, default='configs/dreamer_config.yaml')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)

    wandb.init(project='physics-world-model', config=config)
    trainer = PhysicsWorldModelTrainer(config, device=args.device)
    trainer.train(
        total_steps=config['training']['total_steps'],
        prefill_steps=config['training']['prefill_steps'],
    )


if __name__ == '__main__':
    main()
