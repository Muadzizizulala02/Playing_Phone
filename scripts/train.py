"""
YOLO26 Nano Training Script
Phone and Heads Detection - Optimized for RTX 5050 Laptop
Target: 30+ FPS for web application deployment
"""

from ultralytics import YOLO
import torch
import yaml
from pathlib import Path

def train_yolo26n():
    """
    Train YOLO26n model for phone and heads detection
    Optimized for RTX 5050 (8GB VRAM) and web deployment
    """
    
    print("=" * 70)
    print("YOLO26 NANO - PHONE & HEADS DETECTION TRAINING")
    print("=" * 70)
    
    # Hardware check
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Device: {device}")
    
    if device == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("   ⚠️  No GPU detected - training will be slow!")
    
    # Load pretrained YOLO26n model
    print("\n📦 Loading YOLO26n pretrained model...")
    model = YOLO('yolo26n.pt')  # Will auto-download if not present
    
    print("   ✅ Model loaded successfully")
    print(f"   Model size: ~{sum(p.numel() for p in model.model.parameters()) / 1e6:.1f}M parameters")
    
    # Training configuration
    print("\n⚙️  Training Configuration:")
    
    config = {
        # Dataset
        'data': '../configs/data.yaml',  # Path to your data.yaml
        
        # Training duration
        'epochs': 100,                    # Number of training epochs
        'patience': 50,                   # Early stopping patience
        
        # Batch and image settings (optimized for 8GB VRAM)
        'batch': 32,                      # Batch size (32 is optimal for RTX 5050)
        'imgsz': 640,                     # Input image size
        
        # Hardware optimization
        'device': 0,                      # Use GPU 0
        'workers': 8,                     # Data loading workers (half of RAM GB)
        'cache': True,                    # Cache images for faster training
        
        # Optimization
        'optimizer': 'AdamW',             # AdamW optimizer (better than SGD for small models)
        'lr0': 0.001,                     # Initial learning rate
        'lrf': 0.01,                      # Final learning rate (lr0 * lrf)
        'momentum': 0.937,                # Momentum
        'weight_decay': 0.0005,           # Weight decay
        'warmup_epochs': 3,               # Warmup epochs
        'warmup_momentum': 0.8,           # Warmup momentum
        'warmup_bias_lr': 0.1,            # Warmup bias learning rate
        
        # Augmentation (moderate for your dataset)
        'hsv_h': 0.015,                   # HSV-Hue augmentation
        'hsv_s': 0.7,                     # HSV-Saturation augmentation
        'hsv_v': 0.4,                     # HSV-Value augmentation
        'degrees': 0.0,                   # Rotation (+/- deg)
        'translate': 0.1,                 # Translation (+/- fraction)
        'scale': 0.5,                     # Scale (+/- gain)
        'shear': 0.0,                     # Shear (+/- deg)
        'perspective': 0.0,               # Perspective (+/- fraction)
        'flipud': 0.0,                    # Flip up-down probability
        'fliplr': 0.5,                    # Flip left-right probability
        'mosaic': 1.0,                    # Mosaic augmentation probability
        'mixup': 0.0,                     # MixUp augmentation probability
        
        # Validation
        'val': True,                      # Validate during training
        'save': True,                     # Save checkpoints
        'save_period': -1,                # Save checkpoint every x epochs (-1 = disabled)
        'plots': True,                    # Save training plots
        'verbose': True,                  # Verbose output
        
        # Output
        'project': '../runs/detect',      # Project directory
        'name': 'phone_heads_yolo26n',    # Experiment name
        'exist_ok': True,                 # Overwrite existing project/name
        
        # Performance optimization for web deployment
        'half': False,                    # Don't use FP16 during training (use in inference)
        'amp': True,                      # Automatic Mixed Precision (faster training)
    }
    
    # Print key settings
    for key, value in config.items():
        if key in ['data', 'epochs', 'batch', 'imgsz', 'device', 'optimizer', 'lr0']:
            print(f"   {key}: {value}")
    
    # Start training
    print("\n🚀 Starting training...")
    print("   This may take 1-3 hours depending on your dataset size")
    print("   Press Ctrl+C to stop training early (model will still be saved)\n")
    
    try:
        results = model.train(**config)
        
        print("\n" + "=" * 70)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        
        # Training summary
        print("\n📊 Training Summary:")
        print(f"   Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"   Best mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
        print(f"   Final epoch: {results.epoch}")
        
        # Model paths
        best_model = Path(config['project']) / config['name'] / 'weights' / 'best.pt'
        last_model = Path(config['project']) / config['name'] / 'weights' / 'last.pt'
        
        print(f"\n💾 Model saved:")
        print(f"   Best: {best_model}")
        print(f"   Last: {last_model}")
        
        print(f"\n📈 Training plots saved in:")
        print(f"   {Path(config['project']) / config['name']}")
        
        return results
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print("   Last checkpoint saved - you can resume training later")
        return None
    
    except Exception as e:
        print(f"\n\n❌ Training failed: {e}")
        raise


def validate_model(model_path='../runs/detect/phone_heads_yolo26n/weights/best.pt'):
    """
    Validate trained model on test set
    
    Args:
        model_path: Path to trained model weights
    """
    print("\n" + "=" * 70)
    print("MODEL VALIDATION ON TEST SET")
    print("=" * 70)
    
    # Load trained model
    model = YOLO(model_path)
    
    # Run validation
    print("\n🧪 Running validation on test set...")
    metrics = model.val(
        data='../configs/data.yaml',
        split='test',
        batch=32,
        imgsz=640,
        device=0,
        plots=True,
        save_json=True
    )
    
    print("\n📊 Test Set Results:")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall: {metrics.box.mr:.4f}")
    
    # Per-class metrics
    print("\n📋 Per-Class Performance:")
    class_names = ['phone', 'heads']
    for i, name in enumerate(class_names):
        print(f"   {name}:")
        print(f"      Precision: {metrics.box.class_result(i)[0]:.4f}")
        print(f"      Recall: {metrics.box.class_result(i)[1]:.4f}")
        print(f"      mAP50: {metrics.box.class_result(i)[2]:.4f}")
    
    return metrics


if __name__ == "__main__":
    # Train model
    results = train_yolo26n()
    
    # Validate on test set (only if training completed)
    if results is not None:
        print("\n" + "=" * 70)
        input("Press Enter to validate model on test set...")
        validate_model()
    
    print("\n🎉 All done! Your model is ready for web deployment.")
    print("\n💡 Next steps:")
    print("   1. Check training plots in runs/detect/phone_heads_yolo26n/")
    print("   2. Use best.pt for web application")
    print("   3. Export to ONNX for web optimization (see export script)")