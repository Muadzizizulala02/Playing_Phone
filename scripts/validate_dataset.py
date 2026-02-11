"""
YOLO Dataset Validation Script
Validates phone + heads detection dataset before training
"""

import os
import random
from pathlib import Path
from collections import Counter
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches

class YOLODatasetValidator:
    def __init__(self, dataset_root):
        """
        Initialize validator with dataset root path
        
        Args:
            dataset_root: Path to dataset root (contains train/val/test folders)
        """
        self.dataset_root = Path(dataset_root)
        self.splits = ['train', 'val', 'test']
        self.class_names = {0: 'phone', 1: 'heads'}
        self.results = {}
        
    def validate_all(self):
        """Run all validation checks"""
        print("=" * 60)
        print("YOLO DATASET VALIDATION")
        print("=" * 60)
        print(f"Dataset Root: {self.dataset_root}\n")
        
        # Check 1: Directory structure
        print("[1/5] Checking directory structure...")
        self.check_structure()
        
        # Check 2: File matching
        print("\n[2/5] Checking image-label matching...")
        self.check_file_matching()
        
        # Check 3: Label validation
        print("\n[3/5] Validating label format and class IDs...")
        self.check_labels()
        
        # Check 4: Dataset statistics
        print("\n[4/5] Computing dataset statistics...")
        self.compute_statistics()
        
        # Check 5: Visualization
        print("\n[5/5] Generating visualizations...")
        self.visualize_samples()
        
        # Summary
        self.print_summary()
        
    def check_structure(self):
        """Verify directory structure exists"""
        issues = []
        
        for split in self.splits:
            split_path = self.dataset_root / split
            images_path = split_path / 'images'
            labels_path = split_path / 'labels'
            
            if not split_path.exists():
                issues.append(f"❌ Missing: {split}/ folder")
            elif not images_path.exists():
                issues.append(f"❌ Missing: {split}/images/ folder")
            elif not labels_path.exists():
                issues.append(f"❌ Missing: {split}/labels/ folder")
            else:
                print(f"   ✅ {split}/ structure OK")
        
        if issues:
            print("\n".join(issues))
            return False
        return True
    
    def check_file_matching(self):
        """Check if every image has a corresponding label"""
        for split in self.splits:
            images_path = self.dataset_root / split / 'images'
            labels_path = self.dataset_root / split / 'labels'
            
            if not images_path.exists() or not labels_path.exists():
                continue
            
            # Get image files
            image_files = set()
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.update([f.stem for f in images_path.glob(ext)])
            
            # Get label files
            label_files = set([f.stem for f in labels_path.glob('*.txt')])
            
            # Find mismatches
            missing_labels = image_files - label_files
            orphan_labels = label_files - image_files
            
            print(f"\n   {split.upper()}:")
            print(f"   Images: {len(image_files)}")
            print(f"   Labels: {len(label_files)}")
            
            if missing_labels:
                print(f"   ⚠️  {len(missing_labels)} images without labels")
                if len(missing_labels) <= 5:
                    print(f"      Examples: {list(missing_labels)[:5]}")
            
            if orphan_labels:
                print(f"   ⚠️  {len(orphan_labels)} labels without images")
                if len(orphan_labels) <= 5:
                    print(f"      Examples: {list(orphan_labels)[:5]}")
            
            if not missing_labels and not orphan_labels:
                print(f"   ✅ Perfect match!")
            
            # Store results
            self.results[split] = {
                'num_images': len(image_files),
                'num_labels': len(label_files),
                'missing_labels': len(missing_labels),
                'orphan_labels': len(orphan_labels)
            }
    
    def check_labels(self):
        """Validate label file format and class IDs"""
        issues_by_split = {}
        
        for split in self.splits:
            labels_path = self.dataset_root / split / 'labels'
            
            if not labels_path.exists():
                continue
            
            label_files = list(labels_path.glob('*.txt'))
            issues = []
            class_counts = Counter()
            invalid_classes = set()
            bbox_issues = []
            
            # Sample validation (check up to 100 random files)
            sample_size = min(100, len(label_files))
            sample_files = random.sample(label_files, sample_size)
            
            for label_file in sample_files:
                try:
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    
                    for line_num, line in enumerate(lines, 1):
                        line = line.strip()
                        if not line:  # Skip empty lines
                            continue
                        
                        parts = line.split()
                        
                        # Check format: class_id x_center y_center width height
                        if len(parts) != 5:
                            issues.append(f"{label_file.name}:{line_num} - Invalid format (expected 5 values)")
                            continue
                        
                        try:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            # Check class ID
                            class_counts[class_id] += 1
                            if class_id not in [0, 1]:
                                invalid_classes.add(class_id)
                            
                            # Check bbox values (should be 0-1)
                            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                                   0 <= width <= 1 and 0 <= height <= 1):
                                bbox_issues.append(f"{label_file.name}:{line_num}")
                        
                        except ValueError:
                            issues.append(f"{label_file.name}:{line_num} - Non-numeric values")
                
                except Exception as e:
                    issues.append(f"{label_file.name} - Read error: {str(e)}")
            
            # Print results for this split
            print(f"\n   {split.upper()} (sampled {sample_size} files):")
            
            if invalid_classes:
                print(f"   ❌ Invalid class IDs found: {invalid_classes}")
                print(f"      Expected only: 0 (phone), 1 (heads)")
            else:
                print(f"   ✅ All class IDs valid (0 or 1)")
            
            if bbox_issues:
                print(f"   ⚠️  {len(bbox_issues)} bounding boxes outside [0,1] range")
                if len(bbox_issues) <= 3:
                    print(f"      Examples: {bbox_issues[:3]}")
            
            if issues:
                print(f"   ⚠️  {len(issues)} format issues found")
                if len(issues) <= 3:
                    print(f"      Examples: {issues[:3]}")
            
            if not issues and not bbox_issues and not invalid_classes:
                print(f"   ✅ All labels valid!")
            
            print(f"   Class distribution in sample:")
            for class_id, count in sorted(class_counts.items()):
                class_name = self.class_names.get(class_id, f"unknown_{class_id}")
                print(f"      Class {class_id} ({class_name}): {count} instances")
            
            issues_by_split[split] = issues
        
        return issues_by_split
    
    def compute_statistics(self):
        """Compute detailed dataset statistics"""
        print("\n   DATASET STATISTICS:")
        print("   " + "-" * 50)
        
        total_images = 0
        total_instances = {0: 0, 1: 0}
        
        for split in self.splits:
            labels_path = self.dataset_root / split / 'labels'
            
            if not labels_path.exists():
                continue
            
            label_files = list(labels_path.glob('*.txt'))
            split_instances = {0: 0, 1: 0}
            images_with_phone = 0
            images_with_heads = 0
            images_with_both = 0
            
            for label_file in label_files:
                try:
                    with open(label_file, 'r') as f:
                        lines = [l.strip() for l in f.readlines() if l.strip()]
                    
                    has_phone = False
                    has_heads = False
                    
                    for line in lines:
                        parts = line.split()
                        if len(parts) == 5:
                            class_id = int(parts[0])
                            if class_id in [0, 1]:
                                split_instances[class_id] += 1
                                total_instances[class_id] += 1
                                
                                if class_id == 0:
                                    has_phone = True
                                elif class_id == 1:
                                    has_heads = True
                    
                    if has_phone:
                        images_with_phone += 1
                    if has_heads:
                        images_with_heads += 1
                    if has_phone and has_heads:
                        images_with_both += 1
                
                except:
                    pass
            
            num_images = len(label_files)
            total_images += num_images
            
            print(f"\n   {split.upper()}:")
            print(f"      Total images: {num_images}")
            print(f"      Phone instances: {split_instances[0]}")
            print(f"      Heads instances: {split_instances[1]}")
            print(f"      Images with phone: {images_with_phone}")
            print(f"      Images with heads: {images_with_heads}")
            print(f"      Images with both: {images_with_both}")
            
            if num_images > 0:
                print(f"      Avg phones/image: {split_instances[0]/num_images:.2f}")
                print(f"      Avg heads/image: {split_instances[1]/num_images:.2f}")
        
        print(f"\n   TOTAL ACROSS ALL SPLITS:")
        print(f"      Total images: {total_images}")
        print(f"      Total phone instances: {total_instances[0]}")
        print(f"      Total heads instances: {total_instances[1]}")
        print(f"      Class balance: {total_instances[0]/(total_instances[0]+total_instances[1])*100:.1f}% phone, "
              f"{total_instances[1]/(total_instances[0]+total_instances[1])*100:.1f}% heads")
    
    def visualize_samples(self, num_samples=6):
        """Visualize random samples from each split"""
        colors = {0: 'red', 1: 'blue'}  # phone: red, heads: blue
        
        for split in ['train', 'val']:  # Skip test for visualization
            images_path = self.dataset_root / split / 'images'
            labels_path = self.dataset_root / split / 'labels'
            
            if not images_path.exists():
                continue
            
            # Get random images
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(list(images_path.glob(ext)))
            
            if len(image_files) == 0:
                continue
            
            sample_files = random.sample(image_files, min(num_samples, len(image_files)))
            
            # Create figure
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle(f'{split.upper()} Split - Sample Annotations', fontsize=16, fontweight='bold')
            axes = axes.flatten()
            
            for idx, img_file in enumerate(sample_files):
                if idx >= 6:
                    break
                
                # Read image
                img = cv2.imread(str(img_file))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w = img.shape[:2]
                
                # Read corresponding label
                label_file = labels_path / (img_file.stem + '.txt')
                
                ax = axes[idx]
                ax.imshow(img)
                ax.axis('off')
                ax.set_title(img_file.name, fontsize=10)
                
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            class_id = int(parts[0])
                            x_center = float(parts[1]) * w
                            y_center = float(parts[2]) * h
                            width = float(parts[3]) * w
                            height = float(parts[4]) * h
                            
                            # Calculate top-left corner
                            x1 = x_center - width / 2
                            y1 = y_center - height / 2
                            
                            # Draw rectangle
                            color = colors.get(class_id, 'green')
                            rect = patches.Rectangle((x1, y1), width, height,
                                                     linewidth=2, edgecolor=color,
                                                     facecolor='none')
                            ax.add_patch(rect)
                            
                            # Add label
                            label_text = self.class_names.get(class_id, f'class_{class_id}')
                            ax.text(x1, y1-5, label_text, color=color,
                                   fontsize=9, fontweight='bold',
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='white', alpha=0.7))
            
            # Hide unused subplots
            for idx in range(len(sample_files), 6):
                axes[idx].axis('off')
            
            # Add legend
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], color='red', lw=2, label='phone'),
                Line2D([0], [0], color='blue', lw=2, label='heads')
            ]
            fig.legend(handles=legend_elements, loc='lower right', fontsize=10)
            
            plt.tight_layout()
            
            # Save figure
            output_path = f'/home/claude/validation_{split}_samples.png'
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"   ✅ Saved visualization: {output_path}")
            plt.close()
    
    def print_summary(self):
        """Print validation summary"""
        print("\n" + "=" * 60)
        print("VALIDATION SUMMARY")
        print("=" * 60)
        
        total_images = sum(r.get('num_images', 0) for r in self.results.values())
        total_labels = sum(r.get('num_labels', 0) for r in self.results.values())
        
        print(f"✅ Total images found: {total_images}")
        print(f"✅ Total labels found: {total_labels}")
        
        issues_found = False
        for split, results in self.results.items():
            if results.get('missing_labels', 0) > 0 or results.get('orphan_labels', 0) > 0:
                issues_found = True
        
        if issues_found:
            print("\n⚠️  Some issues detected - review output above")
        else:
            print("\n✅ Dataset looks good! Ready for training.")
        
        print("\nNext steps:")
        print("1. Review the visualization images generated")
        print("2. If everything looks good, proceed to Phase 2")
        print("3. If issues found, fix them before training")
        print("=" * 60)


def main():
    """Main execution"""
    import sys
    
    # Get dataset path from command line or use default
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        print("Usage: python validate_dataset.py <path_to_dataset>")
        print("\nExample: python validate_dataset.py /path/to/your/dataset")
        print("\nDataset should have structure:")
        print("  dataset/")
        print("  ├── train/")
        print("  │   ├── images/")
        print("  │   └── labels/")
        print("  ├── val/")
        print("  │   ├── images/")
        print("  │   └── labels/")
        print("  └── test/")
        print("      ├── images/")
        print("      └── labels/")
        return
    
    # Validate dataset
    validator = YOLODatasetValidator(dataset_path)
    validator.validate_all()


if __name__ == "__main__":
    main()