"""
Fix corrupted YOLO label files
Finds labels with invalid format and either fixes or removes them
"""

import os
from pathlib import Path

def find_and_fix_corrupted_labels(dataset_root):
    """Find and fix labels with invalid format"""
    dataset_root = Path(dataset_root)
    splits = ['train', 'val', 'test']
    
    corrupted_files = []
    fixed_count = 0
    
    print("Scanning for corrupted label files...")
    print("=" * 60)
    
    for split in splits:
        labels_path = dataset_root / split / 'labels'
        
        if not labels_path.exists():
            continue
        
        label_files = list(labels_path.glob('*.txt'))
        split_corrupted = []
        
        for label_file in label_files:
            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                valid_lines = []
                has_invalid = False
                
                for line_num, line in enumerate(lines, 1):
                    line = line.strip()
                    
                    if not line:  # Skip empty lines
                        continue
                    
                    parts = line.split()
                    
                    # Check if format is valid: class_id x y w h
                    if len(parts) != 5:
                        has_invalid = True
                        print(f"\n❌ {split}/{label_file.name}:{line_num}")
                        print(f"   Invalid line: {line}")
                        print(f"   Expected 5 values, got {len(parts)}")
                        continue
                    
                    # Validate values
                    try:
                        class_id = int(parts[0])
                        x = float(parts[1])
                        y = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                        
                        # Keep only valid lines
                        valid_lines.append(line)
                    except ValueError:
                        has_invalid = True
                        print(f"\n❌ {split}/{label_file.name}:{line_num}")
                        print(f"   Non-numeric values: {line}")
                
                # If file had invalid lines, rewrite with only valid ones
                if has_invalid:
                    split_corrupted.append(label_file.name)
                    
                    if valid_lines:
                        # Rewrite file with valid lines only
                        with open(label_file, 'w') as f:
                            f.write('\n'.join(valid_lines) + '\n')
                        print(f"   ✅ Fixed: Kept {len(valid_lines)} valid line(s)")
                        fixed_count += 1
                    else:
                        # No valid lines - delete the file and corresponding image
                        print(f"   ⚠️  No valid lines found - deleting label and image")
                        label_file.unlink()
                        
                        # Delete corresponding image
                        images_path = dataset_root / split / 'images'
                        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                            img_file = images_path / (label_file.stem + ext)
                            if img_file.exists():
                                img_file.unlink()
                                print(f"   🗑️  Deleted: {img_file.name}")
                                break
            
            except Exception as e:
                print(f"\n❌ Error reading {split}/{label_file.name}: {e}")
                split_corrupted.append(label_file.name)
        
        if split_corrupted:
            corrupted_files.extend([(split, f) for f in split_corrupted])
            print(f"\n{split.upper()}: Found {len(split_corrupted)} corrupted file(s)")
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total corrupted files found: {len(corrupted_files)}")
    print(f"Files fixed: {fixed_count}")
    print(f"Files deleted: {len(corrupted_files) - fixed_count}")
    
    if len(corrupted_files) == 0:
        print("\n✅ All labels are valid!")
    else:
        print("\n✅ Cleanup complete! Re-run validation to confirm.")
    
    return corrupted_files


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        print("Usage: python fix_corrupted_labels.py <path_to_dataset>")
        print("\nExample: python fix_corrupted_labels.py ../reorganized_dataset")
        sys.exit(1)
    
    find_and_fix_corrupted_labels(dataset_path)