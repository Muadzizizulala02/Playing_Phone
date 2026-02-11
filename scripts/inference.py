"""
YOLO26 Nano Inference Script
Test trained model on images, videos, and webcam
Optimized for web application deployment
"""

from ultralytics import YOLO
import cv2
import time
from pathlib import Path
import argparse


class PhoneHeadsDetector:
    """Phone and Heads Detection using YOLO26n"""
    
    def __init__(self, model_path='../runs/detect/phone_heads_yolo26n/weights/best.pt'):
        """
        Initialize detector
        
        Args:
            model_path: Path to trained YOLO model
        """
        print(f"Loading model from: {model_path}")
        self.model = YOLO(model_path)
        self.class_names = {0: 'phone', 1: 'heads'}
        self.colors = {
            0: (0, 0, 255),    # phone: red
            1: (255, 0, 0)     # heads: blue
        }
        print("✅ Model loaded successfully\n")
    
    def predict_image(self, image_path, conf=0.25, save=True, show=True):
        """
        Run detection on single image
        
        Args:
            image_path: Path to input image
            conf: Confidence threshold (0-1)
            save: Save annotated image
            show: Display image
        """
        print(f"Processing image: {image_path}")
        
        # Run inference
        results = self.model.predict(
            source=image_path,
            conf=conf,
            save=save,
            show=show,
            device=0
        )
        
        # Print detections
        for r in results:
            boxes = r.boxes
            print(f"\nDetections: {len(boxes)}")
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                print(f"  {self.class_names[cls]}: {conf:.2f}")
        
        return results
    
    def predict_video(self, video_path, conf=0.25, save=True):
        """
        Run detection on video file
        
        Args:
            video_path: Path to input video
            conf: Confidence threshold
            save: Save annotated video
        """
        print(f"Processing video: {video_path}")
        
        results = self.model.predict(
            source=video_path,
            conf=conf,
            save=save,
            stream=True,
            device=0
        )
        
        # Process stream
        for r in results:
            pass  # Results are automatically saved if save=True
        
        print("✅ Video processing complete")
    
    def predict_webcam(self, conf=0.25, show_fps=True):
        """
        Run real-time detection on webcam
        
        Args:
            conf: Confidence threshold
            show_fps: Display FPS counter
        """
        print("Starting webcam detection...")
        print("Press 'q' to quit\n")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open webcam")
            return
        
        # FPS calculation
        prev_time = time.time()
        fps_display = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Run inference
                results = self.model.predict(
                    source=frame,
                    conf=conf,
                    verbose=False,
                    device=0
                )
                
                # Get annotated frame
                annotated_frame = results[0].plot()
                
                # Calculate and display FPS
                if show_fps:
                    curr_time = time.time()
                    fps = 1 / (curr_time - prev_time)
                    prev_time = curr_time
                    
                    # Smooth FPS display
                    fps_display = fps_display * 0.9 + fps * 0.1
                    
                    cv2.putText(
                        annotated_frame,
                        f'FPS: {int(fps_display)}',
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
                
                # Show frame
                cv2.imshow('Phone & Heads Detection', annotated_frame)
                
                # Break on 'q' press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print(f"\n✅ Webcam detection stopped")
            print(f"   Average FPS: {int(fps_display)}")
    
    def benchmark_speed(self, imgsz=640, num_iterations=100):
        """
        Benchmark inference speed
        
        Args:
            imgsz: Image size for testing
            num_iterations: Number of test iterations
        """
        print(f"\n🚀 Benchmarking speed...")
        print(f"   Image size: {imgsz}x{imgsz}")
        print(f"   Iterations: {num_iterations}")
        
        # Create dummy image
        import numpy as np
        dummy_img = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
        
        # Warmup
        for _ in range(10):
            _ = self.model.predict(dummy_img, verbose=False, device=0)
        
        # Benchmark
        start = time.time()
        for _ in range(num_iterations):
            _ = self.model.predict(dummy_img, verbose=False, device=0)
        end = time.time()
        
        # Calculate metrics
        total_time = end - start
        avg_time = total_time / num_iterations
        fps = num_iterations / total_time
        
        print(f"\n📊 Results:")
        print(f"   Average inference time: {avg_time*1000:.2f} ms")
        print(f"   Throughput: {fps:.1f} FPS")
        print(f"   {'✅ Target met (30+ FPS)' if fps >= 30 else '⚠️ Below target'}")
        
        return fps


def main():
    """Main function with CLI interface"""
    parser = argparse.ArgumentParser(description='YOLO26n Phone & Heads Detection')
    parser.add_argument(
        '--mode',
        type=str,
        default='webcam',
        choices=['image', 'video', 'webcam', 'benchmark'],
        help='Detection mode'
    )
    parser.add_argument(
        '--source',
        type=str,
        default=None,
        help='Path to image or video file'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='../runs/detect/phone_heads_yolo26n/weights/best.pt',
        help='Path to model weights'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold (0-1)'
    )
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = PhoneHeadsDetector(model_path=args.model)
    
    # Run selected mode
    if args.mode == 'image':
        if not args.source:
            print("❌ Error: --source required for image mode")
            return
        detector.predict_image(args.source, conf=args.conf)
    
    elif args.mode == 'video':
        if not args.source:
            print("❌ Error: --source required for video mode")
            return
        detector.predict_video(args.source, conf=args.conf)
    
    elif args.mode == 'webcam':
        detector.predict_webcam(conf=args.conf)
    
    elif args.mode == 'benchmark':
        detector.benchmark_speed()


if __name__ == "__main__":
    main()