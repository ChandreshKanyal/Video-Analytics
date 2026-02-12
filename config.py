# config.py

# Performance settings
PERFORMANCE_MODE = "balanced"  # Options: "speed", "balanced", "accuracy"

PERFORMANCE_PROFILES = {
    "speed": {
        "yolo_model": "yolov8n.pt",
        "process_interval": 3,
        "enable_pose": False,
        "pose_complexity": 0,
        "resize_factor": 0.5
    },
    "balanced": {
        "yolo_model": "yolov8n.pt",
        "process_interval": 2,
        "enable_pose": True,
        "pose_complexity": 0,
        "resize_factor": 0.75
    },
    "accuracy": {
        "yolo_model": "yolov8s.pt",
        "process_interval": 1,
        "enable_pose": True,
        "pose_complexity": 1,
        "resize_factor": 1.0
    }
}