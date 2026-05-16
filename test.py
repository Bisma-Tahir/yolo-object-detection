from ultralytics import YOLO
import os


def get_latest_model():
    base_path = 'runs/detect'
    if not os.path.exists(base_path):
        return None
    
    folders = [os.path.join(base_path, d) for d in os.listdir(base_path) if d.startswith('train')]
    if not folders:
        return None

    latest_folder = max(folders, key=os.path.getmtime)
    model_path = os.path.join(latest_folder, 'weights', 'best.pt')
    return model_path

path = get_latest_model()

if path and os.path.exists(path):
    print(f"Model found: {path}")
    model = YOLO(path)
    
    source_path = 'C:/Users/Hp/Downloads/Final project of sir KB/yolo_dataset/images/val'
    
    results = model.predict(source=source_path, save=True, conf=0.25)
    print("Test completed! Results 'runs/detect/predict' folder mein check karein.")
else:
    print("Error: 'best.pt' error. Check karein ke 'runs' folder kahan hai.")