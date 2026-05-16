from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # pretrained model

model.train(data="data.yaml", epochs=50, imgsz=640, batch=16)


# from ultralytics import YOLO

# # Model load karein
# model = YOLO("yolov8n.pt") 

# # Training shuru karein
# model.train(
#     data="data.yaml", 
#     epochs=50, 
#     imgsz=640, 
#     batch=16
# )