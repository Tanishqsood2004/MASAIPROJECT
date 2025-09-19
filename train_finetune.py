from ultralytics import YOLO

model_name = 'yolov8l.pt' 
model = YOLO(model_name)

# Fine-tuning parameters
epochs = 50              
batch_size = 4        
img_size = 320          

# Optional hyperparameters
learning_rate = 0.001     
augmentations = True      

# Training with fine-tuning options
results = model.train(
    data='data.yaml',
    epochs=epochs,
    batch=batch_size,
    imgsz=img_size,
    device='cpu',         
    lr0=learning_rate,       
    augment=augmentations,    
    mosaic=1.0,               
    mixup=0.5                 
)

print("Fine-tuning completed!")
