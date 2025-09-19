from ultralytics import YOLO

MODEL_PATH = 'runs/detect/train5/weights/best.pt'  

def main():
 
    model = YOLO(MODEL_PATH)

    # Run evaluation on the test set
    results = model.val(
        data='data.yaml',  
        batch=8,     
        device='cpu',      
        plots=True         

    # Access and print key evaluation metrics
    precision, recall, mAP50, mAP5095 = results.mean_results()
    print("Evaluation metrics:")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"mAP50: {mAP50:.3f}")
    print(f"mAP50-95: {mAP5095:.3f}")

if __name__ == '__main__':
    main()
