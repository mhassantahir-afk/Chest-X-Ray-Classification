# Chest X-Ray Pneumonia Classifier (Streamlit)

## Files needed in this folder
- `app.py`
- `resnet50_pneumonia_best.pth`  (from the Kaggle notebook's /kaggle/working output)
- `metrics.json`                 (optional; supplies the tuned decision threshold)

## Run
    pip install -r requirements.txt
    streamlit run app.py

Then open the URL it prints (usually http://localhost:8501) and upload a chest X-ray.
