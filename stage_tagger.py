# stage_tagger.py
import os, sys, cv2, glob
import numpy as np
import pandas as pd
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.cluster import DBSCAN
from ultralytics import YOLO

# CONFIG
IMG_FOLDER = sys.argv[1] if len(sys.argv)>1 else "images"
OUTPUT_CSV = "tags_output.csv"
MIN_FACE_SIZE = 20  # adjust
DBSCAN_EPS = 0.6    # tune for clustering
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

# Init models
mt = MTCNN(keep_all=True, device=DEVICE)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)
yolo = YOLO('yolov8n.pt')  # small model for speed; upgrade later if needed

def enhance_image_cv2(img_bgr):
    # Convert to LAB and apply CLAHE on L channel
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    enhanced = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    # Optional denoise
    denoised = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
    return denoised


imgs = sorted(glob.glob(os.path.join(IMG_FOLDER, "*.*")))
records = []
face_embeddings = []   # (embedding, img_idx, box)
for i, p in enumerate(imgs):
    img_bgr = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None: continue
    enhanced = enhance_image_cv2(img_bgr)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    # Face detection
    boxes, probs = mt.detect(pil)
    if boxes is not None:
        # crop faces and get embeddings
        for box, prob in zip(boxes, probs):
            x1,y1,x2,y2 = [int(v) for v in box]
            w,h = x2-x1, y2-y1
            if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE: continue
            face = pil.crop((x1,y1,x2,y2)).resize((160,160))
            face_t = np.asarray(face).astype(np.float32) / 255.0
            # convert to torch and get embedding
            import torch
            face_t = torch.tensor(face_t).permute(2,0,1).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                emb = resnet(face_t).cpu().numpy().flatten()
            face_embeddings.append((emb, i, (x1,y1,x2,y2), float(prob)))
    # Object detection (YOLO)
    yres = yolo.predict(p, imgsz=640, conf=0.25, device=0 if DEVICE=='cuda' else 'cpu')
    # yres is a list of results per image (single)
    labels = []
    for det in yres:
        for *box, conf, cls in det.boxes.data.tolist():
            # ultralytics returns [x1,y1,x2,y2, conf, cls]
            labels.append((int(cls), float(conf), box))
    records.append({"path": p, "objects": labels})

# CLUSTER faces
if face_embeddings:
    X = np.vstack([e for e,_,_,_ in face_embeddings])
    clustering = DBSCAN(eps=DBSCAN_EPS, min_samples=2, metric='cosine').fit(X)
    labels = clustering.labels_
    # attach labels back to records
    for (emb, img_idx, box, prob), lbl in zip(face_embeddings, labels):
        rec = records[img_idx]
        rec.setdefault("faces", []).append({"cluster": int(lbl), "box": box, "conf": prob})

# Export CSV
rows = []
for rec in records:
    rows.append({
        "path": rec["path"],
        "num_faces": len(rec.get("faces", [])),
        "face_clusters": ",".join(str(f["cluster"]) for f in rec.get("faces", [])),
        "objects": ";".join(f"{o[0]}:{o[1]:.2f}" for o in rec.get("objects", []))
    })
pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)
print("Done ->", OUTPUT_CSV)
