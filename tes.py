import sys, cv2
from ultralytics import YOLO

model = YOLO("best.pt")
print("Kelas:", model.names)

if len(sys.argv) > 1:          # tes dari file gambar
    img = cv2.imread(sys.argv[1])
else:                          # tes dari webcam
    cam = cv2.VideoCapture(0)
    for _ in range(30):        # beri waktu kamera menyesuaikan cahaya
        ok, img = cam.read()
    cam.release()

if img is None:
    raise SystemExit("Gambar/kamera tidak terbaca")

hasil = model(img, conf=0.05, verbose=False)[0]
for c, s in zip(hasil.boxes.cls.tolist(), hasil.boxes.conf.tolist()):
    print(model.names[int(c)], round(s, 2))
print("Jumlah  deteksi:", len(hasil.boxes))
cv2.imwrite("hasil_tes.jpg", hasil.plot())