# Tempel di sel baru setelah sel 56 (variabel model, dataset_yaml, device, batch_size sudah ada)
import numpy as np
np.set_printoptions(linewidth=150)
r = model.val(data=dataset_yaml, split="test", imgsz=640, conf=0.35, iou=0.7,
              device=device, batch=batch_size, plots=True, verbose=False,
              project=output_dir, name="test_conf_035", exist_ok=True)
cm = r.confusion_matrix.matrix.astype(int)   # baris = prediksi, kolom = sebenarnya, indeks 4 = background
print(cm)
nama = ['Sehat','busuk buah','kepik pengisap','penggerek buah']
for i,n in enumerate(nama):
    tp=cm[i,i]; fp=cm[i,:].sum()-tp; fn=cm[:,i].sum()-tp
    p=tp/(tp+fp); rc=tp/(tp+fn); print(f"{n}: TP={tp} FP={fp} FN={fn} P={p:.4f} R={rc:.4f} F1={2*p*rc/(p+rc):.4f}")