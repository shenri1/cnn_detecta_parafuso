"""
Projeto II - CNNs for Tiny Objects
Classificador do tipo de encaixe da cabeça de parafuso (Fenda, Phillips, Allen, Background)
usando o modelo exportado do Teachable Machine (Tensorflow -> Keras -> keras_model.h5 + labels.txt).

Uso:
    pip install "tensorflow==2.15.*" opencv-python numpy
    python classificador_parafuso.py                 # webcam 0
    python classificador_parafuso.py --cam 1         # outra webcam
    python classificador_parafuso.py --gravar saida.mp4   # grava o vídeo do resultado

Teclas: q = sair | s = salvar screenshot
"""
import argparse
import time

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import DepthwiseConv2D
from tensorflow.keras.models import load_model


class DepthwiseConv2DCompat(DepthwiseConv2D):
    def __init__(self, *args, groups=None, **kwargs):
        super().__init__(*args, **kwargs)


def carregar(modelo_path, labels_path):
    model = load_model(modelo_path, compile=False,
                       custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompat})
    with open(labels_path, encoding="utf-8") as f:
        # labels.txt vem no formato "0 Fenda"
        labels = [linha.strip().split(" ", 1)[-1] for linha in f if linha.strip()]
    return model, labels


def preprocessar(frame_bgr):
    # Recorte central quadrado (o Teachable Machine treina com imagens quadradas 224x224)
    h, w = frame_bgr.shape[:2]
    lado = min(h, w)
    y0, x0 = (h - lado) // 2, (w - lado) // 2
    roi = frame_bgr[y0:y0 + lado, x0:x0 + lado]
    img = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img / 127.5) - 1.0          # mesma normalização do Teachable Machine: [-1, 1]
    return np.expand_dims(img, 0), (x0, y0, lado)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="keras_model.h5")
    ap.add_argument("--labels", default="labels.txt")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--limiar", type=float, default=0.60,
                    help="confiança mínima; abaixo disso mostra 'Incerto'")
    ap.add_argument("--gravar", default=None, help="arquivo .mp4 para gravar o resultado")
    args = ap.parse_args()

    model, labels = carregar(args.modelo, args.labels)
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit("Não foi possível abrir a webcam.")

    writer = None
    historico = []          # média móvel das probabilidades -> rótulo mais estável
    t_ant = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        entrada, (x0, y0, lado) = preprocessar(frame)
        probs = model.predict(entrada, verbose=0)[0]
        historico.append(probs)
        historico = historico[-5:]
        media = np.mean(historico, axis=0)

        idx = int(np.argmax(media))
        conf = float(media[idx])
        rotulo = labels[idx] if conf >= args.limiar else "Incerto"

        # --- desenho ---
        cv2.rectangle(frame, (x0, y0), (x0 + lado, y0 + lado), (0, 255, 0), 2)
        cv2.putText(frame, f"{rotulo} ({conf * 100:.1f}%)", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        for i, (nome, p) in enumerate(zip(labels, media)):
            y = 70 + i * 25
            cv2.rectangle(frame, (10, y - 15), (10 + int(200 * p), y), (255, 180, 0), -1)
            cv2.putText(frame, f"{nome}: {p * 100:.0f}%", (220, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        agora = time.time()
        fps = 1.0 / max(agora - t_ant, 1e-6)
        t_ant = agora
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 130, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if args.gravar:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.gravar, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
            writer.write(frame)

        cv2.imshow("Classificador de parafusos", frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("s"):
            cv2.imwrite(f"screenshot_{int(agora)}.png", frame)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
