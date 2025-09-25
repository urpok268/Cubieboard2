import os
os.environ["TQDM_DISABLE"] = "1"
import sys
import sounddevice as sd
import numpy as np
import threading
import queue
import time
from transformers import pipeline

# Параметры записи
RATE = 16000
CHUNK_DURATION = 5  # Длительность обрабатываемых сегментов в секундах
OVERLAP = 1         # Перекрытие между сегментами в секундах

print("Загрузка модели для распознавания речи...")
try:
    pipe = pipeline("automatic-speech-recognition", model="./fine_tuned_whisper_medium_v5")
    print("Модель успешно загружена.")
except Exception as e:
    print("Ошибка при загрузке модели:", e)
    exit(1)

class AudioBuffer:
    def __init__(self, rate):
        self.rate = rate
        self.buffer = np.array([], dtype=np.float32)
        self.lock = threading.Lock()
        self.data_event = threading.Event()

    def add_data(self, indata):
        with self.lock:
            self.buffer = np.concatenate((self.buffer, indata[:, 0]))
            self.data_event.set()

    def get_chunk(self, duration, overlap):
        chunk_size = int(duration * self.rate)
        overlap_size = int(overlap * self.rate)
        
        with self.lock:
            if len(self.buffer) < chunk_size:
                return None
                
            chunk = self.buffer[:chunk_size]
            self.buffer = self.buffer[chunk_size - overlap_size:]
            return chunk

    def wait_for_data(self, required_samples):
        while True:
            with self.lock:
                if len(self.buffer) >= required_samples:
                    return
            self.data_event.wait()
            self.data_event.clear()

def audio_callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    audio_buffer.add_data(indata)

def buffer_monitor(audio_buffer, processing_queue):
    chunk_samples = int(CHUNK_DURATION * RATE)
    overlap_samples = int(OVERLAP * RATE)
    required_samples = chunk_samples - overlap_samples
    
    while True:
        audio_buffer.wait_for_data(chunk_samples)
        chunk = audio_buffer.get_chunk(CHUNK_DURATION, OVERLAP)
        if chunk is not None:
            processing_queue.put(chunk)

def process_audio(processing_queue):
    while True:
        try:
            audio_chunk = processing_queue.get(timeout=1)
            result = pipe({"raw": audio_chunk, "sampling_rate": RATE})
            text = result['text'].strip()
            
            # Фильтруем нежелательные результаты
            if text not in ["", "Спасибо.", "Спасибо"]:
                print(f"▶ {text}")
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Ошибка обработки: {e}")

def list_devices():
    print("Доступные устройства:")
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            print(f"{i}: {dev['name']}")

def main():
    list_devices()
    try:
        device = int(input("Выберите номер микрофона: "))
    except ValueError:
        print("Некорректный ввод")
        return

    global audio_buffer
    audio_buffer = AudioBuffer(RATE)

    processing_queue = queue.Queue(maxsize=3)
    
    # Запускаем поток обработки
    processor_thread = threading.Thread(
        target=process_audio,
        args=(processing_queue,),
        daemon=True
    )
    processor_thread.start()

    # Запускаем монитор буфера
    buffer_thread = threading.Thread(
        target=buffer_monitor,
        args=(audio_buffer, processing_queue),
        daemon=True
    )
    buffer_thread.start()

    print("\nНачало записи... Нажмите Ctrl+C для остановки")
    try:
        with sd.InputStream(
            samplerate=RATE,
            channels=1,
            callback=audio_callback,
            device=device
        ):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nЗавершение записи...")

if __name__ == "__main__":
    main()