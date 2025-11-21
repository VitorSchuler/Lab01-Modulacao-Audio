import numpy as np
import sounddevice as sd
import soundfile as sf
import time

# --- CONFIGURAÇÕES (Voltando ao padrão para o arquivo WAV) ---
SAMPLE_RATE = 44100
BIT_DURATION = 1.0  # O arquivo dados_ar.wav usa 1.0s
FREQ_LOW = 440
FREQ_HIGH = 880
THRESHOLD = 660

# --- DETECTOR ---
def detect_frequency(audio_segment):
    if len(audio_segment) == 0: return 0
    fft = np.fft.fft(audio_segment)
    freqs = np.fft.fftfreq(len(fft), 1/SAMPLE_RATE)
    magnitude = np.abs(fft[:len(fft)//2])
    freqs_positive = freqs[:len(freqs)//2]
    if len(magnitude) == 0: return 0
    peak_idx = np.argmax(magnitude)
    return abs(freqs_positive[peak_idx])

def frequency_to_bit(freq):
    return '1' if freq > THRESHOLD else '0'

# --- DECODIFICADORES ---
def decode_manchester(audio_signal, num_bits):
    samples_per_bit = int(SAMPLE_RATE * BIT_DURATION)
    decoded_bits = ""
    print(f"Tentando decodificar {num_bits} bits (Manchester)...")

    for i in range(num_bits):
        start = i * samples_per_bit
        mid = start + samples_per_bit // 2
        end = start + samples_per_bit

        # Margem de segurança para ignorar ruído de borda
        # Como é via ar, aumentar a margem para garantir que pegamos o tom
        margin = 5000 

        seg1 = audio_signal[start + margin : mid - margin]
        seg2 = audio_signal[mid + margin : end - margin]

        f1 = detect_frequency(seg1)
        f2 = detect_frequency(seg2)

        b1 = frequency_to_bit(f1)
        b2 = frequency_to_bit(f2)

        if b1 == '1' and b2 == '0': decoded_bits += '1'
        elif b1 == '0' and b2 == '1': decoded_bits += '0'
        else: decoded_bits += 'E' # Erro

        print(f"  Bit {i}: {f1:.0f}Hz -> {f2:.0f}Hz = {decoded_bits[-1]}")

    return decoded_bits

# --- GRAVAÇÃO ---
if __name__ == "__main__":
    # Configurar dispositivos
    print("--- CONFIGURAÇÃO ---")
    in_id = int(input("ID do Microfone: "))
    sd.default.device = (in_id, None) # Output não importa aqui

    input("\nPressione ENTER e dê PLAY no celular AO MESMO TEMPO...")

    # Grava 7 segundos (5 bits + margem de segurança)
    duration = 7 
    print(" GRAVANDO...")
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    print("Gravação finalizada.")

    # Achata o array (de 2D para 1D) e normaliza volume
    audio = audio.flatten()
    audio = audio / np.max(np.abs(audio)) 

    # Salva para conferência
    sf.write('captura_ar.wav', audio, SAMPLE_RATE)
    print("Áudio salvo em 'captura_ar.wav'.")

    # --- AJUSTE DE SINCRONIA ---
    # O computador gravou silêncio antes do som começar.
    # Precisamos achar onde o som começa para decodificar certo.
    print("\nSincronizando sinal...")

    # Procura o primeiro momento que o volume passa de 20%
    limiar_silencio = 0.2
    inicio_som = 0
    for i, sample in enumerate(audio):
        if abs(sample) > limiar_silencio:
            inicio_som = i
            break

    print(f"Som detectado na amostra {inicio_som}")

    # Corta o silêncio inicial
    audio_cortado = audio[inicio_som:]

    # Tenta decodificar
    print("\n--- RESULTADO ---")
    # Sabemos pelo roteiro que são 5 bits
    msg = decode_manchester(audio_cortado, 5)
    print(f"\nMensagem Decodificada: {msg}")