import numpy as np
import sounddevice as sd
import time

# --- CONFIGURAÇÕES ---
SAMPLE_RATE = 44100
BIT_DURATION = 1.0  # 1 segundo por bit (lento para ouvirmos bem)
FREQ_LOW = 440      # Bit 0 (Lá)
FREQ_HIGH = 880     # Bit 1 (Lá agudo)

# --- FUNÇÃO GERADORA DE TOM ---
def generate_tone(frequency, duration, sample_rate=SAMPLE_RATE):
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(2 * np.pi * frequency * t)
    # Janela de Hanning para suavizar o som (evitar "tec tec")
    window = np.hanning(len(tone))
    return tone * window

# --- FUNÇÃO QUE TRANSFORMA BITS EM SOM (NRZ) ---
def encode_nrz(data_bits):
    audio_signal = np.array([])
    print(f"\nCodificando bits: {data_bits}")

    for i, bit in enumerate(data_bits):
        if bit == '1':
            freq = FREQ_HIGH
            print(f"  Bit {i}: '1' -> {freq} Hz (Agudo)")
        else:
            freq = FREQ_LOW
            print(f"  Bit {i}: '0' -> {freq} Hz (Grave)")

        tone = generate_tone(freq, BIT_DURATION)
        audio_signal = np.concatenate([audio_signal, tone])

    return audio_signal

# --- EXECUÇÃO PRINCIPAL ---
if __name__ == "__main__":
    print("--- CONFIGURAÇÃO DE AUDIO ---")
    # Pergunta os IDs que você anotou no Passo 3
    in_id = int(input("Digite o ID do seu MICROFONE: "))
    out_id = int(input("Digite o ID do seu ALTO-FALANTE: "))

    try:
        sd.default.device = (in_id, out_id)

        # Sequência de teste do laboratório
        bits_teste = "11001"

        print("\nGerando sinal de áudio...")
        sinal = encode_nrz(bits_teste)

        print(f"\nReproduzindo agora! (Duração: {len(bits_teste)} segundos)")
        print("Escute: Agudo, Agudo, Grave, Grave, Agudo")

        sd.play(sinal, SAMPLE_RATE)
        sd.wait() # Espera o som terminar
        print("\nReprodução finalizada.")

    except Exception as e:
        print(f"\nERRO: {e}")
        print("Verifique se os IDs de áudio estão corretos.")