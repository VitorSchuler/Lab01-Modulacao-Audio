import numpy as np
import soundfile as sf
import os

# --- CONFIGURAÇÕES ---
SAMPLE_RATE = 44100
BIT_DURATION = 1.0 
THRESHOLD = 660     # Limiar (Média entre 440 e 880)

# --- DETECTOR DE FREQUÊNCIA (O Ouvido) ---
def detect_frequency(audio_segment, sample_rate=SAMPLE_RATE):
    if len(audio_segment) == 0: return 0
    fft = np.fft.fft(audio_segment)
    freqs = np.fft.fftfreq(len(fft), 1/sample_rate)
    magnitude = np.abs(fft[:len(fft)//2])
    freqs_positive = freqs[:len(freqs)//2]
    if len(magnitude) == 0: return 0
    peak_idx = np.argmax(magnitude)
    return abs(freqs_positive[peak_idx])

def frequency_to_bit(freq):
    return '1' if freq > THRESHOLD else '0'

# --- DECODIFICADOR NRZ ---
def decode_nrz(audio_signal, num_bits):
    samples_per_bit = int(SAMPLE_RATE * BIT_DURATION)
    decoded_bits = ""

    for i in range(num_bits):
        start = i * samples_per_bit
        end = start + samples_per_bit
        # Pega o miolo do bit para evitar ruído de transição
        segment = audio_signal[start + 1000 : end - 1000] 

        freq = detect_frequency(segment)
        decoded_bits += frequency_to_bit(freq)
    return decoded_bits

# --- DECODIFICADOR MANCHESTER ---
def decode_manchester(audio_signal, num_bits):
    samples_per_bit = int(SAMPLE_RATE * BIT_DURATION)
    decoded_bits = ""

    for i in range(num_bits):
        start = i * samples_per_bit
        mid = start + samples_per_bit // 2
        end = start + samples_per_bit

        # Analisa primeira metade e segunda metade
        # Margem de segurança de 1000 amostras nas bordas
        seg1 = audio_signal[start + 1000 : mid - 1000]
        seg2 = audio_signal[mid + 1000 : end - 1000]

        freq1 = detect_frequency(seg1)
        freq2 = detect_frequency(seg2)

        bit1 = frequency_to_bit(freq1)
        bit2 = frequency_to_bit(freq2)

        # Lógica Manchester:
        # Alto -> Baixo = 1
        # Baixo -> Alto = 0
        if bit1 == '1' and bit2 == '0':
            decoded_bits += '1'
        elif bit1 == '0' and bit2 == '1':
            decoded_bits += '0'
        else:
            decoded_bits += 'E' # Erro/Indefinido

    return decoded_bits

# --- PRINCIPAL ---
if __name__ == "__main__":
    print("--- DECODIFICADOR DE ARQUIVOS MISTERIOSOS ---")
    print("Certifique-se que o arquivo está na pasta 'dados_codificados'.")
    filename = input("Digite o nome do arquivo (ex: 12345.wav): ")

    path = os.path.join("dados_codificados", filename)

    try:
        audio, fs = sf.read(path)
        print(f"\nArquivo carregado com sucesso!")
        print(f"Taxa de amostragem: {fs} Hz")
        print(f"Duração total: {len(audio)/fs:.2f} segundos")

        # Calcula bits
        num_bits = int(len(audio) / fs / BIT_DURATION)
        print(f"Bits estimados: {num_bits}")

        print("\n--- TENTATIVA 1: NRZ ---")
        res_nrz = decode_nrz(audio, num_bits)
        print(f"Resultado: {res_nrz}")

        print("\n--- TENTATIVA 2: MANCHESTER ---")
        res_manchester = decode_manchester(audio, num_bits)
        print(f"Resultado: {res_manchester}")

    except FileNotFoundError:
        print("\nERRO: Arquivo não encontrado. Verifique o nome e a pasta.")
    except Exception as e:
        print(f"\nERRO: {e}")