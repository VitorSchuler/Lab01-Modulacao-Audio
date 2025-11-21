import numpy as np
import soundfile as sf

# --- CONFIGURAÇÕES (Mesmas da Etapa 1) ---
SAMPLE_RATE = 44100
BIT_DURATION = 1.0 
FREQ_LOW = 440      # 0
FREQ_HIGH = 880     # 1
THRESHOLD = 660     # Limiar de decisão (Média entre 440 e 880)

# --- FUNÇÕES DE AUXÍLIO (Gerar Tom) ---
def generate_tone(frequency, duration, sample_rate=SAMPLE_RATE):
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = np.sin(2 * np.pi * frequency * t)
    return tone

def encode_nrz(data_bits):
    audio_signal = np.array([])
    for bit in data_bits:
        freq = FREQ_HIGH if bit == '1' else FREQ_LOW
        tone = generate_tone(freq, BIT_DURATION)
        audio_signal = np.concatenate([audio_signal, tone])
    return audio_signal

# --- O CÉREBRO DO RECEPTOR (FFT) ---
def detect_frequency(audio_segment, sample_rate=SAMPLE_RATE):
    # Aplica a Transformada de Fourier
    fft = np.fft.fft(audio_segment)
    freqs = np.fft.fftfreq(len(fft), 1/sample_rate)

    # Pega apenas a metade positiva do espectro (ignora espelhamento)
    magnitude = np.abs(fft[:len(fft)//2])
    freqs_positive = freqs[:len(freqs)//2]

    # Acha o índice da frequência com maior energia (pico)
    peak_idx = np.argmax(magnitude)
    detected_freq = abs(freqs_positive[peak_idx])

    return detected_freq

def decode_nrz(audio_signal, num_bits, sample_rate=SAMPLE_RATE):
    samples_per_bit = int(sample_rate * BIT_DURATION)
    decoded_bits = ""

    print(f"\n--- Iniciando Decodificação de {num_bits} bits ---")

    for i in range(num_bits):
        # Corta o pedaço do áudio correspondente a 1 bit
        start = i * samples_per_bit
        end = start + samples_per_bit
        segment = audio_signal[start:end]

        # Detecta a frequência desse pedaço
        freq = detect_frequency(segment, sample_rate)

        # Decide se é 0 ou 1 baseada no Threshold (660Hz)
        bit = '1' if freq > THRESHOLD else '0'
        decoded_bits += bit

        # Mostra o processo
        tipo = "AGUDO" if bit == '1' else "GRAVE"
        print(f"  Segmento {i+1}: Detectado {freq:.1f} Hz -> {tipo} -> Bit '{bit}'")

    return decoded_bits

# --- EXECUÇÃO ---
if __name__ == "__main__":
    # 1. Definir uma mensagem secreta em bits
    mensagem_original = "1010100000001111110000010101010111000" # Exemplo do notebook
    print(f"Mensagem Original: {mensagem_original}")

    # 2. O computador "fala" (Modulação)
    print("Modulando sinal (criando o som)...")
    sinal_audio = encode_nrz(mensagem_original)

    # 3. O computador "escuta" e traduz (Demodulação)
    print("Decodificando sinal...")
    mensagem_recuperada = decode_nrz(sinal_audio, len(mensagem_original))

    # 4. Resultado
    print("\n--- RESULTADO ---")
    print(f"Enviado:   {mensagem_original}")
    print(f"Recebido:  {mensagem_recuperada}")

    if mensagem_original == mensagem_recuperada:
        print("SUCESSO! A transmissão foi perfeita.")
    else:
        print("FALHA! Houve erros na transmissão.")

    # BONUS: Salvar em arquivo para ouvirs
    sf.write('teste_decodificacao.wav', sinal_audio, SAMPLE_RATE)
    print("\nUm arquivo 'teste_decodificacao.wav' foi salvo na pasta.")