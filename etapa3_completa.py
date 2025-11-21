import numpy as np
import matplotlib.pyplot as plt

# --- CONFIGURAÇÕES (Alta velocidade para ver os erros) ---
SAMPLE_RATE = 44100
BIT_DURATION = 0.05  # 20 bits por segundo 
FREQ_LOW = 440
FREQ_HIGH = 880
THRESHOLD = 660

MENSAGEM = "1110100111111011001101000"

# --- FUNÇÕES BASE ---
def generate_tone(frequency, duration):
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), False)
    tone = np.sin(2 * np.pi * frequency * t)
    return tone

def detect_frequency(audio_segment):
    if len(audio_segment) == 0: return 0
    fft = np.fft.fft(audio_segment)
    freqs = np.fft.fftfreq(len(fft), 1/SAMPLE_RATE)
    magnitude = np.abs(fft[:len(fft)//2])
    peak_idx = np.argmax(magnitude)
    return abs(freqs[:len(freqs)//2][peak_idx])

def adicionar_ruido(sinal, snr_db):
    potencia_sinal = np.mean(sinal ** 2)
    snr_linear = 10 ** (snr_db / 10)
    potencia_ruido = potencia_sinal / snr_linear
    return sinal + np.random.normal(0, np.sqrt(potencia_ruido), len(sinal))

# --- MODULAÇÃO/DEMODULAÇÃO NRZ ---
def encode_nrz(data_bits):
    sinal = np.array([])
    for bit in data_bits:
        freq = FREQ_HIGH if bit == '1' else FREQ_LOW
        sinal = np.concatenate([sinal, generate_tone(freq, BIT_DURATION)])
    return sinal

def decode_nrz(audio, num_bits):
    samples = int(SAMPLE_RATE * BIT_DURATION)
    decoded = ""
    for i in range(num_bits):
        seg = audio[i*samples : (i+1)*samples]
        freq = detect_frequency(seg)
        decoded += '1' if freq > THRESHOLD else '0'
    return decoded

# --- MODULAÇÃO/DEMODULAÇÃO MANCHESTER ---
def encode_manchester(data_bits):
    sinal = np.array([])
    for bit in data_bits:
        # Manchester: divide o tempo do bit em 2
        # 1 = Alto -> Baixo | 0 = Baixo -> Alto
        if bit == '1':
            sinal = np.concatenate([sinal, generate_tone(FREQ_HIGH, BIT_DURATION/2)])
            sinal = np.concatenate([sinal, generate_tone(FREQ_LOW, BIT_DURATION/2)])
        else:
            sinal = np.concatenate([sinal, generate_tone(FREQ_LOW, BIT_DURATION/2)])
            sinal = np.concatenate([sinal, generate_tone(FREQ_HIGH, BIT_DURATION/2)])
    return sinal

def decode_manchester(audio, num_bits):
    samples = int(SAMPLE_RATE * BIT_DURATION)
    decoded = ""
    for i in range(num_bits):
        start = i * samples
        mid = start + samples // 2
        end = start + samples

        # Analisa primeira metade e segunda metade
        f1 = detect_frequency(audio[start:mid])
        f2 = detect_frequency(audio[mid:end])

        b1 = '1' if f1 > THRESHOLD else '0'
        b2 = '1' if f2 > THRESHOLD else '0'

        if b1 == '1' and b2 == '0': decoded += '1'
        elif b1 == '0' and b2 == '1': decoded += '0'
        else: decoded += 'E' # Erro de transição
    return decoded

# --- EXECUÇÃO DA COMPARAÇÃO ---
if __name__ == "__main__":
    print("Gerando dados comparativos...")

    # Gera os sinais limpos
    sinal_nrz = encode_nrz(MENSAGEM)
    sinal_manch = encode_manchester(MENSAGEM)

    snr_range = range(10, -22, -2)
    erros_nrz = []
    erros_manch = []

    print(f"{'SNR':<5} | {'Erro NRZ':<10} | {'Erro Manchester'}")
    print("-" * 35)

    for snr in snr_range:
        # Teste NRZ
        sujo_nrz = adicionar_ruido(sinal_nrz, snr)
        dec_nrz = decode_nrz(sujo_nrz, len(MENSAGEM))
        erro_n = sum(1 for a, b in zip(MENSAGEM, dec_nrz) if a != b)
        erros_nrz.append(erro_n)

        # Teste Manchester
        sujo_manch = adicionar_ruido(sinal_manch, snr)
        dec_manch = decode_manchester(sujo_manch, len(MENSAGEM))
        # Conta erros (inclusive 'E')
        erro_m = sum(1 for a, b in zip(MENSAGEM, dec_manch) if a != b)
        erros_manch.append(erro_m)

        print(f"{snr:<5} | {erro_n:<10} | {erro_m}")

    # --- GRÁFICO DUPLO ---
    plt.figure(figsize=(10, 6))
    plt.plot(snr_range, erros_nrz, 'r-o', label='NRZ (Mais Robusto)', linewidth=2)
    plt.plot(snr_range, erros_manch, 'b--s', label='Manchester', linewidth=2)

    plt.title(f'Comparação de Robustez: NRZ vs Manchester ({len(MENSAGEM)} bits)')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Número de Erros')
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.gca().invert_xaxis()

    plt.savefig('grafico_comparativo.png')
    print("\nGráfico salvo como 'grafico_comparativo.png'!")