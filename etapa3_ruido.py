import numpy as np
import matplotlib.pyplot as plt

# --- CONFIGURAÇÕES ---
SAMPLE_RATE = 44100
BIT_DURATION = 0.05
FREQ_LOW = 440
FREQ_HIGH = 880
THRESHOLD = 660

# Mensagem descoberta na Etapa 2
MENSAGEM_REAL = "1110100111111011001101000"

# --- FUNÇÕES DE ÁUDIO (As mesmas de antes) ---
def generate_tone(frequency, duration):
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), False)
    tone = np.sin(2 * np.pi * frequency * t)
    return tone

def encode_nrz(data_bits):
    audio_signal = np.array([])
    for bit in data_bits:
        freq = FREQ_HIGH if bit == '1' else FREQ_LOW
        tone = generate_tone(freq, BIT_DURATION)
        audio_signal = np.concatenate([audio_signal, tone])
    return audio_signal

def detect_frequency(audio_segment):
    fft = np.fft.fft(audio_segment)
    freqs = np.fft.fftfreq(len(fft), 1/SAMPLE_RATE)
    magnitude = np.abs(fft[:len(fft)//2])
    freqs_positive = freqs[:len(freqs)//2]
    peak_idx = np.argmax(magnitude)
    return abs(freqs_positive[peak_idx])

def decode_nrz(audio_signal, num_bits):
    samples_per_bit = int(SAMPLE_RATE * BIT_DURATION)
    decoded_bits = ""
    for i in range(num_bits):
        start = i * samples_per_bit
        end = start + samples_per_bit
        # Analisa o miolo do bit
        segment = audio_signal[start+1000 : end-1000]
        freq = detect_frequency(segment)
        decoded_bits += '1' if freq > THRESHOLD else '0'
    return decoded_bits

# --- A FUNÇÃO DE RUÍDO (O Caos) ---
def adicionar_ruido(sinal, snr_db):
    # Calcula a potência do sinal original
    potencia_sinal = np.mean(sinal ** 2)

    # Converte SNR de dB para linear: SNR_linear = 10^(SNR_db / 10)
    snr_linear = 10 ** (snr_db / 10)

    # Calcula a potência do ruído necessária
    potencia_ruido = potencia_sinal / snr_linear

    # Gera ruído aleatório (gaussiano)
    ruido = np.random.normal(0, np.sqrt(potencia_ruido), len(sinal))

    return sinal + ruido

# --- ANÁLISE E GRÁFICO ---
if __name__ == "__main__":
    print(f"Analisando resistência a ruído para: {MENSAGEM_REAL}")
    print("-" * 50)
    print(f"{'SNR (dB)':<10} | {'Erros':<10} | {'Mensagem Decodificada'}")
    print("-" * 50)

    sinal_limpo = encode_nrz(MENSAGEM_REAL)

    # Vamos testar SNR de 10dB (bom) até -20dB (péssimo)
    lista_snr = range(10, -21, -2) 
    lista_erros = []

    for snr in lista_snr:
        # 1. Adiciona Ruído
        sinal_sujo = adicionar_ruido(sinal_limpo, snr)

        # 2. Tenta Decodificar
        decodificado = decode_nrz(sinal_sujo, len(MENSAGEM_REAL))

        # 3. Conta Erros
        erros = sum(1 for a, b in zip(MENSAGEM_REAL, decodificado) if a != b)
        lista_erros.append(erros)

        # Mostra na tela (resumido para não poluir)
        print(f"{snr:<10} | {erros:<10} | {decodificado[:10]}...")

    # --- PLOTAR GRÁFICO ---
    print("\nGerando gráfico...")
    plt.figure(figsize=(10, 6))
    plt.plot(lista_snr, lista_erros, 'r-o', linewidth=2)
    plt.title(f'Resistência a Ruído (NRZ) - {len(MENSAGEM_REAL)} bits')
    plt.xlabel('SNR (dB) - Quanto maior, mais limpo')
    plt.ylabel('Número de Erros')
    plt.grid(True)
    plt.gca().invert_xaxis() # Inverte o eixo X para mostrar o sinal piorando para a direita

    # Salva o gráfico
    plt.savefig('grafico_ruido.png')
    print("Gráfico salvo como 'grafico_ruido.png'. Abra a imagem para ver!")
    plt.show()