import numpy as np
import matplotlib.pyplot as plt


SAMPLE_RATE = 5000
FREQUENCY = 5
NUM_CYCLES = 4


def sine_wave(time: np.ndarray, frequency: float) -> np.ndarray:
    return np.sin(2 * np.pi * frequency * time)


def square_wave(time: np.ndarray, frequency: float) -> np.ndarray:
    return np.where(np.sin(2 * np.pi * frequency * time) >= 0, 1.0, -1.0)


def sawtooth_wave(time: np.ndarray, frequency: float) -> np.ndarray:
    period = 1 / frequency
    return 2 * ((time / period) - np.floor(0.5 + (time / period)))


def compute_fft(signal: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    fft_values = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(signal.size, d=1 / sample_rate)
    magnitudes = np.abs(fft_values) / signal.size
    return frequencies, magnitudes


def main() -> None:
    duration = NUM_CYCLES / FREQUENCY
    time = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)

    waveforms = [
        ("Sine Wave", sine_wave(time, FREQUENCY)),
        ("Square Wave", square_wave(time, FREQUENCY)),
        ("Sawtooth Wave", sawtooth_wave(time, FREQUENCY)),
    ]

    fig, axes = plt.subplots(len(waveforms), 2, figsize=(14, 10))
    fig.suptitle("Time and Frequency Domain Waveforms", fontsize=16)

    for row, (title, signal) in enumerate(waveforms):
        freq_axis, magnitude = compute_fft(signal, SAMPLE_RATE)

        time_axis = axes[row, 0]
        time_axis.plot(time, signal, color="tab:blue")
        time_axis.set_title(f"{title} - Time Domain")
        time_axis.set_xlabel("Time (s)")
        time_axis.set_ylabel("Amplitude")
        time_axis.grid(True, alpha=0.3)

        freq_plot = axes[row, 1]
        freq_plot.stem(freq_axis, magnitude, basefmt=" ", linefmt="tab:orange", markerfmt=" ")
        freq_plot.set_title(f"{title} - Frequency Domain")
        freq_plot.set_xlabel("Frequency (Hz)")
        freq_plot.set_ylabel("Magnitude")
        freq_plot.set_xlim(0, 80)
        freq_plot.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
