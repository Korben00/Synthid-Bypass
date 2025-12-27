#!/usr/bin/env python3
"""
Frequency-based attack on SynthID watermarks
"""

import numpy as np
import cv2
import os
from pathlib import Path

def analyze_spectrum(image_path, output_path):
    """Analyze and save frequency spectrum of an image"""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # FFT
    f = np.fft.fft2(img.astype(float))
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1)

    # Normalize for visualization
    magnitude = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min()) * 255
    cv2.imwrite(str(output_path), magnitude.astype(np.uint8))
    return magnitude

def compare_spectrums(before_path, after_path, diff_path):
    """Compare spectrums of before/after to find watermark frequencies"""
    img_before = cv2.imread(str(before_path), cv2.IMREAD_GRAYSCALE)
    img_after = cv2.imread(str(after_path), cv2.IMREAD_GRAYSCALE)

    if img_before is None or img_after is None:
        return None

    # Resize if different sizes
    if img_before.shape != img_after.shape:
        img_after = cv2.resize(img_after, (img_before.shape[1], img_before.shape[0]))

    # FFT both
    f_before = np.fft.fft2(img_before.astype(float))
    f_after = np.fft.fft2(img_after.astype(float))

    fshift_before = np.fft.fftshift(f_before)
    fshift_after = np.fft.fftshift(f_after)

    mag_before = np.abs(fshift_before)
    mag_after = np.abs(fshift_after)

    # Difference = where the watermark lives
    diff = np.abs(mag_before - mag_after)
    diff_log = 20 * np.log(diff + 1)
    diff_norm = (diff_log - diff_log.min()) / (diff_log.max() - diff_log.min() + 1e-10) * 255

    cv2.imwrite(str(diff_path), diff_norm.astype(np.uint8))
    return diff

def frequency_attack(image_path, output_path, strength=0.15, low_freq_preserve=0.1):
    """Attack watermark by perturbing mid/high frequencies"""
    img = cv2.imread(str(image_path))
    if img is None:
        return False

    channels = cv2.split(img)
    result_channels = []

    for channel in channels:
        # FFT
        f = np.fft.fft2(channel.astype(float))
        fshift = np.fft.fftshift(f)

        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2

        # Distance from center
        y, x = np.ogrid[:rows, :cols]
        dist = np.sqrt((x - ccol)**2 + (y - crow)**2)
        max_dist = np.sqrt(crow**2 + ccol**2)

        # Preserve low frequencies (main content)
        low_freq_radius = max_dist * low_freq_preserve

        # Create perturbation - stronger for higher frequencies
        np.random.seed(42)  # Reproducible
        noise = np.random.normal(0, strength, (rows, cols))
        freq_weight = np.clip((dist - low_freq_radius) / (max_dist - low_freq_radius), 0, 1)

        # Apply weighted noise
        fshift_attacked = fshift * (1 + noise * freq_weight)

        # Inverse FFT
        f_ishift = np.fft.ifftshift(fshift_attacked)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        img_back = np.clip(img_back, 0, 255).astype(np.uint8)

        result_channels.append(img_back)

    result = cv2.merge(result_channels)
    cv2.imwrite(str(output_path), result)
    return True

def lowpass_attack(image_path, output_path, sigma=1.0, high_freq_factor=0.5):
    """Attack by attenuating high frequencies"""
    img = cv2.imread(str(image_path))
    if img is None:
        return False

    # Separate low and high frequencies
    low_freq = cv2.GaussianBlur(img, (0, 0), sigma)
    high_freq = img.astype(float) - low_freq.astype(float)

    # Attenuate high frequencies (where watermark hides)
    high_freq_modified = high_freq * high_freq_factor

    # Add slight noise to break patterns
    noise = np.random.normal(0, 1.5, high_freq.shape)
    high_freq_modified += noise

    # Recombine
    result = low_freq.astype(float) + high_freq_modified
    result = np.clip(result, 0, 255).astype(np.uint8)

    cv2.imwrite(str(output_path), result)
    return True

def notch_filter_attack(image_path, output_path, num_notches=8):
    """Attack using notch filters at suspected watermark frequencies"""
    img = cv2.imread(str(image_path))
    if img is None:
        return False

    channels = cv2.split(img)
    result_channels = []

    for channel in channels:
        f = np.fft.fft2(channel.astype(float))
        fshift = np.fft.fftshift(f)

        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2

        # Create notch filter mask
        mask = np.ones((rows, cols), np.float32)

        # Add notches at various frequencies (ring pattern)
        y, x = np.ogrid[:rows, :cols]
        dist = np.sqrt((x - ccol)**2 + (y - crow)**2)
        max_dist = np.sqrt(crow**2 + ccol**2)

        for i in range(1, num_notches + 1):
            radius = max_dist * (i / (num_notches + 1))
            ring_mask = np.abs(dist - radius) < (max_dist * 0.02)
            mask[ring_mask] *= 0.7  # Attenuate these frequencies

        # Apply mask
        fshift_filtered = fshift * mask

        # Inverse FFT
        f_ishift = np.fft.ifftshift(fshift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        img_back = np.abs(img_back)
        img_back = np.clip(img_back, 0, 255).astype(np.uint8)

        result_channels.append(img_back)

    result = cv2.merge(result_channels)
    cv2.imwrite(str(output_path), result)
    return True


def main():
    base_dir = Path("/home/user/Synthid-Bypass")
    before_dir = base_dir / "examples_before"
    after_dir = base_dir / "examples_after"

    # Create output directories
    analysis_dir = base_dir / "frequency_analysis"
    attack_dir = base_dir / "frequency_attack_results"
    analysis_dir.mkdir(exist_ok=True)
    attack_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("FREQUENCY ANALYSIS - SynthID Watermark")
    print("=" * 60)

    # Analyze first image
    test_img = "01.png"
    before_path = before_dir / test_img
    after_path = after_dir / test_img

    print(f"\n[1] Analyzing spectrums for {test_img}...")

    # Save spectrums
    analyze_spectrum(before_path, analysis_dir / "spectrum_before.png")
    analyze_spectrum(after_path, analysis_dir / "spectrum_after.png")
    print(f"    Saved: spectrum_before.png, spectrum_after.png")

    # Compare spectrums
    compare_spectrums(before_path, after_path, analysis_dir / "spectrum_diff.png")
    print(f"    Saved: spectrum_diff.png (shows where watermark lives)")

    print(f"\n[2] Testing frequency attacks on {test_img}...")

    # Test different attacks
    attacks = [
        ("freq_attack_light", lambda i, o: frequency_attack(i, o, strength=0.1)),
        ("freq_attack_medium", lambda i, o: frequency_attack(i, o, strength=0.2)),
        ("freq_attack_strong", lambda i, o: frequency_attack(i, o, strength=0.3)),
        ("lowpass_light", lambda i, o: lowpass_attack(i, o, sigma=0.8, high_freq_factor=0.7)),
        ("lowpass_medium", lambda i, o: lowpass_attack(i, o, sigma=1.2, high_freq_factor=0.5)),
        ("lowpass_strong", lambda i, o: lowpass_attack(i, o, sigma=1.5, high_freq_factor=0.3)),
        ("notch_filter", lambda i, o: notch_filter_attack(i, o, num_notches=8)),
    ]

    for name, attack_fn in attacks:
        output_path = attack_dir / f"{name}_{test_img}"
        attack_fn(before_path, output_path)
        print(f"    Saved: {name}_{test_img}")

    print(f"\n[3] Applying best attacks to all images...")

    # Apply medium attacks to all images
    for img_file in sorted(before_dir.glob("*.png")):
        name = img_file.name

        # Frequency attack
        frequency_attack(
            img_file,
            attack_dir / f"freq_{name}",
            strength=0.2
        )

        # Lowpass attack
        lowpass_attack(
            img_file,
            attack_dir / f"lowpass_{name}",
            sigma=1.2,
            high_freq_factor=0.5
        )

    print(f"    Processed all images with freq and lowpass attacks")

    print("\n" + "=" * 60)
    print("DONE!")
    print("=" * 60)
    print(f"\nResults saved to:")
    print(f"  - Analysis:  {analysis_dir}/")
    print(f"  - Attacks:   {attack_dir}/")
    print(f"\nNext step: Test these with SynthID detector to see if watermark is removed")

if __name__ == "__main__":
    main()
