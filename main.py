import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

#--membaca citra--
filename = 'citra_input.jpeg'
img = cv2.imread(filename)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

if img is None:
    print("Error: Gambar tidak Dtitemukan. Pastikan nama file benar")
else:
    print(f"Gambar '{filename} berhasil dimuat.")

#--representasi matriks dan vektor--
print("\n--- 2. Representasi Matriks dan Vektor ---")
matrix_5x5 = img_rgb[0:5, 0:5, 0]
vector_flattened = matrix_5x5.flatten()

print("Representasi Matriks (5x5, Channel R):")
print(matrix_5x5)
print("\nRepresentasi Vektor (flattened Array):")
print(vector_flattened)

#---analisis parameter citra---
print("\n--- 3. Analisi Parameter Citra ---")
height, width, channels = img.shape
dtype = img.dtype
bit_depth = 8

print(f"1. Resolusi Spasial: {width} x {height} piksel")
print(f"2. Bit Depth: {bit_depth}-bit per channel")
print(f" Total Intensitas Warna per channel: 2^{bit_depth} = {2**bit_depth} tingkat")

gcd = np.gcd(width, height)
print(f"3. Aspect Ratio: {width/gcd:.0f}:{height/gcd:.0f} (Desimal: {width/height:.2f})")

memory_size_bytes = width * height * channels * (bit_depth / 8)
memory_size_kb = memory_size_bytes / 1024
memory_size_mb = memory_size_kb /1024
print(f"4. Ukuran Memori Mentah: {memory_size_kb:.2f} KB ({memory_size_mb:.2f} MB)")

new_width = width * 2
new_height = height * 2
new_bit_depth = bit_depth / 2
new_memory_bytes = new_width * new_height * channels * (new_bit_depth / 8)
new_memory_mb = new_memory_bytes / (1024 * 1024)

print("\n--- Perhitungan Hipotesis ---")
print(f"Jika Resolusi 2x dan Bit Depth 0.5x:")
print(f"Memori Baru: {new_memory_mb:.2f} MB")
print(f"Rasio Kenaikan: {new_memory_mb / memory_size_mb:.1f}x lipat")

print("\n--- 4. Manipulasi Dasar ---")

center_x, center_y = width // 2, height // 2
crop_size = 200
img_cropped = img_rgb[center_y-100:center_y+100, center_x-100:center_x+100]

img_resized = cv2.resize(img_rgb, (width//2, height//2))

img_rotated = cv2.rotate(img_rgb, cv2.ROTATE_90_CLOCKWISE)

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.title("Original")
plt.imshow(img_rgb)
plt.axis('off')

plt.subplot(2, 2, 2)
plt.title("cropped (center)")
plt.imshow(img_cropped)
plt.axis('off')

plt.subplot(2, 2, 3)
plt.title("Resized (50%)")
plt.imshow(img_resized)
plt.axis('off')

plt.subplot(2, 2, 4)
plt.title("Rotated 90 Deg")
plt.imshow(img_rotated)
plt.axis('off')

plt.tight_layout()
plt.show()