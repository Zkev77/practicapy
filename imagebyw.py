import cv2

import matplotlib.pyplot as plt

import numpy as np

imagen = cv2.imread ("aal.jpg")

print("Valores originales de la imagen")
print(imagen)

print("Tamaño original de la imagen:", imagen.shape)

imagen_gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

imagen_pequena = cv2.resize(imagen_gris, (64,64))

print("Tamaño reducido de la imagen:", imagen_pequena.shape)

imagen_decimal = imagen_pequena.astype(float)

imagen_normalizada = imagen_decimal / 255.0

print(imagen_normalizada[:5,:5])

vector_imagen = imagen_normalizada.flatten()

print("Tamaño del vector para la red neuronal:", vector_imagen.shape)

plt.imshow(imagen_pequena, cmap='gray')

plt.show() 
