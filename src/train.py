from statistics import _Kernel
from utils import *;
from preprocess import *;


# *** Building a Convolutional Neural Network (CNN) ***

import tensorflow as tf
from tensorflow import keras

num_of_classes = 2
model = keras.Sequential()

model.add(keras.layers.Conv2D(32, Kernel_size=(3,3), activation = 'relu', input_shape= (128,128,3)))
model.add(keras.layers.MaxPooling2D(pool_size=(2,2)))

model.add(keras.layers.Conv2D(32, Kernel_size=(3,3), activation = 'relu'))
model.add(keras.layers.MaxPooling2D(pool_size=(2,2)))

model.add(keras.layers.Flatten())