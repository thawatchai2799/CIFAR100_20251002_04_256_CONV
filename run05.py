#--- 2025-10-02 23-33 – by Dr. Thawatchai Chomsiri -- CIFAR100 fromFile 
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Flatten, MaxPooling2D
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.layers import Flatten, Dense
import matplotlib.pyplot as plt
import datetime
import numpy as np
import os
import re
import math
import pickle

pi = 3.141592653589793

#def xasinlu(x):
#    L = tf.constant(-pi / 2, dtype=tf.float32)
#    R = tf.constant(3 * pi / 2, dtype=tf.float32)
#    CosX = tf.math.cos(x)
#    return tf.where(
#        x < L,
#        tf.zeros_like(x),
#        tf.where(
#            x < R,
#            x * ( ((1/(2 * pi)) * (x - CosX)) + (1/4) ),
#            x
#        )
#    )
    
def rs_xasinlu050(x):    # original xasinlu
    M = 0.5 # x position of the tip (-1 <= M <=  1)
    L = tf.constant( (M-1) * pi , dtype=tf.float32)
    R = L + 2
    OrgCenterX = 0.5
    offset = M - OrgCenterX
    CosX = tf.math.cos(x-offset)
    
    return tf.where(
        x < L,
        tf.zeros_like(x),
        tf.where(
            x < R,
            x * ( ((1/(2 * pi)) * ((x-offset) - tf.math.cos(x-offset))) + (1/4) ),
            x
        )
    )

def xasinlu000(x):    
    M = 0.0 # x position of the tip (-1 <= M <=  1)
    L = tf.constant( (M-1) * pi , dtype=tf.float32)
    R = L + 2
    OrgCenterX = 0.5
    offset = M - OrgCenterX
    CosX = tf.math.cos(x-offset)
    
    return tf.where(
        x < L,
        tf.zeros_like(x),
        tf.where(
            x < R,
            x * ( ((1/(2 * pi)) * ((x-offset) - tf.math.cos(x-offset))) + (1/4) ),
            x
        )
    )

def rs_xasinlu100(x):    
    M = 1.0 # x position of the tip (-1 <= M <=  1)
    L = tf.constant( (M-1) * pi , dtype=tf.float32)
    R = L + 2
    OrgCenterX = 0.5
    offset = M - OrgCenterX
    CosX = tf.math.cos(x-offset)
    
    return tf.where(
        x < L,
        tf.zeros_like(x),
        tf.where(
            x < R,
            x * ( ((1/(2 * pi)) * ((x-offset) - tf.math.cos(x-offset))) + (1/4) ),
            x
        )
    )

def ls_xasinlu100(x):    
    M = -1.0 # x position of the tip (-1 <= M <=  1)
    L = tf.constant( (M-1) * pi , dtype=tf.float32)
    R = L + 2
    OrgCenterX = 0.5
    offset = M - OrgCenterX
    CosX = tf.math.cos(x-offset)
    
    return tf.where(
        x < L,
        tf.zeros_like(x),
        tf.where(
            x < R,
            x * ( ((1/(2 * pi)) * ((x-offset) - tf.math.cos(x-offset))) + (1/4) ),
            x
        )
    )

def ls_xasinlu050(x):    
    M = -0.5 # x position of the tip (-1 <= M <=  1)
    L = tf.constant( (M-1) * pi , dtype=tf.float32)
    R = L + 2
    OrgCenterX = 0.5
    offset = M - OrgCenterX
    CosX = tf.math.cos(x-offset)
    
    return tf.where(
        x < L,
        tf.zeros_like(x),
        tf.where(
            x < R,
            x * ( ((1/(2 * pi)) * ((x-offset) - tf.math.cos(x-offset))) + (1/4) ),
            x
        )
    )

def lsgelu(x):    # Left-Shifted GELU with S=1
    return x * 0.5 * (1 + tf.math.erf((x + 1.5) / tf.sqrt(2.0)))
    

def lsgelus157(x):    # Left-Shifted GELU with S = Pi/2 = 1.570796326794897
    S = pi/2
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelus314(x):    # Left-Shifted GELU with S = Pi = 3.141592653589793
    S = pi
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))


def rsgelus157(x):    # Right-Shifted GELU with S = Pi/2 = 1.570796326794897
    S = pi/2
    return x * 0.5 * (1 + tf.math.erf((x - S) / tf.sqrt(2.0)))

def rsgelus314(x):    # Right-Shifted GELU with S = Pi = 3.141592653589793
    S = pi
    return x * 0.5 * (1 + tf.math.erf((x - S) / tf.sqrt(2.0)))


#--------------------------
def lsgelu9999(x):    
    S=3.71901648546
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelu9950(x):    
    S=2.57582930355
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelu9900(x):    
    S=2.32634787404
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelu9750(x):    
    S=1.95996398454
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelu9500(x):    
    S=1.64485362695
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

#-----
def lsgelu9332(x): # LSGELU   
    S=1.5
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

#-----
def lsgelu9250(x):    
    S=1.43953147094
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelu9000(x):    
    S=1.28155156554
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelu8000(x):    
    S=0.841621233573
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelu7500(x):    
    S=0.674489750196
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

def lsgelu6666(x):    
    S=0.430727299295
    return x * 0.5 * (1 + tf.math.erf((x + S) / tf.sqrt(2.0)))

#-----
def lsgelu2(x):    # Left-Shifted GELU with 2 range
    return tf.where(
        x >= 0,
        x, 
        x * 0.5 * (1 + tf.math.erf((x + 1.5) / tf.sqrt(2.0)))
    ) 

def lsgelu3(x):    # Left-Shifted GELU with 3 range
    L = -3.00
    return tf.where(
        x >= 0,
        x,
        tf.where(
            x >= L,
            x * 0.5 * (1 + tf.math.erf((x + 1.5) / tf.sqrt(2.0))),
            tf.zeros_like(x)
        )
    ) 


print(f"\nBEGIN at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

def load_cifar100_batch(file_path):
    with open(file_path, 'rb') as f:
        batch = pickle.load(f, encoding='bytes')
    images = batch[b'data']
    labels = batch[b'fine_labels']
    images = images.reshape(-1, 3, 32, 32).transpose(0,2,3,1)
    return images, labels

folder_path = '../cifar-100-python'

# Load training batches
train_images_list = []
train_labels_list = []

for i in range(1, 6):
    file_path = os.path.join(folder_path, 'train')
    imgs, lbls = load_cifar100_batch(file_path)

x_train = np.array(imgs)
y_train = np.array(lbls)

# Load test batch file
test_batch_path = os.path.join(folder_path, 'test')
x_test, y_test = load_cifar100_batch(test_batch_path)

# Convert data to float and normalize 0-1.
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Convert labels to one-hot
y_train = to_categorical(y_train, 100)
y_test = to_categorical(y_test, 100)

activations_list = {
#    "XASINLU": xasinlu,

#    "RSXASINLU150": rs_xasinlu150,
#    "RSGELUS157": rsgelus157,
    
    "RSXASINLU100": rs_xasinlu100,
    "RSGELUS314": rsgelus314,
    
#    "LSGELU9999": lsgelu9999,
#    "LSGELU9950": lsgelu9950,
#    "LSGELU9900": lsgelu9900,
#    "LSGELU9750": lsgelu9750,
#    "LSGELU9500": lsgelu9500,
#    "LSGELU9332": lsgelu9332, # LSGELU
#    "LSGELU9250": lsgelu9250,
#    "LSGELU9000": lsgelu9000,
#    "LSGELU8000": lsgelu8000,
#    "LSGELU7500": lsgelu7500,
#    "LSGELU6666": lsgelu6666,
    
#    'GELU': tf.nn.gelu,
#    'ELU': tf.nn.elu,
#    'ReLU': tf.nn.relu,
#    'Swish': tf.nn.swish,   
    
}

epochs = 101  ################
num_runs = 1  ###############

results = {
    'activation': [],
    'accuracy_per_epoch': []
}
accuracy_summary = {}

for run_idx in range(num_runs):
    print(f"\n--- Run {run_idx:03d} of {num_runs-1:03d} ---")
    results = {}
    accuracy_results = {}
    loss_results = {}
    
    for act_name, act_fn in activations_list.items():
        print(f"Running: Activation={act_name} at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        """
        # Create an Input layer
        inputs = tf.keras.Input(shape=(32, 32, 3))
        x = Conv2D(64, (3, 3), activation=act_fn)(inputs)
        x = MaxPooling2D((2, 2))(x)
        x = Conv2D(128, (3, 3), activation=act_fn)(x)
        x = MaxPooling2D((2, 2))(x)
        x = Flatten()(x)
        #x = Dense(256, activation=act_fn)(x)
        x = Dense(128, activation=act_fn)(x)
        """
        
        # Create an Input layer
        inputs = tf.keras.Input(shape=(32, 32, 3))
        x = Conv2D(128, (3, 3), activation=act_fn)(inputs)
        x = MaxPooling2D((2, 2))(x)
        x = Conv2D(128, (3, 3), activation=act_fn)(x)
        x = MaxPooling2D((2, 2))(x)
        x = Flatten()(x)
        
        x = Dense(256, activation=act_fn)(x)
        x = Dense(256, activation=act_fn)(x)
        x = Dense(256, activation=act_fn)(x)
        x = Dense(256, activation=act_fn)(x)
        
        outputs = Dense(100, activation='softmax')(x)
        # Build a model
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        # Compile the model
        model.compile(optimizer='adam',
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        
        # Training model
        history = model.fit(x_train, y_train, epochs=epochs, batch_size=64, validation_split=0.2)

        print(f"Running: Activation={act_name} at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        results[act_name] = {key: np.array(val) for key, val in history.history.items()}
        print(f"Details in results for round {run_idx:03d}:")
        for act_name, metrics_dict in results.items():
            print(f"\nActivation: {act_name}")
            for metric_name, metric_values in metrics_dict.items():
                print(f"  {metric_name}: {metric_values}")


        np.savez(f"accuracy_{run_idx:03d}_{act_name}.npz", accuracy=np.array(history.history['accuracy']))
        np.savez(f"loss_{run_idx:03d}_{act_name}.npz", loss=np.array(history.history['loss']))
        
        accuracy_results[act_name] = np.array(history.history['accuracy'])
        loss_results[act_name] = np.array(history.history['loss'])

        
    print(f" ----- Data -------- ")
    results[act_name] = {key: np.array(val) for key, val in history.history.items()}
    print(f"Details in results for round {run_idx:03d}:")
    for act_name, metrics_dict in results.items():
        print(f"\nActivation: {act_name}")
        for metric_name, metric_values in metrics_dict.items():
            print(f"  {metric_name}: {metric_values}")

    print(f" ------------------- ")
    #np.savez(f"accuracy_{run_idx:03d}.npz", **accuracy_results)
    #np.savez(f"loss_{run_idx:03d}.npz", **loss_results)

print(f"\nEND at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
