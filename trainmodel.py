from function import *
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import LSTM, Dense, Masking
from keras.callbacks import TensorBoard
import numpy as np
import os

label_map = {label: num for num, label in enumerate(actions)}
sequences, labels = [], []

# First, collect all sequences and find the maximum length
all_sequences = []
for action in actions:
    for sequence in range(no_sequences):
        sequence_path = os.path.join(DATA_PATH, action, str(sequence))
        if not os.path.exists(sequence_path):
            continue
            
        window = []
        valid_sequence = True
        
        for frame_num in range(sequence_length):
            frame_path = os.path.join(sequence_path, f"{frame_num}.npy")
            if not os.path.exists(frame_path):
                valid_sequence = False
                break
                
            res = np.load(frame_path, allow_pickle=True)
            if frame_num == 0 and sequence == 0:
                print(f"Shape of first frame: {res.shape}")
            window.append(res)
            
        if valid_sequence and len(window) == sequence_length:
            all_sequences.append((window, label_map[action]))

# Now process all sequences to have consistent shapes
max_length = sequence_length
desired_shape = (21 * 3,)  # 21 landmarks * (x,y,z)

for window, label in all_sequences:
    processed_window = []
    for frame in window:
        # Ensure each frame has the correct shape
        if frame.shape == ():  # Handle empty frames
            frame = np.zeros(desired_shape)
        elif len(frame.shape) == 1 and frame.shape[0] == 63:  # Already correct shape
            pass
        else:
            # Try to reshape or pad the frame
            if frame.size >= 63:
                frame = frame.reshape(-1)[:63]  # Take first 63 elements if too large
            else:
                # Pad with zeros if too small
                padded = np.zeros(63)
                padded[:frame.size] = frame.flat[:]
                frame = padded
        processed_window.append(frame)
    
    # Ensure we have exactly sequence_length frames
    while len(processed_window) < max_length:
        processed_window.append(np.zeros(desired_shape))
    processed_window = processed_window[:max_length]
    
    sequences.append(processed_window)
    labels.append(label)

# Convert sequences to numpy array
X = np.array(sequences)
print(f"Final X shape: {X.shape}")
print(f"Number of sequences: {len(sequences)}")
print(f"Sequence length: {len(sequences[0]) if sequences else 0}")
print(f"Frame shape: {sequences[0][0].shape if sequences else 'N/A'}")

y = to_categorical(labels).astype(int)
print(f"y shape: {y.shape}")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

log_dir = os.path.join('Logs')
tb_callback = TensorBoard(log_dir=log_dir)
model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30,63)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))
res = [.7, 0.2, 0.1]

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
model.fit(X_train, y_train, epochs=200, callbacks=[tb_callback])
model.summary()

model_json = model.to_json()
with open("model.json", "w") as json_file:
    json_file.write(model_json)
model.save('model.h5')