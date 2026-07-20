import tensorflow as tf

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("=" * 50)
print("MNIST DATASET LOADED SUCCESSFULLY")
print("=" * 50)

print("Training Images :", x_train.shape)
print("Testing Images  :", x_test.shape)

# Normalize Images (0-255 → 0-1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# Add Channel Dimension
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print("\nAfter Preprocessing")
print("Training Shape :", x_train.shape)
print("Testing Shape  :", x_test.shape)

# -----------------------------
# Build CNN Model
# -----------------------------

model = tf.keras.models.Sequential([

    tf.keras.layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(28,28,1)
    ),

    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    tf.keras.layers.MaxPooling2D((2,2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation='relu'
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        10,
        activation='softmax'
    )

])

# Compile Model

model.compile(

    optimizer='adam',

    loss='sparse_categorical_crossentropy',

    metrics=['accuracy']

)

print("\nCNN Model Created Successfully!\n")

model.summary()

# -----------------------------
# Train Model
# -----------------------------

print("\nTraining Started...\n")

history = model.fit(

    x_train,

    y_train,

    epochs=5,

    validation_data=(x_test, y_test),

    batch_size=32,

    verbose=1

)# -----------------------------
# Evaluate Model
# -----------------------------

loss, accuracy = model.evaluate(x_test, y_test)

print("\n" + "=" * 50)
print(f"Final Accuracy : {accuracy*100:.2f}%")
print("=" * 50)
# -----------------------------
# Save Model
# -----------------------------

model.save("models/digit_recognizer.keras")

print("\nModel Saved Successfully!")