from tensorflow.keras import layers, models, Input, Model
from tensorflow import keras
from tensorflow.keras.optimizers import Adam

def create_model(input_shape=(2, 128, 1), num_classes=11):
    model = models.Sequential([

        layers.Conv2D(8, (2, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.MaxPooling2D((1, 2)),

        layers.Conv2D(16, (4, 4), activation='relu', padding='same'),
        layers.MaxPooling2D((1, 2)),

        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((1, 2)),

        layers.Conv2D(64, (4, 4), activation='relu', padding='same'),
        layers.MaxPooling2D((1, 2)),

        layers.Conv2D(128, (2, 2), activation='relu', padding='same'),
        layers.MaxPooling2D((1, 2)),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model




def create_model_with_snr(input_shape=(2, 128, 1), num_classes=11, learn_rate=0.001):
    # קלט 1 – הספקטרום
    spectrum_input = Input(shape=input_shape, name="spectrum_input")

    x = layers.Conv2D(16, (2, 3), activation='relu', padding='same')(spectrum_input)
    x = layers.MaxPooling2D((1, 2))(x)

    x = layers.Conv2D(32, (1, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((1, 2))(x)

    x = layers.Conv2D(64, (1, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((1, 2))(x)

    x = layers.Conv2D(128, (1, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((1, 2))(x)

    x = layers.Conv2D(256, (1, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((1, 2))(x)

    x = layers.Flatten()(x)

    # קלט 2 – SNR כסקלר
    snr_input = Input(shape=(1,), name="snr_input")

    # חיבור בין שני הנתיבים
    concatenated = layers.Concatenate()([x, snr_input])

    # Fully Connected
    x = layers.Dense(128, activation='relu')(concatenated)
    x = layers.Dropout(0.3)(x)

    output = layers.Dense(num_classes, activation='softmax', name="modulation_output")

    # בניית המודל
    model = Model(inputs=[spectrum_input, snr_input], outputs=output(x))
    optimizer = Adam(learning_rate=0.001)
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

