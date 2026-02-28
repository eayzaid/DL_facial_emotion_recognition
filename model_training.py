from keras.models import Sequential
from keras.layers import (Conv2D, MaxPooling2D, BatchNormalization,
                          Dense, Flatten, Input, Dropout)
from keras.layers import RandomZoom, RandomTranslation, RandomRotation, RandomFlip
from keras.layers import LeakyReLU
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.losses import CategoricalCrossentropy
from load_data import load_training_dataset, load_testing_dataset
from data_preprocessing import get_class_weights
from utils import generate_confusion_matrix , save_model

## Model Creation 

def create_model():
    model = Sequential([
        Input(shape=(48, 48, 1)),

        ## Data Augmentation
        RandomZoom(height_factor=(-0.05, 0.05)),
        RandomTranslation(height_factor=(-0.05, 0.05), width_factor=(-0.05, 0.05)),
        RandomRotation(factor=(-0.05, 0.05)),
        RandomFlip("horizontal"),

        ## Block 1 — 64 filters
        Conv2D(64, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Conv2D(64, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        MaxPooling2D((2, 2), strides=(2, 2)),

        ## Block 2 — 96 filters
        Conv2D(96, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Conv2D(96, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Conv2D(96, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        MaxPooling2D((2, 2), strides=(2, 2)),

        ## Block 3 — 128 filters
        Conv2D(128, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Conv2D(128, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Conv2D(128, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        MaxPooling2D((2, 2), strides=(2, 2)),

        ## Block 4 — 256 filters
        Conv2D(256, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Conv2D(256, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Conv2D(256, kernel_size=(3, 3), padding='same'),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        MaxPooling2D((2, 2), strides=(2, 2)),

        ## Dense Head
        Flatten(),

        Dense(512, kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Dropout(0.5),

        Dense(512, kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        LeakyReLU(alpha=0.01),
        Dropout(0.5),

        Dense(7, activation='softmax')  # 7 emotion classes
    ])
    return model

def train_model():

    print("Loading Training Data...")
    XTrain, YTrain = load_training_dataset()
    print("Loading Testing Data...")
    XTest, YTest = load_testing_dataset()

    class_weights = get_class_weights(YTrain, max_weight=4)
    model = create_model()

    early_stopping_callback = EarlyStopping(
        patience=15, restore_best_weights=True, verbose=1
    )

    lr_scheduler = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    )

    model.compile(
        optimizer=Adam(learning_rate=0.0003),
        loss=CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"]
    )

    print("Commencing Training...")
    history = model.fit(
        x=XTrain, y=YTrain,
        batch_size=64,
        epochs=75,
        class_weight=class_weights,
        validation_data=(XTest, YTest),
        shuffle=True,
        callbacks=[early_stopping_callback, lr_scheduler]
    )
    print("Training complete.")

    save_model(model)
    
    generate_confusion_matrix(model, XTrain, YTrain, "Validation Matrix on Training")
    generate_confusion_matrix(model, XTest, YTest, "Validation Matrix on Testing")

    return model, history

train_model()