from keras.models import Sequential
from keras.layers import Conv2D , MaxPooling2D , Dense , Flatten , Input ,Dropout ## this is for the CNN
from keras.layers import RandomZoom , RandomTranslation , RandomRotation ## this is for the data augmentation
from keras.optimizers import Adam
from load_data import load_training_dataset , load_testing_dataset
from data_preprocessing import get_class_weights
from utils import generate_confusion_matrix

## Model Creation 

def create_model() : 
    model = Sequential([
        Input(shape=(48, 48, 1)),
        
        ## Data Augmentation
        RandomZoom(height_factor=(-0.1,0.1)),
        RandomTranslation(height_factor=(-0.1,0.1),width_factor=(-0.1,0.1)),
        RandomRotation(factor=(-0.1,0.1)),

        ## Convolutional Layer
        Conv2D(32, kernel_size=(3,3),activation="relu"),
        MaxPooling2D((2, 2)),
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D((2, 2)),

        ## our Deep Neural Network
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5), # This layer is meant to deactivate neuron half of the time , to force learning 
        Dense(7, activation='softmax') # For 7 classes (e.g., Emotions)
        
    ])
    return model

def train_model() : 

    print("Loading Training Data...")
    XTrain , YTrain = load_training_dataset()
    print("Loading Testing Data...")
    XTest , YTest = load_testing_dataset()

    class_weights = get_class_weights(YTrain ,max_weight = 3)
    model = create_model()
    model.compile(optimizer=Adam(learning_rate=0.0001),loss="categorical_crossentropy",metrics=["accuracy"])

    print("Commencing Training...")
    history = model.fit(x=XTrain , y=YTrain , 
                        batch_size=64 , 
                        epochs = 5 , 
                        class_weight=class_weights,
                        validation_data=(XTest , YTest))
    print("Ending Training...")

    generate_confusion_matrix(model,XTest,YTest)
    
    return model , history

train_model()