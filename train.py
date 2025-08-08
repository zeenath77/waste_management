import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense,GlobalAveragePooling2D,BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

train="DATASET/TRAIN"
test="DATASET/TEST"

train_gen=ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    vertical_flip=True)

test_gen=ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    "train",
    target_size=(224, 224),
    class_mode="categorical",
    batch_size=32)

test_data = test_gen.flow_from_directory(
    "test",
    target_size=(224, 224),
    class_mode="categorical",
    batch_size=32
)
bmodel = MobileNetV2(weights="imagenet", input_shape=(224, 224, 3), include_top=False)
bmodel.trainable=False


x=bmodel.output
x=GlobalAveragePooling2D()(x)
x=BatchNormalization()(x)
x = Dense(132, activation='relu')(x)  
output = Dense(3, activation='softmax')(x)

modl = Model(inputs=bmodel.input, outputs=output)
modl.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

modl.fit(
    train_data,
    validation_data=test_data,
    epochs=1,
    callbacks=[early_stop]
)

# Unfreeze the top few layers of the base model
bmodel.trainable = True
  # Unfreeze from layer 100 onward
#from 0 to 969 except these last 30 models are used
for layer in bmodel.layers[:-31]:
    layer.trainable = False

# Recompile with lower learning rate
modl.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Fine-tune the model
modl.fit(train_data, validation_data=test_data, epochs=1, callbacks=[early_stop])

modl.save("waste_management.h5")