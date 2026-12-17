"""Deep-learning model architectures for Chest X-Ray classification (NORMAL vs PNEUMONIA)."""

from __future__ import annotations

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras import layers, models


def build_custom_cnn(
    input_shape: tuple[int, int, int] = (256, 256, 1),
    dropout_rate: float = 0.4,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Build the custom grayscale CNN baseline (Option A, PDF-aligned).

    Uses 4 Conv-BN-MaxPool blocks + GlobalAveragePooling2D (avoids the multi-million
    parameter Flatten->Dense layer while preserving spatial Grad-CAM localization on
    'gradcam_conv_layer' at 16x16 resolution).
    """
    inputs = layers.Input(shape=input_shape, name="xray_input")

    # Stride-2 stem accepts exact 256x256x1 input while cutting early spatial FLOPs by 4x (CPU-friendly)
    x = layers.Conv2D(16, (3, 3), strides=2, padding="same", activation="relu", name="conv1")(inputs)  # 128x128
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)  # 64x64

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)  # 32x32

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)  # 16x16

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="gradcam_conv_layer")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.MaxPooling2D((2, 2), name="pool4")(x)  # 8x8

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(64, activation="relu", name="fc1")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="pneumonia_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CustomGrayscaleCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_mobilenetv2_transfer(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.35,
    learning_rate: float = 1e-3,
    trainable_backbone: bool = False,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """
    Build MobileNetV2 transfer-learning classifier (Option B/C, PDF-aligned).

    Returns (full_model, base_backbone) so Stage 1 can freeze the ImageNet backbone
    and Stage 2 can selectively unfreeze the top layers for fine-tuning.
    """
    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = trainable_backbone

    inputs = layers.Input(shape=input_shape, name="xray_rgb_input")
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="head_fc1")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="pneumonia_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Transfer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model, base


def build_head_from_features(
    feature_dim: int = 1280,
    dropout_rate: float = 0.35,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Standalone classification head matching MobileNetV2's head layers for fast Stage-1 training."""
    inputs = layers.Input(shape=(feature_dim,), name="feature_input")
    x = layers.Dense(128, activation="relu", name="head_fc1")(inputs)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="pneumonia_prob")(x)
    head = models.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Head")
    head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return head
