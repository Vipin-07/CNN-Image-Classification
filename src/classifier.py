"""Training and inference utilities for the two-class image classifier."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
SIZE = (150, 150)
SEED = 42

def configure_tensorflow():
    import tensorflow as tf
    # Modest CPU thread pools keep training usable on typical laptops.
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED)
    return tf

def build_model(tf):
    return tf.keras.Sequential([
        tf.keras.layers.Input((*SIZE, 3)),
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="binary_image_cnn")

def datasets(tf, root, batch_size):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Dataset not found: {root}. Add two class folders or run the smoke demo.")
    names = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(names) != 2:
        raise ValueError("Dataset must contain exactly two class directories.")
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    for name in names:
        count = sum(p.is_file() and p.suffix.lower() in extensions for p in (root / name).rglob("*"))
        if count < 5:
            raise ValueError(f"Class {name!r} needs at least 5 images (many more recommended).")
    train, val = tf.keras.utils.image_dataset_from_directory(
        root, class_names=names, label_mode="binary", image_size=SIZE,
        batch_size=batch_size, validation_split=0.2, subset="both",
        shuffle=True, seed=SEED,
    )
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 2
    def check(ds, label):
        seen = set()
        for _, y in ds:
            seen.update(int(v) for v in y.numpy().ravel())
        if seen != {0, 1}:
            raise ValueError(f"{label} split lacks one class; add more images.")
        return ds.with_options(options).prefetch(1)
    return check(train.with_options(options), "Training"), check(val.with_options(options), "Validation"), names

def train(data, output, epochs=5, batch_size=16, smoke=False):
    tf = configure_tensorflow()
    training, validation, labels = datasets(tf, data, batch_size)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = build_model(tf)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    history = model.fit(training, validation_data=validation, epochs=epochs, verbose=2)
    model.save(output / "classifier.keras")
    metrics = {k: [float(v) for v in values] for k, values in history.history.items()}
    metadata = {"classes": labels, "image_size": list(SIZE), "seed": SEED,
                "scope": "synthetic smoke test; not animal recognition" if smoke else "user-provided dataset; validation only",
                "epochs": epochs, "history": metrics}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(range(1, epochs + 1), metrics[metric], marker="o", label="Training")
        ax.plot(range(1, epochs + 1), metrics["val_" + metric], marker="o", label="Validation")
        ax.set(title=metric.title(), xlabel="Epoch", ylabel=metric.title())
        ax.legend()
    fig.suptitle("Synthetic smoke test (not animal accuracy)" if smoke else "Training and validation")
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)
    return metadata

def predict(model_dir, image_paths):
    tf = configure_tensorflow()
    folder = Path(model_dir)
    if not (folder / "classifier.keras").is_file():
        raise ValueError(f"Model not found in {folder}; train a model first.")
    metadata = json.loads((folder / "metadata.json").read_text())
    model = tf.keras.models.load_model(folder / "classifier.keras")
    output = []
    for path in image_paths:
        loaded = tf.keras.utils.load_img(path, target_size=tuple(metadata["image_size"]), color_mode="rgb")
        values = tf.keras.utils.img_to_array(loaded)
        score = float(model(tf.expand_dims(values, 0), training=False).numpy()[0][0])
        index = int(score >= 0.5)
        output.append({"image": str(path), "label": metadata["classes"][index],
                       "model_score": score if index else 1-score, "scope": metadata["scope"]})
    return output
