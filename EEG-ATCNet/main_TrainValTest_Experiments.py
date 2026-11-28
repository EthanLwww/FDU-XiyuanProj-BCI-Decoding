"""Run ATCNet experiments with isolated outputs and reproducible validation splits."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import sklearn
import tensorflow as tf
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from main_TrainValTest import draw_learning_curves, getModel
from preprocess import get_data


PROJECT = Path(__file__).resolve().parent
FINGER_NAMES = {1: "Thumb", 2: "Index", 3: "Middle", 4: "Pinky"}

# Edit these defaults for your experiment. Command-line flags can override them.
DATA_PATH = Path("/Dataset2/dataset_bci_decode_kxy/data")
OUTPUT_DIR = PROJECT / "experiment_results"
EXPERIMENT_NAME = "reduce-lr"
SUBJECTS = [1, 2, 3, 4, 5]  # S01–S05
CLASSES = [1, 2, 4]  # 1=Thumb, 2=Index, 3=Middle, 4=Pinky
SEEDS = [1]
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 0.001
EARLY_PATIENCE = 5
LR_PATIENCE = 3
LR_FACTOR = 0.5
MIN_LR = 0.0001
EVALUATE_TEST = True  # Use --no-evaluate-test for validation-only runs.

SPLIT_SEED = 42
VALIDATION_FRACTION = 0.2


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--evaluate-run", type=Path, metavar="RESULTS_DIR",
                        help="Evaluate an existing run's saved weights without training.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--name", default=EXPERIMENT_NAME)
    parser.add_argument("--subjects", nargs="+", type=int, default=SUBJECTS)
    parser.add_argument("--classes", nargs="+", type=int, choices=FINGER_NAMES, default=CLASSES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--early-patience", type=int, default=EARLY_PATIENCE)
    parser.add_argument("--lr-patience", type=int, default=LR_PATIENCE)
    parser.add_argument("--lr-factor", type=float, default=LR_FACTOR)
    parser.add_argument("--min-lr", type=float, default=MIN_LR)
    parser.add_argument("--evaluate-test", action=argparse.BooleanOptionalAction, default=EVALUATE_TEST,
                        help="Score the held-out runs after training this configuration.")
    args = parser.parse_args()
    if args.evaluate_run is not None:
        return args

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("--name may contain only letters, digits, underscores and hyphens")
    for name, values, minimum in (
        ("subjects", args.subjects, 1), ("classes", args.classes, 1), ("seeds", args.seeds, 0)
    ):
        if not values or len(values) != len(set(values)) or min(values) < minimum:
            parser.error(f"--{name} must contain one or more unique integers >= {minimum}")
    if len(args.classes) < 2 or any(code not in FINGER_NAMES for code in args.classes):
        parser.error("--classes requires two to four event codes from 1, 2, 3, 4")
    if min(args.batch_size, args.epochs, args.early_patience, args.lr_patience) < 1:
        parser.error("batch size, epochs and patience values must be positive")
    if not (0 < args.lr_factor < 1 and 0 <= args.min_lr <= args.lr < float("inf")) or args.lr <= 0:
        parser.error("require a positive finite --lr, 0 <= --min-lr <= --lr and 0 < --lr-factor < 1")
    args.data_path = (args.data_path or DATA_PATH).expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.data_path.is_dir():
        parser.error(f"Dataset directory does not exist: {args.data_path}. Set --data-path.")
    return args


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def subject_runs(data_path, subject):
    return sorted((data_path / f"S{subject:02d}" / "OfflineImagery").glob("*.mat"))


def prepare_subject(args, subject, saved_split=None):
    # Keep the original sorted-run holdout. Work with unscaled trials so
    # the validation and test trials cannot contribute to the scaler fit.
    X_pool, _, y_pool, X_test, _, y_test = get_data(
        str(args.data_path), subject - 1, "Custom", LOSO=False, isStandard=False,
        isShuffle=False, selected_classes=args.classes,
    )
    if saved_split is None:
        # Reproduce the original loader shuffle before its trial-level validation split.
        pool_order = np.random.RandomState(SPLIT_SEED).permutation(len(X_pool))
        train_idx, val_idx = train_test_split(
            pool_order, test_size=VALIDATION_FRACTION, random_state=SPLIT_SEED
        )
        test_idx = np.random.RandomState(SPLIT_SEED).permutation(len(X_test))
    else:
        train_idx = np.asarray(saved_split["train_trial_indices"], dtype=int)
        val_idx = np.asarray(saved_split["validation_trial_indices"], dtype=int)
        test_idx = np.asarray(saved_split["test_trial_indices"], dtype=int)
        if (not np.array_equal(np.sort(np.concatenate((train_idx, val_idx))), np.arange(len(X_pool)))
                or not np.array_equal(np.sort(test_idx), np.arange(len(X_test)))):
            raise ValueError(f"Subject {subject}: saved trial split does not match the dataset.")
    X_train, X_val = X_pool[train_idx], X_pool[val_idx]
    X_test, y_test = X_test[test_idx], y_test[test_idx]

    # Match the original per-channel, per-time-point StandardScaler.
    for channel in range(X_train.shape[2]):
        scaler = StandardScaler()
        X_train[:, 0, channel, :] = scaler.fit_transform(X_train[:, 0, channel, :])
        X_val[:, 0, channel, :] = scaler.transform(X_val[:, 0, channel, :])
        X_test[:, 0, channel, :] = scaler.transform(X_test[:, 0, channel, :])

    return X_train, y_pool[train_idx], X_val, y_pool[val_idx], X_test, y_test, {
        "train_trial_indices": train_idx.tolist(),
        "validation_trial_indices": val_idx.tolist(),
        "test_trial_indices": test_idx.tolist(),
    }


class EpochLearningRate(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.learning_rate = float(self.model.optimizer.learning_rate.numpy())

    def on_epoch_end(self, epoch, logs=None):
        logs["learning_rate_used"] = self.learning_rate


def append_metrics(path, row):
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def score_test(model, X_test, y_test, n_classes):
    labels = y_test.argmax(axis=-1)
    started = perf_counter()
    predictions = model.predict(X_test, verbose=0).argmax(axis=-1)
    inference_seconds = perf_counter() - started
    return (
        accuracy_score(labels, predictions),
        cohen_kappa_score(labels, predictions),
        confusion_matrix(labels, predictions, labels=list(range(n_classes)), normalize="true"),
        inference_seconds,
    )


def save_test_matrices(results, matrices_by_subject, class_labels):
    all_matrices = []
    for subject, matrices in matrices_by_subject.items():
        save_test_matrix(results, f"{subject:02d}", np.mean(matrices, axis=0), class_labels)
        all_matrices.extend(matrices)
    save_test_matrix(results, "All", np.mean(all_matrices, axis=0), class_labels)


def save_test_matrix(results, subject, matrix, class_labels):
    figure, axes = plt.subplots(figsize=(6.4, 4.8), dpi=100)
    display = ConfusionMatrixDisplay(matrix, display_labels=class_labels)
    display.plot(ax=axes, cmap="viridis", xticks_rotation=12)
    axes.set_title(f"Confusion Matrix of Subject: {subject}")
    figure.savefig(results / f"subject_{subject}.png", dpi=100)
    plt.close(figure)


def format_run_metrics(row):
    seconds = row.get("training_seconds")
    duration = f"{float(seconds) / 60:.1f} m" if seconds not in (None, "") else "n/a"
    return (
        f"Subject: {row['subject']}   seed {row['seed']}   time: {duration}   "
        f"valid_acc: {float(row['checkpoint_val_accuracy']):.4f}   "
        f"valid_loss: {float(row['checkpoint_val_loss']):.3f}"
    )


def format_performance(rows, subjects, seeds, *, inference_ms=None):
    divider = "---------------------------------"
    by_run = {(int(row["subject"]), int(row["seed"])): row for row in rows}
    columns = [f"sub_{subject}" for subject in subjects] + ["average"]
    widths = [max(7, len(column)) for column in columns]
    testing = inference_ms is not None
    prefix_width = max(len(f"Seed {seed}:") for seed in seeds) + (11 if testing else 2)

    def table_row(label, cells):
        values = "  ".join(f"{cell:>{width}}" for cell, width in zip(cells, widths))
        return f"{label:<{prefix_width}}{values}"

    def values_for_seed(seed, metric, scale, precision):
        values = [float(by_run[subject, seed][metric]) * scale for subject in subjects]
        return [f"{value:.{precision}f}" for value in [*values, np.mean(values)]]

    title = "Test performance (acc & k-score):" if testing else "Validation performance (acc %):"
    lines = [divider, title, divider, table_row("", columns),
             table_row("", ["-" * len(column) for column in columns])]
    for seed in seeds:
        label = f"Seed {seed}:"
        if testing:
            lines.append(table_row(f"{label} (acc %)", values_for_seed(seed, "test_accuracy", 100, 2)))
            lines.append(table_row(" " * (len(label) + 1) + "(k-sco)",
                                   values_for_seed(seed, "test_kappa", 1, 3)))
        else:
            lines.append(table_row(label, values_for_seed(seed, "checkpoint_val_accuracy", 100, 2)))
    lines.append(divider)
    if testing:
        mean_accuracy = np.mean([float(row["test_accuracy"]) for row in rows])
        mean_kappa = np.mean([float(row["test_kappa"]) for row in rows])
        lines.extend([f"Average - all seeds (acc %): {mean_accuracy * 100:.2f}",
                      f"                    (k-sco): {mean_kappa:.3f}", "",
                      f"Inference time: {inference_ms:.2f} ms per trial"])
    else:
        mean_accuracy = np.mean([float(row["checkpoint_val_accuracy"]) for row in rows])
        times = [row.get("training_seconds") for row in rows]
        duration = (f"{sum(map(float, times)) / 60:.1f} min"
                    if all(time not in (None, "") for time in times) else "n/a")
        lines.extend([f"Average acc - all seeds: {mean_accuracy * 100:.2f} %", "",
                      f"Train Time  - all seeds: {duration}"])
    lines.append(divider)
    return "\n".join(lines)


def write_log(path, message):
    print(message, flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def evaluate_saved_run(args):
    results = args.evaluate_run.expanduser().resolve()
    config = json.loads((results / "config.json").read_text(encoding="utf-8"))
    saved_args = config["arguments"]
    dataset = config["dataset"]
    args.data_path = (args.data_path or Path(saved_args["data_path"])).expanduser().resolve()
    args.classes = saved_args["classes"]
    if not args.data_path.is_dir():
        raise ValueError(f"Dataset directory does not exist: {args.data_path}. Set --data-path.")
    with (results / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(subject, seed) for subject in saved_args["subjects"] for seed in saved_args["seeds"]}
    keys = [(int(row["subject"]), int(row["seed"])) for row in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("The experiment is missing saved subject/seed results or contains duplicates.")

    output = results / "test_evaluation"
    if output.exists():
        raise FileExistsError(f"Test evaluation already exists: {output}")
    matrices_by_subject = {}
    inference_seconds = 0.0
    inference_trials = 0
    with tempfile.TemporaryDirectory(prefix=".test_evaluation_", dir=results) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        log = staging / "log.txt"
        for subject in saved_args["subjects"]:
            split = json.loads(
                (results / "splits" / f"subject-{subject:02d}.json").read_text(encoding="utf-8")
            )
            runs = [file.name for file in subject_runs(args.data_path, subject)]
            split_at = min(max(int(len(runs) * 0.8), 1), len(runs) - 1)
            if runs[:split_at] != split["training_side_runs"] or runs[split_at:] != split["test_runs"]:
                raise ValueError(f"Subject {subject}: dataset run files do not match the saved split.")
            _, _, _, _, X_test, y_test, _ = prepare_subject(args, subject, saved_split=split)
            matrices_by_subject[subject] = []
            write_log(log, f"\nSaved training results for subject {subject}")
            for row in rows:
                if int(row["subject"]) != subject:
                    continue
                tf.keras.backend.clear_session()
                model = getModel(config["training"]["model"], dataset)
                model.load_weights(results / row["weights"])
                row["test_accuracy"], row["test_kappa"], matrix, elapsed = score_test(
                    model, X_test, y_test, dataset["n_classes"]
                )
                inference_seconds += elapsed
                inference_trials += len(y_test)
                matrices_by_subject[subject].append(matrix)
                append_metrics(staging / "metrics.csv", row)
                write_log(log, format_run_metrics(row))

        subjects = saved_args["subjects"]
        seeds = saved_args["seeds"]
        write_log(log, "\n" + format_performance(rows, subjects, seeds))
        write_log(log, "\n" + format_performance(
            rows, subjects, seeds, inference_ms=1000 * inference_seconds / inference_trials
        ))
        save_test_matrices(staging, matrices_by_subject, dataset["cl_labels"])
        staging.rename(output)
    print(f"Results: {output}", flush=True)


def run(args):
    dataset_conf = {
        "name": "Custom",
        "n_channels": 128,
        "in_samples": 750,
        "n_classes": len(args.classes),
        "cl_labels": [FINGER_NAMES[code] for code in args.classes],
    }
    checkpoint_options = {"monitor": "val_loss", "mode": "min", "save_best_only": True,
                          "save_weights_only": True}
    reduce_options = {"monitor": "val_loss", "mode": "min", "patience": args.lr_patience,
                      "factor": args.lr_factor, "min_lr": args.min_lr, "min_delta": 1e-4,
                      "cooldown": 0, "verbose": 1}
    early_options = {"monitor": "val_loss", "mode": "min", "patience": args.early_patience,
                     "min_delta": 0.0, "restore_best_weights": False, "verbose": 1}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now().astimezone()
    prefix = f"{started:%Y%m%d-%H%M%S}_{args.name}_"
    results = Path(tempfile.mkdtemp(prefix=prefix, dir=args.output_dir))
    for folder in ("history", "splits", "saved models"):
        (results / folder).mkdir()
    print(f"Results: {results}", flush=True)

    write_json(results / "config.json", {
        "created_at": started.isoformat(),
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "dataset": dataset_conf,
        "preprocessing": {
            "sampling_rate_hz": 250,
            "trial_window_after_target_s": [1.0, 4.0],
            "bandpass_hz": [4.0, 40.0],
            "standardization": "Per channel and time point, fit on training trials only",
        },
        "split": {
            "test": "Last runs in filename order, using the original 0.8 training-side ratio",
            "validation_fraction": VALIDATION_FRACTION,
            "validation_method": "Random trial split of training-side runs",
            "shuffle_seed": SPLIT_SEED,
            "validation_seed": SPLIT_SEED,
        },
        "training": {
            "model": "ATCNet",
            "model_architecture": "model.json",
            "optimizer": tf.keras.optimizers.Adam(learning_rate=args.lr).get_config(),
            "loss": tf.keras.losses.CategoricalCrossentropy().get_config(),
            "checkpoint": checkpoint_options,
            "reduce_lr": reduce_options,
            "early_stopping": early_options,
        },
        "versions": {"tensorflow": tf.__version__, "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__},
        "source_sha256": {
            name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
            for name in (Path(__file__).name, "main_TrainValTest.py", "preprocess.py",
                         "models.py", "attention_models.py")
        },
    })

    matrices_by_subject = {}
    metrics = []
    inference_seconds = 0.0
    inference_trials = 0
    log = results / "log.txt"
    for subject in args.subjects:
        write_log(log, f"\nTraining on subject {subject}")
        X_train, y_train, X_val, y_val, X_test, y_test, split = prepare_subject(args, subject)
        run_files = subject_runs(args.data_path, subject)
        split_at = min(max(int(len(run_files) * 0.8), 1), len(run_files) - 1)
        write_json(results / "splits" / f"subject-{subject:02d}.json", {
            "training_side_runs": [file.name for file in run_files[:split_at]],
            "test_runs": [file.name for file in run_files[split_at:]],
            "index_reference": "Within each pool, before shuffling",
            **split,
        })

        best = None
        for seed in args.seeds:
            print(f"Training subject {subject}, seed {seed}", flush=True)
            training_started = perf_counter()
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = getModel("ATCNet", dataset_conf)
            architecture = results / "model.json"
            if not architecture.exists():
                write_json(architecture, json.loads(model.to_json()))
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
                loss=tf.keras.losses.CategoricalCrossentropy(),
                metrics=["accuracy"],
            )

            name = f"subject-{subject:02d}_seed-{seed:02d}"
            weights = results / "saved models" / f"{name}.weights.h5"
            callbacks = [
                EpochLearningRate(),
                tf.keras.callbacks.CSVLogger(str(results / "history" / f"{name}.csv")),
                tf.keras.callbacks.ModelCheckpoint(str(weights), **checkpoint_options),
                tf.keras.callbacks.ReduceLROnPlateau(**reduce_options),
                tf.keras.callbacks.EarlyStopping(**early_options),
            ]
            history = model.fit(
                X_train, y_train, validation_data=(X_val, y_val),
                epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks, verbose=2,
            )
            values = history.history
            best_epoch = int(np.nanargmin(values["val_loss"]))
            model.load_weights(weights)
            val_pred = model.predict(X_val, verbose=0).argmax(axis=-1)
            val_acc = accuracy_score(y_val.argmax(axis=-1), val_pred)
            training_seconds = perf_counter() - training_started
            test_acc = test_kappa = None
            if args.evaluate_test:
                test_acc, test_kappa, matrix, elapsed = score_test(model, X_test, y_test, len(args.classes))
                inference_seconds += elapsed
                inference_trials += len(y_test)
                matrices_by_subject.setdefault(subject, []).append(matrix)

            row = {
                "subject": subject, "seed": seed, "train_trials": len(y_train),
                "validation_trials": len(y_val), "test_trials": len(y_test),
                "checkpoint_epoch": best_epoch + 1, "stop_epoch": len(history.epoch),
                "checkpoint_val_loss": values["val_loss"][best_epoch],
                "checkpoint_val_accuracy": val_acc, "peak_val_accuracy": max(values["val_accuracy"]),
                "test_accuracy": test_acc, "test_kappa": test_kappa,
                "weights": weights.relative_to(results).as_posix(),
                "training_seconds": training_seconds,
            }
            append_metrics(results / "metrics.csv", row)
            metrics.append(row)
            write_log(log, format_run_metrics(row))
            if best is None or val_acc > best[0]:
                best = (val_acc, history, row["weights"])

        draw_learning_curves(best[1], subject, str(results))
        with (results / "best models.txt").open("a", encoding="utf-8") as stream:
            stream.write(best[2] + "\n")

    write_log(log, "\n" + format_performance(metrics, args.subjects, args.seeds))
    if args.evaluate_test:
        write_log(log, "\n" + format_performance(
            metrics, args.subjects, args.seeds, inference_ms=1000 * inference_seconds / inference_trials
        ))
        save_test_matrices(results, matrices_by_subject, dataset_conf["cl_labels"])
    else:
        write_log(log, "\nTest evaluation disabled. Use --evaluate-run to score saved weights.")
    return results


if __name__ == "__main__":
    args = parse_args()
    if args.evaluate_run is None:
        run(args)
    else:
        evaluate_saved_run(args)
