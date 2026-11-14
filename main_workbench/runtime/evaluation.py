"""Held-out localization metrics using the previous absolute-coordinate matcher."""

import numpy as np

XY_TOLERANCE = 6.0
Z_TOLERANCE = 6.0


def match_predictions(ground_truth, predictions):
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    for name, values in (("ground truth", ground_truth), ("predictions", predictions)):
        if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
            raise ValueError(f"Evaluation {name} must be finite N x 3 coordinates.")
    remaining_gt = list(range(len(ground_truth)))
    remaining_pred = list(range(len(predictions)))
    matches = []
    index = 0
    while remaining_gt and remaining_pred:
        gt_index = remaining_gt[index]
        difference = predictions[remaining_pred] - ground_truth[gt_index]
        xy_distance = np.linalg.norm(difference[:, :2], axis=1)
        z_distance = np.abs(difference[:, 2])
        candidates = np.flatnonzero(
            (xy_distance <= XY_TOLERANCE) & (z_distance <= Z_TOLERANCE)
        )
        # Preserve the previous MATLAB/Python matcher's ambiguity ordering.
        if len(candidates) > 1 and index < len(remaining_gt) - 1:
            index += 1
            continue
        if len(candidates):
            chosen = int(
                candidates[np.argmin(np.linalg.norm(difference[candidates], axis=1))]
            )
            matches.append((gt_index, remaining_pred.pop(chosen)))
        remaining_gt.pop(index)
        if remaining_gt and index >= len(remaining_gt):
            index = 0
    return matches


def _metrics(n_gt, n_pred, errors):
    errors = np.asarray(errors, dtype=np.float64).reshape(-1, 3)
    true_positives = len(errors)
    recall = true_positives / n_gt if n_gt else 0.0
    precision = true_positives / n_pred if n_pred else 0.0
    denominator = n_gt + n_pred - true_positives
    components = np.sqrt(np.mean(errors**2, axis=0)) if true_positives else [None] * 3
    return {
        "n_gt": n_gt,
        "n_pred": n_pred,
        "true_positives": true_positives,
        "false_positives": n_pred - true_positives,
        "false_negatives": n_gt - true_positives,
        "recall": recall,
        "precision": precision,
        "f1": 2 * recall * precision / (recall + precision)
        if recall + precision
        else 0.0,
        "jaccard": true_positives / denominator if denominator else 0.0,
        "rmse_x": float(components[0]) if true_positives else None,
        "rmse_y": float(components[1]) if true_positives else None,
        "rmse_z": float(components[2]) if true_positives else None,
        "rmse_3d": float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))
        if true_positives
        else None,
    }


def evaluate_predictions(ground_truth, predictions):
    if not ground_truth or set(ground_truth) != set(predictions):
        raise ValueError(
            "Test evaluation must cover exactly every labelled test image."
        )
    per_image = []
    matched_rows = []
    all_errors = []
    for identifier in sorted(ground_truth):
        gt = np.asarray(ground_truth[identifier], dtype=np.float64)
        pred = np.asarray(predictions[identifier], dtype=np.float64)
        pairs = match_predictions(gt, pred)
        errors = [pred[pred_index] - gt[gt_index] for gt_index, pred_index in pairs]
        all_errors.extend(errors)
        per_image.append(
            {"image_id": identifier, **_metrics(len(gt), len(pred), errors)}
        )
        for (gt_index, pred_index), error in zip(pairs, errors):
            matched_rows.append(
                {
                    "image_id": identifier,
                    "gt_index": gt_index,
                    "prediction_index": pred_index,
                    **{
                        f"gt_{axis}": float(value)
                        for axis, value in zip("xyz", gt[gt_index])
                    },
                    **{
                        f"pred_{axis}": float(value)
                        for axis, value in zip("xyz", pred[pred_index])
                    },
                    **{
                        f"error_{axis}": float(value)
                        for axis, value in zip("xyz", error)
                    },
                }
            )
    pooled = _metrics(
        sum(row["n_gt"] for row in per_image),
        sum(row["n_pred"] for row in per_image),
        all_errors,
    )
    summary = {
        **pooled,
        **{
            f"pooled_{key}": pooled[key]
            for key in ("recall", "precision", "f1", "jaccard")
        },
        **{
            key: float(np.mean([row[key] for row in per_image]))
            for key in ("recall", "precision", "f1", "jaccard")
        },
        "n_images": len(per_image),
        "rate_aggregation": "mean_per_image (previous evaluation convention)",
        "rmse_aggregation": "all matched prediction-label pairs",
        "rmse_units": "model coordinate units: XY pixels, Z label units (same nominal scale)",
        "xy_match_tolerance": XY_TOLERANCE,
        "z_match_tolerance": Z_TOLERANCE,
        "undefined_rmse": "null when there are no true-positive matches",
    }
    return summary, per_image, matched_rows
