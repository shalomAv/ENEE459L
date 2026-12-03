from typing import Any, Mapping, Sequence
from tensors import TensorError
from quantize import select_calibration, precision_row


def sweep_precisions(
    model: Mapping[str, Any],
    configs: Sequence[Mapping[str, Any]],
) -> tuple[dict, ...]:

    tensors = list(model["tensors"])
    activations = tuple(model.get("activations") or ())

    if not activations:
        raise TensorError(
            "No activation samples available for INT8 calibration"
        )

    all_values = tuple(
        v for sample in activations for v in sample.data
    )

    rows = []
    seen_labels = set()

    for config in configs:
        label = config.get("label", config.get("precision", ""))

        if label in seen_labels:
            raise TensorError(f"Duplicate label: {label}")

        seen_labels.add(label)

        calibration_values = select_calibration(
            activations,
            policy=config.get("calibration", "all"),
        )

        row = precision_row(
            model_name=model["name"],
            config=config,
            tensors=tensors,
            calibration_values=calibration_values,
            all_values=all_values,
        )

        rows.append(row)

    if not rows:
        raise TensorError("No precision configurations provided")

    return tuple(rows)
