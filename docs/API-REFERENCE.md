# API reference

| Function | Contract |
| --- | --- |
| src.preprocessing.normalize_images | uint8 batch shaped N×28×28 or N×28×28×1; returns float32 NHWC |
| src.preprocessing.validate_labels | Integer vector with one class ID (0–9) per image |
| src.dataset.split_training | Returns training inputs, validation inputs, training labels, validation labels |
| src.model.build_model | Builds and compiles the fixed 93,322-parameter CNN |
| src.train.train | Trains to a fresh output path with checkpoint, history and metadata |
| src.compare.compare | Checks recorded controls and compares validation histories |
| src.evaluate.evaluate | Evaluates standard checkpoint and records SHA-256-bound metrics |
| src.feature_extraction.feature_maps | Returns convolutional activation arrays for raw inputs |
| src.explain.gradcam | Computes a class-specific positive normalized attribution map |
| src.error_analysis.summarize_errors | Returns deterministic confusion-pair counts and ranked errors |
| src.export_browser.export_run | Exports a compatible evaluated standard checkpoint |
| src.verify_export.verify | Compares exported checkpoint against JavaScript forward pass |

All training and evaluation operations run locally or in explicitly requested GitHub Actions jobs. The official test set is not used to fit weights. Model scores are not calibrated probabilities of correctness. For detailed examples, consult the README and methodology guide.
