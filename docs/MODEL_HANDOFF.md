# Model code handoff

Start with the row for the work you are taking over. The links point to code and inputs in this repository.

| Priority | Task | Where to start |
| --- | --- | --- |
| 1 | Run the published SMRT model (Scheme A) | [Point inference](../tools/infer_mcrl_from_checkpoints.py), [checkpoint inventory](../configs/scheme_a/model_artifacts.json), [fixed weights](../configs/scheme_a/weights.json) |
| 1 | Train a CCI member or evaluate its checkpoint | [Multimodal trainer](../code/src/train_multimodal.py), [archived command generator](../tools/print_archived_commands.py), [shared dataset](../code/src/utils/multimodal_dataset.py) |
| 1 | Modify the CCI model or loss | [SMILES encoder](../code/src/net/smiles_encoder.py), [Morgan encoder](../code/src/net/morgan_encoder.py), [cross-attention](../code/src/net/bimodal_fusion.py), [regression model](../code/src/net/multimodal_model.py), [projection head](../code/src/net/projection_head.py), [RTCL losses](../code/src/losses/supcr.py) |
| 1 | Train or modify PureGIN | [Graph construction, PureGIN and trainer](../code/train_pure_gnn_for_ensemble.py); run separately for seeds 2026, 3407 and 777 |
| 2 | Rebuild the fusion from branch predictions | [CCI ensemble and calibration](../code/scripts/calibrate_supcr_ensemble.py), then [Scheme A validation weight search](../scripts/run_final_fusion_ccrl_gnn.py) |
| 2 | Verify archived metrics and prepare the fixed splits | [Saved prediction verifier](../tools/verify_saved_predictions.py), [partition export](../tools/prepare_reproduction_data.py), [fixed SMRT splits](../data/unified/) |
| 3 | Run a different evaluation or baseline | [PredRet supervised adaptation](../code/predret_stack_full_ensemble_strict.py), [frozen external inference](../code/generalization_frozen_20260926.py), [scaffold validation](../code/generalization_scaffold_20260926.py), [SMILES-only](../code/src/train_smiles_only.py) and [Morgan-only](../code/src/train_morgan_only.py) baselines, [RMCL supplement](../experiments/rmcl_supplement/README.md) |

## First run

From the repository root:

```bash
python -B tools/verify_source_package.py
python -B tools/verify_saved_predictions.py
```

Follow the [training and inference guide](TRAINING_AND_INFERENCE.md) to set up the environment, place the pretrained ChemBERTa files and checkpoints in a separate asset directory, and run a prediction. Write generated files outside the repository so the source check can compare the published file set.

Scheme A uses five active CCI members and three PureGIN checkpoints. Point inference reconstructs the target transform from the published SMRT training RT values and applies the fixed weights. The saved prediction verifier recalculates metrics from the archive. Use the validation weight search when experimenting with new fusion coefficients.

For PredRet, use the published inner training, validation and outer test split for each system. Supervised adaptation and frozen source model inference use different evaluation protocols. The RMCL supplement lists its training and data requirements in its own README.

## Handoff marks

The files listed under `handoff.files` in [SOURCE_INVENTORY.json](../SOURCE_INVENTORY.json) end with a timestamp that includes the UTC offset. The local CSV writer in `tools/infer_mcrl_from_checkpoints.py` is named `jym`.
