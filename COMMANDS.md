# Experiment commands

The [README](README.md) covers installation, dataset selection, training and inference for the reference sketch model. Run the commands below from the project root with the same environment variables.

## Validate an existing checkpoint

```bash
python tools/validate_checkpoint.py --once --run output/ss_ctrl \
    --class_ids tools/classes32.txt --step 12800 --epoch_index 99 --n 30 --tag n30
```

During training, `--validation_script tools/validate_checkpoint.py` runs mesh validation at checkpoints. Use `--validation_classes tools/classes32.txt` and `--validation_count 12` to select the evaluation classes and sample size. Keep the sample size and object list fixed across runs. Separate validation tags keep different selections out of the same CSV.

## Compare generated meshes

```bash
python generate_meshes.py --weights output/ss_ctrl/addition.pth \
    --data_root "$DATA_ROOT" --out demo/outputs/ss_ctrl_comparison --split val \
    --classes "$(cat tools/classes32.txt)" --limit 63 --max_images 0
```

`--max_images 0` skips the preview images and still writes an OBJ for each successful generation. Greedy decoding is the default. Use `--sample --seed 0` for sampling. Joint-head experiments require the matching speculator weights and the speculator generation switch. The reference model uses its decoder alone.

Use the same split, class filter, face limit and object order when evaluating the generated files. `tools/compare_ss_distillation.sh` and `tools/compare_tree_encoding.sh` match indices to object identities. The final test split is reserved for the frozen model. Test access is logged separately from validation.

## Profile inference

```bash
python tools/profile_resources.py --model_name ours --weights output/ss_ctrl/addition.pth
```

The profiler times generation at batch size one after warm-up. Per-face latency is the median of individual mesh latencies divided by their generated face counts. This can differ from the ratio of the two medians.

## Experimental settings

| Setting | Purpose |
| --- | --- |
| `--cond_mode sketch`, `depth` or `point_cloud` | Select the conditioning input. Sketch and depth use the frozen RADIO tower. Point clouds use a separate encoder. |
| `--vertex_indices_enabled` | Encode a previously emitted vertex as an index. |
| `--tree_encoding_enabled` | Use the tree traversal and its matching decoder. |
| `--max_token` | Bound AMT sequence length independently of raw face count. |
| `--max_steps` | Bound the number of tree traversal steps. |
| `--manifold_only` | Restrict a control run to meshes eligible for tree encoding. |
| `--joint_speculator` | Train the decoder and coordinate prediction heads together. |
| `--speculator_only` | Freeze the decoder and fit the speculator. |

For topology comparisons, report face incidence per distinct vertex, connected components, and the size of the largest component alongside geometric metrics. Compare the same objects across several nearby checkpoints. A shift in the median alone does not establish a paired improvement.

## Output locations

| Path | Contents |
| --- | --- |
| `output/<run>/` | Model weights, training configuration and optimizer checkpoints |
| `demo/outputs/<run>/` | Generated meshes and optional renderings |
| `metrics_csv/` | Evaluation CSV files, plots and resource profiles |
| `tools/` | Experiment scripts, class lists and dataset length caches |

