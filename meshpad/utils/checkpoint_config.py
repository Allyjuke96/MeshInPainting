"""Read configurations saved by current and historical MeshPad runs."""

from argparse import Namespace
from pathlib import Path

import yaml


# Earlier checkpoints used these serialized field names.
LEGACY_FIELDS = {
    "base_elenco": "base_manifest",
    "cap_per_classe": "max_per_class",
    "distill_per_classe": "distill_per_class",
    "max_facce": "face_limit_exclusive",
    "max_indice": "max_index",
    "max_passi": "max_steps",
    "min_facce": "min_faces",
    "min_per_classe": "min_per_class",
    "quota_banda": "band_quota",
    "ripara_varieta": "repair_manifold",
    "soglia_base": "base_face_threshold",
    "solo_speculator": "speculator_only",
    "solo_varieta": "manifold_only",
    "speculator_congiunto": "joint_speculator",
    "tok_albero": "tree_encoding_enabled",
    "tok_indici": "vertex_indices_enabled",
    "valida_banda": "validation_band",
    "valida_classi": "validation_classes",
    "valida_max_facce": "validation_face_limit",
    "valida_n": "validation_count",
    "valida_script": "validation_script",
    "varieta_cache": "manifold_cache",
    "w_aggancio": "attachment_weight",
    "w_indice": "index_weight"
}


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for old, new in LEGACY_FIELDS.items():
        if old in config:
            config.setdefault(new, config.pop(old))
    if config.get("select") == "bilanciato":
        config["select"] = "balanced"
    if config.get("cond_mode") == "punti":
        config["cond_mode"] = "point_cloud"
    return config


def read_args_file(path):
    return Namespace(**read_config(path))
