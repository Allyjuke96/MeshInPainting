import torch
import trimesh
import numpy as np
from pathlib import Path
import os
from meshpad.utils.data_utils import normalize_vertices, scale_vertices
import networkx as nx

import torch

from meshpad.dataset.balanced_subset import at_most_faces, balance_by_class

class Dataset(torch.utils.data.Dataset):
    def __init__(self, args, split_set="train"):
        super().__init__()

        self.split = split_set
        self.pad_id = -1
        self.data_root = Path(os.path.join(Path(args.data_root),self.split))
        self.num_tokens = args.n_discrete_size
        self.n_discrete_size = args.n_discrete_size 

        self.separator_id = self.n_discrete_size 
        self.bos_id       = self.n_discrete_size + 1 
        self.eos_id       = self.n_discrete_size + 2 

        # VERTEX INDICES DEVICE (--vertex_indices_enabled) A summit already issued costs 1 token
        # instead of 3 coordinates. Measured on the ground truth: 97.2% of stripes beyond the
        # first start on a vertex already issued, and in 68.6% of cases all three are. With the
        # coordinates hooking a strip requires 9 exact values; with the indexes there are 3
        # pointers.
        self.vertex_indices_enabled   = bool(getattr(args, "vertex_indices_enabled", False))

        # ENCODING TO TREE (--tok_tree) A context position per step of the visit instead of ~4,5
        # tokens per face. It requires that mesh admits a half-edge structure: only 38.5%
        # succeed on our training, and only after fix_winding.
        self.tree_encoding_enabled   = bool(getattr(args, "tree_encoding_enabled", False))
        self.tree_bit   = int(round(np.log2(self.n_discrete_size)))
        self.max_steps    = int(getattr(args, "max_steps", 1024))
        self.repair_manifold = bool(getattr(args, "repair_manifold", False))
        self.base_index  = self.n_discrete_size + 3          # 131
        self.max_index   = int(getattr(args, "max_index", 512))
        self.id_sep       = 3
        self.reuse_id     = 16     # +0.1,2 opening vertices; +3 continuation

        self.augment = not args.no_aug
        self.n_max_triangles = args.n_max_triangles
        self.min_triangles = args.n_min_triangles
        self.max_seq_ratio = args.max_seq_ratio
        self.cached_data = {}
        

        # LAZY CHANGE: We only load file paths
        print(f"Searching for meshes in: {self.data_root}")
        self.obj_paths = sorted(list(self.data_root.glob("**/*.obj")))
        initial_count = len(self.obj_paths)

        # Optional filter for class id (--classes) It only keeps the paths that pass through one
        # of the given folders. Without --classes the behavior is identical to before. getattr:
        # the args.yaml of old run don't have this key.
        raw_classes = getattr(args, "classes", None)
        if isinstance(raw_classes, str):
            self.classes = [c.strip() for c in raw_classes.split(",") if c.strip()]
        else:  # already a list, or None
            self.classes = raw_classes
        if self.classes:
            wanted = set(self.classes)
            self.obj_paths = [
                p
                for p in self.obj_paths
                if wanted & set(p.relative_to(self.data_root).parts)
            ]
            print(
                f"Filter active classes: {len(wanted)} class_ids "
                f"({', '.join(sorted(wanted))}) -> "
                f"{len(self.obj_paths)}/{initial_count} mesh"
            )

        # Optional mesh number limit (--max_examples) This is used for deliberate overfitting
        # experiments. It takes the first N after sorting, so it's deterministic between train
        # and test. COMPLEXIED ROOM (--max_faces) Filter by number of RAW_MESHES faces in the
        # file. It is a guaranteed upper limit on those after org_vertices_and_faces, which
        # reduces to 58.5% median but with excursion 24-100%: count the lines "f " costs ~0,1 ms
        # and does not require to load the mesh. Measured: over the ~300 faces (after the
        # pipeline) the model fails also on the objects of his training, emitting 22-40% of the
        # necessary faces. Face/IOU -0.65.
        _mf = int(getattr(args, "face_limit_exclusive", 0) or 0)
        _nf_min = int(getattr(args, "min_faces", 0) or 0)
        if _nf_min > 0:
            # Complementing max_faces: it is used to evaluate the complexity band ABOVE that on
            # which the model has been trained, to know if the ability to reuse the vertices
            # transfers you.
            def _nfm(q):
                with open(q, "rb") as fh:
                    return sum(1 for row_data in fh if row_data[:2] == b"f ")
            _p0 = len(self.obj_paths)
            self.obj_paths = [q for q in self.obj_paths if _nfm(q) >= _nf_min]
            print(f"Minimum face count: >= {_nf_min} raw OBJ faces -> "
                  f"{len(self.obj_paths)}/{_p0} mesh")
        max_faces = getattr(args, "max_faces", None)
        if max_faces is not None:
            before = len(self.obj_paths)
            self.obj_paths = [p for p in self.obj_paths if at_most_faces(p, max_faces)]
            print(f"At most {max_faces} OBJ faces: {len(self.obj_paths)}/{before} meshes")
        elif _mf > 0:
            def _count_faces(q):
                with open(q, "rb") as fh:
                    return sum(1 for row_data in fh if row_data[:2] == b"f ")
            _before_count = len(self.obj_paths)
            self.obj_paths = [q for q in self.obj_paths if _count_faces(q) < _mf]
            print(f"Exclusive face limit: < {_mf} raw OBJ faces -> "
                  f"{len(self.obj_paths)}/{_before_count} mesh")

        max_samples = getattr(args, "max_samples", None)
        select = getattr(args, "select", "first")
        if select == "balanced":
            cap = int(getattr(args, "max_per_class", 25) or 25)
            minimum = int(getattr(args, "min_per_class", 8) or 8)
            self.obj_paths = balance_by_class(
                self.obj_paths, self.data_root, cap, minimum, getattr(args, "seed", 0) or 0
            )
            print(f"Balanced selection: {len(self.obj_paths)} meshes (cap {cap}, minimum {minimum})")

        elif select == "curriculum":
            # Curriculum on complexity. The transition from a low to a higher face limit has
            # a flaw that is not seen: with         и balanced the selection of fishing from a
            # different basin, so only 66% of the meshes already used survives. It's not a
            # resume, it's a partial change of transvestite dataset, and any worsening becomes
            # illegible. Here the classes that break through the roof receive a fixed share
            # from the new band starting at the base face threshold -- and complete
            # the remaining places with the meshes already in use, listed in 'base_listed'. The
            # classes that are under the roof take everything there is, in both bands, so
            # complexity enters it alone and you don't need to replace anything.
            import random as _rnd
            _cap = int(getattr(args, "max_per_class", 60) or 60)
            _min = int(getattr(args, "min_per_class", 8) or 8)
            _threshold = int(getattr(args, "base_face_threshold", 300) or 300)
            _share = int(getattr(args, "band_quota", 20) or 20)
            _manifest = getattr(args, "base_manifest", None)
            _base = set()
            if _manifest and Path(_manifest).exists():
                _base = {l.strip() for l in open(_manifest) if l.strip()}

            def _nf(q):
                with open(q, "rb") as fh:
                    return sum(1 for row_data in fh if row_data[:2] == b"f ")
            _tally = {q: _nf(q) for q in self.obj_paths}

            _per = {}
            for _p in self.obj_paths:
                _per.setdefault(_p.relative_to(self.data_root).parts[0], []).append(_p)
            _sm = _rnd.Random(int(getattr(args, "seed", 0) or 0))
            _retained, _excluded, _nb, _cons = [], [], 0, 0
            for _c in sorted(_per):
                _v = sorted(_per[_c])
                if len(_v) < _min:
                    _excluded.append((_c, len(_v))); continue
                if len(_v) <= _cap:
                    _retained.extend(_v)
                    _nb += sum(1 for q in _v if _tally[q] >= _threshold)
                    _cons += sum(1 for q in _v if str(q) in _base)
                    continue
                _old_items = [q for q in _v if _tally[q] < _threshold]
                _new_items = [q for q in _v if _tally[q] >= _threshold]
                _sm.shuffle(_new_items)
                _selected_count = _new_items[: min(_share, len(_new_items))]
                # among the old ones you prefer those already in use: it is what makes the
                # passage a curriculum and not a mix up
                _already = [q for q in _old_items if str(q) in _base]
                _others = [q for q in _old_items if str(q) not in _base]
                _sm.shuffle(_already); _sm.shuffle(_others)
                _remainder = _cap - len(_selected_count)
                _selected_values = (_already + _others)[:_remainder]
                _retained.extend(_selected_count + _selected_values)
                _nb += len(_selected_count)
                _cons += sum(1 for q in _selected_values if str(q) in _base)
            _sm.shuffle(_retained)
            self.obj_paths = _retained
            print(f"Curriculum selection: roof {_cap}/class_id, minimum {_min}, "
                  f"band threshold {_threshold} faces, altitude {_share}/class_id, "
                  f"random_seed {int(getattr(args,'seed',0) or 0)}")
            print(f"  -> {len(_retained)} mesh in {len(_per)-len(_excluded)} class_ids "
                  f"| {_nb} from the new band ({_nb/max(len(_retained),1)*100:.1f}%) "
                  f"| {_cons} already in use"
                  + (f" on {len(_base)} ({_cons/len(_base)*100:.0f}%)" if _base else
                     " (No basic list passed)"))
            if _excluded:
                print(f"  Excluding {len(_excluded)} classes below the minimum: {_excluded}")

        # DISTILLATION (--distill_root) Mesh generated by a master on train shapes NOT selected
        # above, already filtered upstream. Added AFTER the selection: if they entered the basin
        # of "balanced" the roof by class would remove places to the ground truth, and
        # comparison with the run without distillation would no longer change a single variable.
        # Only on the train: validation remains on ground truth.
        _droot = getattr(args, "distill_root", None)
        if _droot and self.split == "train":
            _dr = Path(_droot) / self.split
            _dist = sorted(_dr.glob("**/*.obj"))
            if self.classes:
                _w = set(self.classes)
                _dist = [q for q in _dist if _w & set(q.relative_to(_dr).parts)]
            _dcap = int(getattr(args, "distill_per_class", 0) or 0)
            if _dcap > 0:
                import random as _rnd
                _sm = _rnd.Random(int(getattr(args, "seed", 0) or 0))
                _perd = {}
                for _q in _dist:
                    _perd.setdefault(_q.relative_to(_dr).parts[0], []).append(_q)
                _dist = []
                for _c in sorted(_perd):
                    _v = sorted(_perd[_c]); _sm.shuffle(_v); _dist.extend(_v[:_dcap])
            _n_gt = len(self.obj_paths)
            self.obj_paths = self.obj_paths + _dist
            print(f"Distillation from {_dr}: +{len(_dist)} master mesh "
                  f"above {_n_gt} real -> {len(self.obj_paths)}")

        if max_samples:
            count_before_cut = len(self.obj_paths)

            # Optional order for complexity: separates the axis "how many meshes" from the axis
            # "how long the sequences are." Count lines 'f' costs ~0.1 ms per file, so it is
            # negligible.
            if select == "random":
                # Uniform sampling, not an ordered prefix. It is used to separate "how many
                # meshes" from "how many classes": the first N routes in alphabetical order all
                # fall into the first categories (the first 512 gave 6 classes out of 54, two of
                # which to 69%), of which 69 percent. The seed comes from args.seed, so the run
                # is playable.
                import random as _rnd
                _sm = _rnd.Random(int(getattr(args, "seed", 0) or 0))
                _sm.shuffle(self.obj_paths)
                print(f"CASUAL Selection with Seed {int(getattr(args,'seed',0) or 0)}")
            elif select != "first":
                def n_face_count(p):
                    with open(p, "rb") as f:
                        return sum(1 for line in f if line[:2] == b"f ")
                counts = {p: n_face_count(p) for p in self.obj_paths}
                self.obj_paths.sort(key=counts.get, reverse=(select == "largest"))
                choices_made = [counts[p] for p in self.obj_paths[:max_samples]]
                print(
                    f"Selection '{select}': faces in the obj by {min(choices_made)} a "
                    f"{max(choices_made)} (medial) {sorted(choices_made)[len(choices_made)//2]})"
                )

            self.obj_paths = self.obj_paths[:max_samples]
            print(f"Limit max_samples Active: {len(self.obj_paths)}/{count_before_cut} mesh")

        # limit on the length in tokens The limit on the FACE does not predict the length of the
        # sequence: a mesh of 300-400 raw OBJ faces can produce 2702 tokens if the AMT path fails
        # to form long strips. The context of the model is 2048 positions, 199 of which go to
        # conditioning: 1849 remain. Measured on the band 300-400 faces, 0.4% of meshes pierced,
        # and only one enough to send out the position chart. Count requires tokenizing, so it
        # caches on disk: the first start pays, the next ones don't. Note: the measurement is
        # made without Augmentation. With the augmentation activates the quantization can melt
        # vertices slightly differently, so it is better to pass a roof with a margin (1800
        # instead of 1849).
        _mt = int(getattr(args, "max_token", 0) or 0)
        if _mt > 0 and len(self.obj_paths):
            # The cache is indexed ONLY by the path, then a file for encoding: AMT lengths and
            # tree steps are different sizes (4.55 versus 2.50 per face) and exchanging them
            # breaks the roof. In the dangerous verse -- steps read as tokens -- it would let
            # meshes in that break context.
            _cache_f = Path(getattr(args, "token_cache", None)
                            or "tools/token_lengths.csv")
            _cache = {}
            if _cache_f.exists():
                for _row_data in open(_cache_f):
                    _k, _, _val = _row_data.rstrip("\n").rpartition(",")
                    if _k:
                        try:
                            _cache[_k] = int(_val)
                        except ValueError:
                            pass
            _missing_keys_list = [q for q in self.obj_paths if str(q) not in _cache]
            if _missing_keys_list:
                print(f"Length in tokens: {len(_missing_keys_list)} mesh to be measured "
                      f"(cache in {_cache_f})")
                for _i, _q in enumerate(_missing_keys_list):
                    _cache[str(_q)] = self.length_token(_q)
                    if (_i + 1) % 200 == 0:
                        print(f"  {_i+1}/{len(_missing_keys_list)}")
                _cache_f.parent.mkdir(parents=True, exist_ok=True)
                with open(_cache_f, "w") as _fh:
                    for _k in sorted(_cache):
                        _fh.write(f"{_k},{_cache[_k]}\n")
            _before_count = len(self.obj_paths)
            _discarded = [q for q in self.obj_paths if _cache[str(q)] > _mt]
            self.obj_paths = [q for q in self.obj_paths if _cache[str(q)] <= _mt]
            _vals = [_cache[str(q)] for q in self.obj_paths]
            print(f"Tightened token limit: <= 1 kg {_mt} -> {len(self.obj_paths)}/{_before_count} mesh "
                  f"(dismissed) {len(_discarded)}, maximum remaining {max(_vals) if _vals else 0})")
            for _q in _discarded[:5]:
                print(f"  discarded {_q} ({_cache[str(_q)]} token)")

        # second roof: the steps of the tree visit The tree arm also applies the AMT roof
        # (above), not only its own: otherwise the two arms of a comparison see different sets.
        # AMT is the bond that binds -- 4,55 tokens per face against 2,50 steps so this roof
        # basically doesn't discard anything more, but it has to be applied because the tail of
        # the two distributions is different.
        _mp = int(getattr(args, "max_steps", 0) or 0)
        if self.tree_encoding_enabled and _mp > 0 and len(self.obj_paths):
            _cp = Path("tools/tree_lengths"
                       + ("_repaired" if self.repair_manifold else "") + ".csv")
            _c2 = {}
            if _cp.exists():
                for _r in open(_cp):
                    _k, _, _val = _r.rstrip("\n").rpartition(",")
                    if _k:
                        try:
                            _c2[_k] = int(_val)
                        except ValueError:
                            pass
            _manc2 = [q for q in self.obj_paths if str(q) not in _c2]
            if _manc2:
                print(f"Steps to tree: {len(_manc2)} mesh to be measured (cache in {_cp})")
                for _i, _q in enumerate(_manc2):
                    _c2[str(_q)] = self.length_tree(_q)
                    if (_i + 1) % 200 == 0:
                        print(f"  {_i+1}/{len(_manc2)}")
                _cp.parent.mkdir(parents=True, exist_ok=True)
                with open(_cp, "w") as _fh:
                    for _k in sorted(_c2):
                        _fh.write(f"{_k},{_c2[_k]}\n")
            _count_before_step_filter = len(self.obj_paths)
            self.obj_paths = [q for q in self.obj_paths if _c2[str(q)] <= _mp]
            _v2 = [_c2[str(q)] for q in self.obj_paths]
            print(f"Maximum tree traversal steps: {_mp} -> {len(self.obj_paths)}/{_count_before_step_filter} mesh "
                  f"(maximum remaining {max(_v2) if _v2 else 0})")

        # strain filter, only with --tok_tree Tree encoding needs the half-edge structure: a
        # oriented edge cannot appear twice. On our training no mesh succeeds as it is, 38.5%
        # after fix_winding. The others have edges with more than two faces, which do not repair
        # without removing faces. To discard them here once instead of jumping into __getitem__:
        # to skip them there would weigh the data in silence. control arm with AMT on the same
        # 392 meshes, otherwise the comparison between the two encodings would be confused by
        # the subset.
        self.manifold_only = bool(getattr(args, "manifold_only", False))
        if (self.tree_encoding_enabled or self.manifold_only) and len(self.obj_paths):
            from meshpad.dataset.tree_encoding import half_edges, NonManifold
            # With pruning they pass meshes that without fail, so this cache must also be
            # separated.
            _cf = Path(getattr(args, "manifold_cache", None)
                       or ("tools/tree_manifold"
                           + ("_repaired" if self.repair_manifold else "") + ".csv"))
            _c = {}
            if _cf.exists():
                for _r in open(_cf):
                    _k, _, _v = _r.rstrip("\n").rpartition(",")
                    if _k:
                        _c[_k] = _v == "1"
            _missing = [q for q in self.obj_paths if str(q) not in _c]
            if _missing:
                print(f"Variety: {len(_missing)} mesh to be checked (cache in {_cf})")
                for _i, _q in enumerate(_missing):
                    try:
                        _m = trimesh.load(_q, force="mesh")
                        _v, _f = self.sort_vertices_and_faces(
                            normalize_vertices(_m.vertices), _m.faces)
                        if _v is None:
                            _c[str(_q)] = False
                        else:
                            _t = trimesh.Trimesh(vertices=_v, faces=_f, process=False)
                            trimesh.repair.fix_winding(_t)
                            # The test must be the SAME that will do the tokenization, pruning
                            # included: trying only half_edges on the raw OBJ faces makes 432 mesh
                            # pass instead of 392, because the quantization melts vertices and
                            # creates repeated new edges.
                            from meshpad.dataset.tree_encoding import tokenize_mesh as _tk
                            _tk(_v, np.asarray(_t.faces), self.tree_bit,
                                self.repair_manifold)
                            _c[str(_q)] = True
                    except Exception:
                        _c[str(_q)] = False
                    if (_i + 1) % 200 == 0:
                        print(f"  {_i+1}/{len(_missing)}")
                _cf.parent.mkdir(parents=True, exist_ok=True)
                with open(_cf, "w") as _fh:
                    for _k in sorted(_c):
                        _fh.write(f"{_k},{1 if _c[_k] else 0}\n")
            _before_count = len(self.obj_paths)
            self.obj_paths = [q for q in self.obj_paths if _c.get(str(q), False)]
            print(f"Variety filter: {len(self.obj_paths)}/{_before_count} mesh "
                  f"({100*len(self.obj_paths)/max(_before_count,1):.1f}%)")

        self.names = [p.stem for p in self.obj_paths]

        if len(self.obj_paths) == 0:
            if self.classes:
                raise FileNotFoundError(
                    f"No .obj files found in {self.data_root} for classes "
                    f"{sorted(set(self.classes))}. Check that ids are "
                    f"folder names below {self.data_root}."
                )
            raise FileNotFoundError(f"No .obj files found in {self.data_root}")

        print(f"Found {len(self.obj_paths)} meshes for {split_set}. Ready for lazy loading.")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):


        # 1. Loading from disk only when required
        obj_file = self.obj_paths[idx]
        name = self.names[idx]
        
        try:
            mesh = trimesh.load(obj_file, force="mesh")
        except Exception as e:
            print(f"Error loading {obj_file}: {e}")
            # Return another element at random or handle error
            return self.__getitem__((idx + 1) % len(self))

        vertices = mesh.vertices
        faces = mesh.faces

        if self.augment:
            vertices, faces = self.augment_func(vertices, faces)


        # 2. Pre-processing (Sorting and Normalization) performed on the fly
        normalized_verts = normalize_vertices(vertices)
        vertices, faces = self.sort_vertices_and_faces(normalized_verts, faces)

        # Filtered mesh management (if the mesh is too small/invalid)
        if vertices is None or faces is None:
            return self.__getitem__((idx + 1) % len(self))


        # 4. Tokenizzazione
        dis_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        try:
            if self.vertex_indices_enabled:
                sequence, id_sequence = self.tokenize_indices(dis_mesh)
            else:
                sequence, id_sequence = self.tokenize(dis_mesh)
        except AssertionError as e:
            print(f"Error tokenizing {obj_file}: {e}")
            return self.__getitem__((idx + 1) % len(self))

        
        sequence = [self.bos_id] + sequence # reset if vq vae does not work
        

        # We attach the "End_Index Chair" signal to the sequence.
        sequence.append(130)  # reset if vq vae does not work
        id_sequence.append(3) # A generic ID for special tokens #reset if vq vae does not work
        # 5. Padding (as in your original code)
        pad_vertices = np.ones((self.n_max_triangles * 3, 3)) * self.pad_id
        pad_faces = np.ones((self.n_max_triangles, 3)).astype(np.int64) * self.pad_id
        pad_sequence = np.ones(self.n_max_triangles * 9).astype(np.int64) * self.pad_id
        pad_id_sequence = np.ones(self.n_max_triangles * 9).astype(np.int64) * self.pad_id
        
        pad_vertices[: len(vertices)] = vertices
        pad_faces[: len(faces)] = faces
        pad_sequence[: len(sequence)] = sequence
        pad_id_sequence[: len(id_sequence)] = id_sequence
        data_to_return = {
            "shape_idx": np.asarray(idx).astype(np.int64),
            "name": name,
            "vertices": pad_vertices,
            "faces": pad_faces,
            "sequence": pad_sequence,
            "id_sequence": pad_id_sequence,
        }


        return data_to_return

    def __getitem__vq(self, idx):
        # 1. Loading from disk only when required
        obj_file = self.obj_paths[idx]
        name = self.names[idx]
        
        try:
            # Add skip_materials and process=False to avoid UV crash
            mesh = trimesh.load(
                obj_file, 
                force="mesh", 
                skip_materials=True, 
                process=False
            )
        except Exception as e:
            print(f"Error loading {obj_file}: {e}")
            
            # Stop repeated retries: If there is only one mesh and fails, we stop training
            # with a clear error.
            if len(self) <= 1:
                raise RuntimeError(f"The only mesh in the dataset ({obj_file}) cannot be loaded by Trimesh.")
            
            # If there are more meshes, let's try the next
            return self.__getitem__((idx + 1) % len(self))

        # Let's make sure we extract only raw geometry.
        vertices = np.array(mesh.vertices)
        faces = np.array(mesh.faces)

        if self.augment:
            vertices, faces = self.augment_func(vertices, faces)

        # 2. Pre-processing
        normalized_verts = normalize_vertices(vertices)
        
        # NOTE: For the VQ-VAE it is generally best to skip manual quantization
        # (sort_vertices_and_faces) and pass the normalized mesh clean. If needed, de-comment
        # the following line: normalized_verts, faces =
        # self.sort_vertices_and_faces(normalized_verts, faces)
        
        if normalized_verts is None or faces is None:
            return self.__getitem__((idx + 1) % len(self))
        print(f"CLA: num codebook tokens: {self.autoencoder.codebook_size}, num vertices: {len(normalized_verts)}, num faces: {len(faces)}")
        # 4. Tokening via VQ-VAE
        try:
            device = next(self.autoencoder.parameters()).device 
            
            # 2. Convert numpy arrays to PyTorch Tensors, adding batch size (.unsqueeze(0))
            vertices_tensor = torch.tensor(normalized_verts, dtype=torch.float32, device=device).unsqueeze(0)
            faces_tensor = torch.tensor(faces, dtype=torch.long, device=device).unsqueeze(0)
            # Extracting tokens from abstract vocabulary (e.g. 0 - 16383)
            codes = self.autoencoder.tokenize(vertices_tensor, faces_tensor) 
            sequence = codes.flatten().tolist()
        except Exception as e:
            print(f"Error tokenizing {obj_file}: {e}")
            return self.__getitem__((idx + 1) % len(self))

        # We create a fictitious id_sequence to please downstream pads and functions. We use 4,
        # which for your old logic was considered a valid geometric token.
        id_sequence = [4] * len(sequence)


        # 5. Padding (Keep identical to not break original shapes)
        pad_vertices = np.ones((self.n_max_triangles * 3, 3)) * self.pad_id
        pad_faces = np.ones((self.n_max_triangles, 3)).astype(np.int64) * self.pad_id
        pad_sequence = np.ones(self.n_max_triangles * 9).astype(np.int64) * self.pad_id
        pad_id_sequence = np.ones(self.n_max_triangles * 9).astype(np.int64) * self.pad_id
        
        # Extra protection to avoid IndexError if mesh exceeds limits
        v_len = min(len(normalized_verts), self.n_max_triangles * 3)
        f_len = min(len(faces), self.n_max_triangles)
        seq_len = min(len(sequence), self.n_max_triangles * 9)

        pad_vertices[:v_len] = normalized_verts[:v_len]
        pad_faces[:f_len] = faces[:f_len]
        
        pad_sequence[:seq_len] = sequence[:seq_len]
        pad_id_sequence[:seq_len] = id_sequence[:seq_len]

        data_to_return = {
            "shape_idx": np.asarray(idx).astype(np.int64),
            "name": name,
            "vertices": pad_vertices,
            "faces": pad_faces,
            "sequence": pad_sequence,
            "id_sequence": pad_id_sequence,
        }

        return data_to_return
    # Keep tokenize, sort_vertices_and_faces, Augment_func, get_mesh methods identical to
    # before...

    # adapted from third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/loop_set_256.py
    # added check_ratio parameter
    def item_path_face_count(self, mesh):
        """Top index in the route order, with -1 change of strip.

        It is exactly the cycle that tokenize() uses internally, extracted because'
        the two tokenizations share it: it changes only as the vertices come
        written, not what path you follow on the faces.
        """
        graph = mesh.vertex_adjacency_graph
        unvisited_faces = mesh.faces.copy()
        sequence = []
        while unvisited_faces.shape[0] > 0:
            if len(sequence) == 0 or sequence[-1] == -1:
                cur_face = unvisited_faces[0]
                unvisited_faces = unvisited_faces[1:]
                sequence.extend(cur_face.tolist())
            else:
                cur_cache = sequence[-2:]
                next_token = None
                for common in sorted(list(nx.common_neighbors(graph, cur_cache[0], cur_cache[1]))):
                    common_face = sorted(np.array(cur_cache + [common]))
                    equals = np.where((unvisited_faces == common_face).all(axis=1))[0]
                    assert len(equals) == 1 or len(equals) == 0
                    if len(equals) == 1:
                        next_token, next_face_index = common, equals[0]
                        break
                if next_token is not None:
                    unvisited_faces = np.delete(unvisited_faces, next_face_index, axis=0)
                    sequence.append(int(next_token))
                else:
                    sequence.append(-1)
        return sequence

    def length_token(self, obj_file):
        """Token sequence for this mesh, BOS and EOS included.

        Without Augmentation: it is used to decide whether the mesh enters into the context,
        not to reproduce exactly what the training will see.
        Returns a huge number if the mesh is not tokenizable, so
        that any roof excludes it.
        """
        try:
            mesh = trimesh.load(obj_file, force="mesh")
            v, f = self.sort_vertices_and_faces(
                normalize_vertices(mesh.vertices), mesh.faces)
            if v is None or f is None:
                return 10 ** 9
            dis = trimesh.Trimesh(vertices=v, faces=f)
            seq, _ = (self.tokenize_indices(dis) if self.vertex_indices_enabled
                      else self.tokenize(dis))
            return len(seq) + 2          # bos + eos
        except Exception:
            return 10 ** 9

    def length_tree(self, obj_file):
        """Steps of the tree visit, or a huge number if not tokenizable.

        Separated from length_token Because they're two different sizes: AMT
        It costs 4.55 tokens per face, the tree 2.50 steps. Mix them in one
        cache alone, as it was before, makes the wrong roof apply -- and in
        To dangerously, it would bring in meshes that break into the AMT context.
        """
        try:
            from meshpad.dataset.tree_encoding import length as _length
            import trimesh as _tm
            mesh = trimesh.load(obj_file, force="mesh")
            v, f = self.sort_vertices_and_faces(
                normalize_vertices(mesh.vertices), mesh.faces)
            if v is None or f is None:
                return 10 ** 9
            t = _tm.Trimesh(vertices=v, faces=f, process=False)
            _tm.repair.fix_winding(t)
            return _length(v, np.asarray(t.faces), self.tree_bit,
                         self.repair_manifold)
        except Exception:
            return 10 ** 9

    def tokenize_indices(self, mesh, check_ratio=False):
        """As tokenize(), but an already issued vertex becomes a single token-index.

        Token space (before +3 applying the model):
            0..127 co-ordinates + 128 separator + 129 bos + 130 eos
            131+k k-th summit issued, k < max_index
        Beyond max_index folds back on the coordinates, so a mesh with many
        summits remain representative instead of failing.
        """
        naive_v_length = mesh.faces.shape[0] * 9
        sequence = self.item_path_face_count(mesh)
        dis = np.clip(
            np.asarray((mesh.vertices.copy() + 0.5) * self.num_tokens).astype(np.int64),
            0, self.num_tokens - 1,
        )
        final_sequence, id_sequence = [], []
        result_table = {}
        split_flag = 3
        for token_id in sequence:
            if token_id == -1:
                final_sequence.append(self.num_tokens)   # separator
                id_sequence.append(self.id_sep)
                split_flag = 3
                continue
            vertex_idx = 3 - split_flag if split_flag > 0 else 3
            k = result_table.get(token_id)
            if k is not None and k < self.max_index:
                final_sequence.append(self.base_index + k)
                id_sequence.append(self.reuse_id + vertex_idx)
            else:
                if token_id not in result_table:
                    result_table[token_id] = len(result_table)
                final_sequence.extend(int(x) for x in dis[token_id])
                if split_flag > 0:
                    id_sequence.extend([4 + 3 * vertex_idx, 5 + 3 * vertex_idx, 6 + 3 * vertex_idx])
                else:
                    id_sequence.extend([13, 14, 15])
            if split_flag > 0:
                split_flag -= 1
        assert len(final_sequence) == len(id_sequence)
        if check_ratio and len(final_sequence) / naive_v_length > self.max_seq_ratio:
            return None, None
        return final_sequence, id_sequence

    def tokenize(self, mesh, check_ratio=False):
        """Convert a trimesh.Trimesh into a flat token sequence.

        This implementation is adapted from
        ``third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/loop_set_256.py``. The
        adaptation adds an optional ``check_ratio`` parameter which, when
        True, causes this function to return ``(None, None)`` for meshes whose
        tokenized length exceeds ``self.max_seq_ratio`` of a naive length
        estimate. The original comment in the source file is preserved above.

        Parameters
        - mesh: ``trimesh.Trimesh`` instance
        - check_ratio (bool): if True, check the token length ratio and
            possibly filter out long sequences (used during dataset construction).

        Returns
        - (final_sequence, id_sequence): two lists of ints representing the
            token values and token id categories. If filtered by check_ratio,
            returns (None, None).
        """

        naive_v_length = mesh.faces.shape[0] * 9

        graph = mesh.vertex_adjacency_graph

        unvisited_faces = mesh.faces.copy()
        dis_vertices = np.asarray((mesh.vertices.copy() + 0.5) * self.num_tokens)

        sequence = []
        
        while unvisited_faces.shape[0] > 0:
            # find the face with the smallest index
            if len(sequence) == 0 or sequence[-1] == -1:
                cur_face = unvisited_faces[0]
                unvisited_faces = unvisited_faces[1:]
                sequence.extend(cur_face.tolist())
            else:
                cur_cache = sequence[-2:]
                commons = sorted(
                    list(nx.common_neighbors(graph, cur_cache[0], cur_cache[1]))
                )
                next_token = None
                for common in commons:
                    common_face = sorted(np.array(cur_cache + [common]))
                    # find index of common face
                    
                    equals = np.where((unvisited_faces == common_face).all(axis=1))[0]
                    
                    assert len(equals) == 1 or len(equals) == 0
                    if len(equals) == 1:
                        next_token = common
                        next_face_index = equals[0]
                        break
                if next_token is not None:
                    unvisited_faces = np.delete(
                        unvisited_faces, next_face_index, axis=0
                    )
                    sequence.append(int(next_token))
                else:
                    sequence.append(-1)  # split token


        final_sequence = []
        id_sequence = []
        split_flag = 3
        
        for token_id in sequence:
            if token_id == -1:
                final_sequence.append(self.num_tokens)  # split token
                id_sequence.append(3)
                split_flag = 3
                
            else:
                vertex_idx = 3 - split_flag if split_flag > 0 else 3
                final_sequence.extend(dis_vertices[token_id].tolist())
                if split_flag == 0:
                    id_sequence.extend([13, 14, 15])  # xyz for following triangle
                else:
                    id_sequence.extend([4+3*vertex_idx, 5+3*vertex_idx, 6+3*vertex_idx])  # xyz for starting triangle
                    split_flag -= 1
                    

        assert len(final_sequence) == len(id_sequence)
        cur_ratio = len(final_sequence) / naive_v_length
        if check_ratio and cur_ratio >= self.max_seq_ratio:
            return None, None
        else:
            return final_sequence, id_sequence
    # Replace in obj_folder_dataset.py

    def tokenize_vq(self, mesh, check_ratio=False):
        """Convert a trimesh.Trimesh into a flat token sequence using meshgpt-pytorch.

        Parameters
        - mesh: ``trimesh.Trimesh`` instance
        - check_ratio (bool): if True, check the token length ratio and
            possibly filter out long sequences.

        Returns
        - (final_sequence, id_sequence): two lists of ints representing the
            token values and token id categories.
        """
        
        # Let's make sure that the tensors end up on the same GPU as the autoencoder (assuming
        # you passed the autoencoder application to the Dataset class)
        device = next(self.autoencoder.parameters()).device

        # 1. Extract vertices and faces from the mesh and add batch size (B=1) meshgpt-pytorch
        # requires FloatTensor for vertices and LongTensor for faces
        vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=device).unsqueeze(0)
        faces = torch.tensor(mesh.faces, dtype=torch.long, device=device).unsqueeze(0)

        # 2. Get discrete token sequence from the autoencoder
        with torch.no_grad():
            # The output 'codes' is typically of shape [1, seq_len]
            codes = self.autoencoder.tokenize(vertices=vertices, faces=faces)
        
        # Convert the tensioner to a standard Python list for MeshPad pipeline
        final_sequence = codes.flatten().cpu().tolist()

        # 3. Id_sequence management Since the autoencoder uses "opaque" tokens (vocabulary
        # index) without explicit structural distinction (X, Y, Z) used originally, we can fill
        # id_sequence with a generic ID (e.g. 4) to maintain compatibility with the dataloader
        # and forward pass.
        id_sequence = [4] * len(final_sequence)

        # 4. Optional Length Control Use a fixed limit dependent on how meshgpt compresses data.
        # Often the sequence is much shorter than the original 9 tokens per face.
        if check_ratio and len(final_sequence) > (self.n_max_triangles * 9):
            return None, None

        return final_sequence, id_sequence

    # same as third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/loop_set_256.py
    def sort_vertices_and_faces(self, vertices_, faces_):
        """Sort and quantize vertices/faces prior to tokenization.

        This function follows the implementation from
        ``third_party/MeshAnythingV2/third_party.MeshAnythingV2.meshanything_train/loop_set_256.py`` and
        applies quantization, vertex merging, face filtering, and a
        deterministic ordering of faces. It returns either ``(vertices, faces)``
        or ``(None, None)`` if the mesh does not meet minimum triangle
        thresholds after cleanup.

        Parameters
        - vertices_: ndarray of vertex coordinates in [-0.5, 0.5]
        - faces_: list or ndarray of faces (triangles)

        Returns
        - (vertices, faces) or (None, None)
        """
        assert (vertices_ <= 0.5).all() and (vertices_ >= -0.5).all()  # [-0.5, 0.5]
        vertices = (vertices_ + 0.5) * self.num_tokens  # [0, num_tokens]
        vertices -= 0.5  # for evenly distributed, [-0.5, num_tokens -0.5] will be round to 0 or num_tokens (-1)
        vertices_quantized_ = np.clip(vertices.round(), 0, self.num_tokens - 1).astype(
            int
        )  # [0, num_tokens -1]
        origin_face_num = len(faces_)

        cur_mesh = trimesh.Trimesh(vertices=vertices_quantized_, faces=faces_)

        cur_mesh.merge_vertices()
        cur_mesh.update_faces(cur_mesh.nondegenerate_faces())
        cur_mesh.update_faces(cur_mesh.unique_faces())
        cur_mesh.remove_unreferenced_vertices()

        if (
            len(cur_mesh.faces) < self.min_triangles / 3 * 2
            or len(cur_mesh.faces) < origin_face_num * 0.2
        ):
            return None, None

        sort_inds = np.lexsort(cur_mesh.vertices.T)
        vertices = cur_mesh.vertices[sort_inds]
        faces = [np.argsort(sort_inds)[f] for f in cur_mesh.faces]

        faces = [sorted(sub_arr) for sub_arr in faces]

        def sort_faces(face):
            return face[0], face[1], face[2]

        faces = sorted(faces, key=sort_faces)

        vertices = (
            vertices / self.num_tokens - 0.5
        )  # [0, num_tokens -1] to [-0.5, 0.5)  for computing

        return vertices, faces

    def augment_func(self, vertices, faces):
        """Apply augmentation transforms to vertices/faces.

        Currently this forwards to ``meshpad.utils.data_utils.scale_vertices``.
        Returns augmented (vertices, faces).
        """
        vertices = scale_vertices(vertices)
        return vertices, faces

    def get_mesh(self, vertices, faces):
        """Build a trimesh.Trimesh from padded vertex/face arrays."""
        vertices_padding = vertices[:, 0] == self.pad_id
        vertices = vertices[~vertices_padding]
        faces_padding = faces[:, 0] == self.pad_id
        faces = faces[~faces_padding]
        if isinstance(vertices, torch.Tensor):
            vertices = vertices.cpu().numpy()
            faces = faces.cpu().numpy()
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        return mesh

    def get_meshes(self, data_dict):
        """Convert a batch-style data_dict into a list of trimesh objects.

        Expects ``data_dict`` to contain keys "vertices" and "faces" where the
        first dimension indexes batch elements. Returns a list of trimesh
        objects, one for batch element.
        """
        meshes = []
        for i in range(data_dict["vertices"].shape[0]):
            vertices = data_dict["vertices"][i]
            faces = data_dict["faces"][i]
            mesh = self.get_mesh(vertices, faces)
            meshes.append(mesh)
        return meshes