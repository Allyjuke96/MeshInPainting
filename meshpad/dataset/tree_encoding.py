"""Tree Tokening, in the style of TreeMeshGPT.

Because it exists: AMT emits ~4.5 token plates per face, so ~4.5 steps of
face decoder. TreeMeshGPT emits ONE: every step the model sees one
corner (two vertices, taken from the stack of the visit) and predicts the third summit
of the triangle that leans, or a stop sign. The edge does not
It's to be generated, it's called the visit -- that's where the savings stand.

Difference compared to their code:third_party/TreeMeshGPT/fns.pyBuilt
the half-edge structure with ...open3d... which is not in this environment.
We build with trimesh and a twin dictionary: a half-edge per corner of
Face, suck down along the face, and look for the opposite corner.
condition of variety becomes explicit -- an angle oriented cannot
appear twice -- instead of coming as an exception from open3d.

The visit ()sequence_ioExperiment completecreate_io_sequence`:
DFS on stack, one segment per connected component, stop label when
The triangle in front has already been issued or the corner has no twin.

Output value space (before any shift made by the model):
    0..Q-1 coordinated quantized, with Q = 2**bit
    Q STOP (the branch closes)
    Q+1 END (mesh is over)
"""

import numpy as np
import trimesh


class NonManifold(Exception):
    """The mesh doesn't admit a coherent half-edge structure."""


def half_edges(face_count):
    """Half-edge for face corner, with successor and twin.

    Returns (vertices_hs, succ, twin):
      vertices_hs  (3F, 2) the oriented extremes of each half-edge
      succ (3F,) the next half-edge along the same face
      twin (3F,) the opposite half-edge, -1 if face is on board

    Raise NonVarieta if a oriented edge appears twice, which is the
    same condition that makes HalfEdgeTriangleMesh fail in open3d.
    """
    F = np.asarray(face_count, dtype=np.int64)
    n = len(F)
    vertices_hs = np.empty((3 * n, 2), dtype=np.int64)
    succ = np.empty(3 * n, dtype=np.int64)
    for j in range(3):
        vertices_hs[j::3, 0] = F[:, j]
        vertices_hs[j::3, 1] = F[:, (j + 1) % 3]
        succ[j::3] = np.arange(n) * 3 + (j + 1) % 3

    index = {}
    for i, (a, b) in enumerate(vertices_hs):
        key = (int(a), int(b))
        if key in index:
            raise NonManifold(f"repeated oriented edge: {key}")
        index[key] = i

    twin = np.full(3 * n, -1, dtype=np.int64)
    for i, (a, b) in enumerate(vertices_hs):
        g = index.get((int(b), int(a)))
        if g is not None:
            twin[i] = g
    return vertices_hs, succ, twin


def reorder(vertices, face_count):
    """Ordering TreeMeshGPT: vertices by (z,y,x), then faces, then rotation.

    It is used to reproduce their order of visit. The order changes which
    component starts first and then the sequence, not its validity.
    Transcribed byprepare_halfedge_mesh` in fns.py, without double passage
    for open3d that there renumbers the vertices.
    """
    V = np.asarray(vertices)
    F = np.asarray(face_count, dtype=np.int64)
    ordering = np.lexsort((V[:, 0], V[:, 1], V[:, 2]))
    V = V[ordering]
    remap = np.zeros(len(ordering), dtype=np.int64)
    remap[ordering] = np.arange(len(ordering))
    F = remap[F]
    face_order = np.lexsort((F[:, 0], F[:, 1], F[:, 2]))
    F = F[face_order][:, [2, 0, 1]]
    return V, F


def sequence_io(vertices_hs, succ, twin, stop_event=-1):
    """DFS visit: for each step the edge in the entrance and the summit to be predicted.

    Returns (arches, targets) as list of segments, one per component
    connected, in the same format ascreate_io_sequence`:
      arcs[s][t] pair of vertex indices view at pitch t
      objectives[s][t] index of the summit to be predicted, or

    Transcription of create_io_sequence. The two differences are of form, not of
    substance: here half-edges are array instead of open3d objects, and the
    "Add-on map" is an array of Booleans instead of a dictionary.
    """
    n_hs = len(vertices_hs)
    added = np.zeros(n_hs, dtype=bool)
    pending_items = set(range(n_hs))

    seg_edges, seg_targets = [], []

    while pending_items:
        edges, targets = [], []
        seen = set()

        current = next(iter(pending_items))
        start_index = len(edges)
        edges.append(vertices_hs[current].tolist())

        # Opening: the first face always exists, its three half-edges all enter the stack.
        right_side = succ[current]
        left_side = succ[right_side]
        targets.append(int(vertices_hs[right_side][1]))

        stack_items = []
        for idx in (current, left_side, right_side):
            stack_items.append(int(idx))
            added[idx] = True

        while stack_items:
            cur = stack_items.pop()
            edges.append(vertices_hs[cur].tolist()[::-1])

            # Closing of the tour: we are back on the starting edge.
            if edges[-1] == edges[start_index]:
                targets.append(stop_event)
                seen.add(cur)
                continue
            if cur in seen:
                targets.append(stop_event)
                continue
            seen.add(cur)

            g = int(twin[cur])
            if g == -1:                      # edge of edge: nothing in front
                targets.append(stop_event)
                continue

            seen.add(g)
            right_side = int(succ[g])
            left_side = int(succ[right_side])
            targets.append(int(vertices_hs[right_side][1]))

            if added[right_side] and added[left_side]:
                # The triangle in front is already there: the branch closes.
                targets[-1] = stop_event
            else:
                if not added[left_side]:
                    stack_items.append(left_side)
                    added[left_side] = True
                if not added[right_side]:
                    stack_items.append(right_side)
                    added[right_side] = True

        pending_items -= seen
        if not seen:                        # saver: avoid endless lap
            pending_items.discard(current)
        seg_edges.append(edges)
        seg_targets.append(targets)

    return seg_edges, seg_targets


def minimal_pruning(face_count):
    """Faces index to keep because the half-edge structure exists.

    He runs his faces in order and keeps those whose three edges are oriented
    And he who arrives on a corner already taken is discarded.
    minimum repair that makes the structure buildable.

    Measured on 05/11/2025 on 1018 training meshes: port the usable
    392 (38.5%) to 804 (79.0%) and classes with at least 8 meshes 22 to 29 on
    32, at a price of 7.7% of median faces on 372 which are repaired
    (0% of the 432 that were already varieties). The target loses surface,
    then it should be applied to ALL arms of a comparison, not only to that to
    tree, otherwise the two encodings see different meshes.
    """
    selected_items = set()
    retained = []
    for k, f in enumerate(np.asarray(face_count, dtype=np.int64)):
        edges = [(int(f[j]), int(f[(j + 1) % 3])) for j in range(3)]
        if any(sp in selected_items for sp in edges):
            continue
        selected_items.update(edges)
        retained.append(k)
    return np.asarray(retained, dtype=np.int64)


def quantize(vertices, bit=7):
    """From [-0.5, 0.5] to 0.2**bit-1, as quantize_verts by TreeMeshGPT."""
    q = 2 ** bit
    v = (np.asarray(vertices) + 0.5) * q
    return np.clip(np.rint(v - 0.5), 0, q - 1).astype(np.int64)


def dequantize(q, bit=7):
    """Inverse of quantity, in the middle of the cell."""
    n = 2 ** bit
    return (np.asarray(q, dtype=np.float64) + 0.5) / n - 0.5


def tokenize_mesh(vertices, face_count, bit=7, repair_mesh=False):
    """Mesh -> (arches, targets, specials) in quantized coordinates.

    arcs (N, 6) the two vertices of the edge seen in step t
    Objectives (N, 3) the vertex to be predicted, or a line of special values
    Specials (N,) 0 = true vertex, 1 = ARREST, 2 = END

    The last step of the whole sequence brings END. The opening steps of each
    component use placeholder edges. An edge coordinate is -1 when the
    vertex is unknown, matching the padding used during generation.
    """
    q = 2 ** bit
    V, F = reorder(vertices, face_count)
    Vq = quantize(V, bit)
    # Quantifying can cause distinct vertices to collapse: the degeneratec faces that result would
    # break the condition of variety, so they are removed here.
    _, inverse = np.unique(Vq, axis=0, return_inverse=True)
    F = inverse[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if len(F) == 0:
        raise NonManifold("No nondegenerate faces remain after quantization")
    Vq = np.unique(Vq, axis=0)

    if repair_mesh:
        # Pruning must be done AFTER quantization: it is the fusion of vertices that creates
        # part of the repeated edges, then pruning first would remove faces that would have
        # become good anyway.
        F = F[minimal_pruning(F)]
        if len(F) == 0:
            raise NonManifold("no face survives pruning")
    vertices_hs, succ, twin = half_edges(F)
    seg_edges, seg_targets = sequence_io(vertices_hs, succ, twin)

    PAD = np.full(3, -1, dtype=np.int64)
    edges, targets, specials = [], [], []
    for sa, so in zip(seg_edges, seg_targets):
        # Step 0 of each component: no known edge, the first vertex is foretold. Step 1: One
        # vertex is known.
        edges.append(np.concatenate([PAD, PAD]))
        targets.append(Vq[sa[0][0]]); specials.append(0)
        edges.append(np.concatenate([Vq[sa[0][0]], PAD]))
        targets.append(Vq[sa[0][1]]); specials.append(0)
        for a, o in zip(sa, so):
            edges.append(np.concatenate([Vq[a[0]], Vq[a[1]]]))
            if o == -1:
                targets.append(np.full(3, q, dtype=np.int64)); specials.append(1)
            else:
                targets.append(Vq[o]); specials.append(0)
    specials[-1] = 2
    targets[-1] = np.full(3, q + 1, dtype=np.int64)
    return (np.stack(edges), np.stack(targets), np.asarray(specials, dtype=np.int64))


def faces_from_sequence(edges, targets, bit=7):
    """Inverse of tokenice: reconstructs the valid triangles.

    One step produces a face only if the edge is complete and the goal is
    a true vertex. Same mask as their generated().
    """
    A = np.asarray(edges).reshape(-1, 2, 3)
    O = np.asarray(targets).reshape(-1, 1, 3)
    accepted = (A >= 0).all(axis=(1, 2)) & (O >= 0).all(axis=(1, 2)) & (O < 2 ** bit).all(axis=(1, 2))
    tri = np.concatenate([A[accepted], O[accepted]], axis=1)
    return dequantize(tri, bit)


def pruned_faces(vertices, face_count, bit=7):
    """Faces that remain after quantization and minimum pruning.

    It serves the control arm: the AMT tokenizer needs to see EXACTLY
    the mesh that sees the tree one, otherwise the comparison between the two
    encoding is confused by the target.
    """
    V, F = reorder(vertices, face_count)
    Vq = quantize(V, bit)
    _, inverse = np.unique(Vq, axis=0, return_inverse=True)
    F = inverse[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if len(F):
        F = F[minimal_pruning(F)]
    return np.unique(Vq, axis=0), F


def length(vertices, face_count, bit=7, repair_mesh=False):
    """Decoder steps for this mesh, or a huge number if not tokenizable.

    One step = a position in context, so this is the direct cost from
    compare with ~4,5 tokens per AMT face.
    """
    try:
        edges, _, _ = tokenize_mesh(vertices, face_count, bit, repair_mesh)
        return len(edges)
    except Exception:
        return 10 ** 9
