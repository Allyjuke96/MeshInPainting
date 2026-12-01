"""Model with TreeMeshGPT tree encoding on our backbone.

What changes compared to MeshPadAdd, and what doesn't.

DOES NOT change: the LLAMA backbone, the conditioning encoder (RADIO for
sketch, MeshAnything's for points, both frozen), the prefix of
conditioning, optimising, training cycle. So a comparison
With MeshPadAdd, it's encoding and nothing else.

The tree model changes the inputs and output heads:

  input a context position for STEP of the visit, not token.
             The pitch sees a corner, that is six quantized coordinates, which
             the visit told him: they should not be generated.
             of a component have empty slots, marked -1, with an embedding
             dedicated -- it's their generated pad ().

  exit three heads in cascade on the same hidden state, in the order of
             TreeMeshGPT: z, then y conditioning on z, then x conditioning on z and
             y. The two special symbols stand ONLY in the head z, as from them:
             Q = STOP (closes the branch), Q+1 = END.

Because positions are worth less than an AMT token: measured at 392 meshes of
Representable training, AMT costs 4.55 tokens per face and this 2.50 steps,
That is, 1.82x less. Of those 2.50 only 1.48 emit a true summit, 0.93 are
arrests: one third of the cost is to close down the branches.

The backbone has RoPE, so the order in the sequence is enough: let's not add the
Positional sinusoidal encoding that they put by hand.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from meshpad.models.base import MeshPadBase
from meshpad.models.shape_llama_addition import ShapeLlamaConfig
from meshpad.dataset.tree_encoding import dequantize


class MeshPadTree(MeshPadBase):
    """Conditioned decoder on the tree encoding.

    The co-ordinates vocabulary is that of the project,n_discrete_size`
    (128 = 7 bits), which coincides with thequant_bit = 7" of TreeMeshGPT: le
    coordinates are directly comparable between the two encodings.
    """

    SHAPE_LLAMA_CONFIG_CLS = ShapeLlamaConfig

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Accept parameter names from the first tree-encoder checkpoints."""
        renamed = {'emb_asse': 'emb_axis', 'emb_vuoto': 'emb_empty_value', 'fc_vertice': 'fc_vertex', 'fc_arco': 'fc_edge'}
        for key in list(state_dict):
            if key.startswith(prefix):
                module, dot, suffix = key[len(prefix):].partition(".")
                if module in renamed:
                    state_dict.setdefault(prefix + renamed[module] + dot + suffix, state_dict.pop(key))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def __init__(self, args):
        super().__init__(args)
        H = self.config.hidden_size
        Q = self.n_discrete_size = args.n_discrete_size
        self.Q = Q
        self.STOP_EVENT, self.END_INDEX = Q, Q + 1

        # input: corner -> a context position A table only for coordinates, plus one vector per
        # empty slot. The axes have distinct embeddings in emb_axis, so the table remains small
        # and shared instead of triple.
        self.emb_coord = nn.Embedding(Q, H)
        self.emb_axis = nn.Parameter(torch.zeros(3, H))
        self.emb_empty_value = nn.Parameter(torch.zeros(H))
        self.fc_vertex = nn.Linear(3 * H, H)
        self.fc_edge = nn.Linear(2 * H, H)

        # exit: three heads in cascade
        self.head_z = nn.Linear(H, Q + 2)
        self.emb_z = nn.Embedding(Q, H)
        self.head_y = nn.Linear(2 * H, Q)
        self.emb_y = nn.Embedding(Q, H)
        self.head_x = nn.Linear(3 * H, Q)

        for p in (self.emb_axis, self.emb_empty_value):
            nn.init.normal_(p, std=0.02)

    # input

    def _embed_vertex(self, v):
        """(..., 3) coordinate quantizzate o -1 -> (..., H).

        A slot at -1 takesemb_empty_valueIt only happens in the two positions of
        opening of each component, where the edge does not exist yet.
        """
        empty_value = v < 0
        safe_value = v.clamp(min=0)
        e = self.emb_coord(safe_value) + self.emb_axis.view(*([1] * (v.dim() - 1)), 3, -1)
        e = torch.where(empty_value.unsqueeze(-1), self.emb_empty_value.expand_as(e), e)
        return self.fc_vertex(e.flatten(-2))

    def embed_edges(self, edges):
        """(B, N, 6) -> (B, N, H): a context position per step."""
        a = self._embed_vertex(edges[..., :3])
        b = self._embed_vertex(edges[..., 3:])
        return self.fc_edge(torch.cat([a, b], dim=-1))

    # destination

    def heads(self, h, z=None, y=None):
        """Logit of the three heads in cascade.

        In training z and y arrive from the target (trainer forcing). In
        generation come from what the previous head has chosen.
        Returns (logit_z, logit_y, logit_x); the last two are None if not
        You pass z, y respectively.
        """
        lz = self.head_z(h)
        if z is None:
            return lz, None, None
        hz = torch.cat([h, self.emb_z(z.clamp(0, self.Q - 1))], dim=-1)
        ly = self.head_y(hz)
        if y is None:
            return lz, ly, None
        hzy = torch.cat([hz, self.emb_y(y.clamp(0, self.Q - 1))], dim=-1)
        return lz, ly, self.head_x(hzy)

    # ------------------------------------------------------------------- forward

    def forward(self, data_dict, with_speculator=False):
        """Loss on the three heads.

        data_dict, in addition to conditioning, door:
          arcs (B, N, 6) angle seen at each step, -1 in empty slots
          Objectives (B, N, 3) summit to be predicted, in order x,y,z
          special (B, N) 0 for an ordinary step, 1 for stop, 2 end, -1 filling

        Z head is supervised on all true steps (stop and end
        including, which are its classes). Heads y and x only where the target is
        a vertex: there is no y to guess about an arrest, and put
        A fake class would teach noise.
        """
        edges = data_dict["edges"]
        targets = data_dict["targets"]
        specials = data_dict["specials"]
        B, N = specials.shape

        input_conditional_ids = data_dict["conditional_sequence"]
        conditional_face_ids = data_dict["conditional_id_sequence"]
        input_conditional_ids, conditional_face_ids, conditional_attn = (
            self.cut_pad_attn(input_conditional_ids, conditional_face_ids)
        )
        cond_img = self.condition(data_dict)

        cond_tokens_embeds = self.transformer.model.embed_tokens(input_conditional_ids)
        cond_pos = self.transformer.token_embed_positions(
            input_ids=input_conditional_ids, face_ids=conditional_face_ids
        )
        cond_tokens_embeds = cond_tokens_embeds + cond_pos

        mesh_embeds = self.embed_edges(edges)
        full = torch.cat([cond_img, cond_tokens_embeds, mesh_embeds], dim=1)

        valid_entry = specials >= 0
        attn_mesh = valid_entry.long()
        pad_attn = torch.ones(
            (B, self.cond_length), dtype=attn_mesh.dtype, device=attn_mesh.device
        )
        attention_mask = torch.cat([conditional_attn, pad_attn, attn_mesh], dim=1)

        out = self.transformer(
            inputs_embeds=full,
            attention_mask=attention_mask,
            input_conditional_ids=input_conditional_ids,
            input_conditional_face_ids=conditional_face_ids,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        # The status of the pitch t predicts the target OF THE SAME step: the edge is known in
        # the entrance, it should not be staggered by one as in flat tokens. So you take the
        # exact tail of the mesh sequence.
        h = out.hidden_states[-1][:, -N:]

        # order of TreeMeshGPT: z, y, x
        zt, yt, xt = targets[..., 2], targets[..., 1], targets[..., 0]
        target_z = torch.where(specials == 1, torch.full_like(zt, self.STOP_EVENT), zt)
        target_z = torch.where(specials == 2, torch.full_like(zt, self.END_INDEX), target_z)

        lz, ly, lx = self.heads(h, zt, yt)

        m_z = valid_entry
        m_v = specials == 0
        loss_values, weights = {}, {}
        loss_values["z"] = F.cross_entropy(
            lz[m_z].float(), target_z[m_z].clamp(0, self.Q + 1), reduction="mean"
        ) if m_z.any() else lz.sum() * 0
        if m_v.any():
            loss_values["y"] = F.cross_entropy(ly[m_v].float(), yt[m_v], reduction="mean")
            loss_values["x"] = F.cross_entropy(lx[m_v].float(), xt[m_v], reduction="mean")
        else:
            loss_values["y"] = loss_values["x"] = lz.sum() * 0

        loss = loss_values["z"] + loss_values["y"] + loss_values["x"]
        with torch.no_grad():
            acc_z = (lz[m_z].argmax(-1) == target_z[m_z]).float().mean() if m_z.any() else lz.sum() * 0
            if m_v.any():
                correct_items = ((lz[m_v].argmax(-1) == zt[m_v])
                          & (ly[m_v].argmax(-1) == yt[m_v])
                          & (lx[m_v].argmax(-1) == xt[m_v]))
                acc_v = correct_items.float().mean()
            else:
                acc_v = acc_z * 0
        return {
            "loss": loss,
            "loss_z": loss_values["z"].detach(),
            "loss_y": loss_values["y"].detach(),
            "loss_x": loss_values["x"].detach(),
            "acc": acc_v.detach(),        # corrected integer vertex
            "acc_z": acc_z.detach(),      # includes stop and end
        }

    # generation

    @torch.no_grad()
    def generate(self, data_dict, max_steps=2048, sampling_temperature=0.0, top_k=10,
                 do_sample=False, temperature=None, **kw):
        """Visit to pile, one forward per step, as their generated().

        The stack lives here outside the transformer: you pull out a corner, you make a
        forward, pushes up to two new edges. KV cache grows by one
        position by step, so the cost is linear in the steps -- and that's this
        which makes the encoding cheaper than AMT, not a faster decoder.

        temperature 0 = greedy, to stay comparable with others
        comparison of the project. We do not replicate their variable temperature
        with the stack or their control of duplicates: they are choices of
        sampling that would change the meter.
        """
        assert data_dict["conditional_sequence"].shape[0] == 1, "Batch 1 only"
        # Compatibility with HuggingFace names, which use the other scripts: without this --
        # sample would be silently ignored and the tree arm would be valid greedy while the AMT
        # sample, i.e. two different meters on the same curve.
        if do_sample:
            sampling_temperature = float(temperature if temperature is not None
                                else (sampling_temperature or 1.0))
        elif temperature is not None and sampling_temperature == 0.0:
            sampling_temperature = 0.0
        dev = next(self.parameters()).device

        input_conditional_ids = data_dict["conditional_sequence"]
        conditional_face_ids = data_dict["conditional_id_sequence"]
        input_conditional_ids, conditional_face_ids, conditional_attn = (
            self.cut_pad_attn(input_conditional_ids, conditional_face_ids)
        )
        cond_img = self.condition(data_dict)
        cond_tokens_embeds = self.transformer.model.embed_tokens(input_conditional_ids)
        cond_tokens_embeds = cond_tokens_embeds + self.transformer.token_embed_positions(
            input_ids=input_conditional_ids, face_ids=conditional_face_ids
        )
        prefix = torch.cat([cond_img, cond_tokens_embeds], dim=1)

        cache = None
        out = self.transformer(
            inputs_embeds=prefix,
            input_conditional_ids=input_conditional_ids,
            input_conditional_face_ids=conditional_face_ids,
            output_hidden_states=True, use_cache=True, return_dict=True,
        )
        cache = out.past_key_values

        EMPTY_VALUE = torch.full((3,), -1, dtype=torch.long, device=dev)

        def step_index(edge, forbid=()):
            """Predict the next vertex or stop event. Mask the events in forbid for this traversal step."""
            nonlocal cache
            emb = self.embed_edges(edge.view(1, 1, 6))
            o = self.transformer(
                inputs_embeds=emb, past_key_values=cache,
                output_hidden_states=True, use_cache=True, return_dict=True,
            )
            cache = o.past_key_values
            h = o.hidden_states[-1][:, -1]
            lz, _, _ = self.heads(h)
            if forbid:
                lz = lz.clone()
                for t in forbid:
                    lz[..., t] = float("-inf")
            z = self._choose(lz, top_k, sampling_temperature)
            if z.item() >= self.Q:
                return None, z.item() == self.END_INDEX
            _, ly, _ = self.heads(h, z)
            y = self._choose(ly, top_k, sampling_temperature)
            _, _, lx = self.heads(h, z, y)
            x = self._choose(lx, top_k, sampling_temperature)
            return torch.cat([x, y, z]), False

        # Match the training traversal. Push each half-edge once and force STOP for structural closures.
        def _k(v):
            return tuple(int(x) for x in v)

        triangles, steps = [], 0
        end_index = False
        first_component = True
        added = set()
        while not end_index and steps < max_steps:
            # Opening of a component: two steps to incomplete edge. Both specials are prohibited
            # on the first component -- an empty mesh is not an acceptable response. From the
            # second forward END_INDEX is allowed, and it's the way the model says "there are no
            # others"; STOP remains forbidden because there is no branch to close.
            _forbid = ((self.STOP_EVENT, self.END_INDEX) if first_component
                      else (self.STOP_EVENT,))
            v0, end_index = step_index(torch.cat([EMPTY_VALUE, EMPTY_VALUE]), _forbid); steps += 1
            if v0 is None:
                break
            v1, end_index = step_index(torch.cat([v0, EMPTY_VALUE]), (self.STOP_EVENT,)); steps += 1
            if v1 is None:
                break
            opening = (_k(v0), _k(v1))
            v2, end_index = step_index(torch.cat([v0, v1]), (self.STOP_EVENT,)); steps += 1
            first_component = False
            if v2 is None:
                continue
            triangles.append(torch.stack([v0, v1, v2]))
            stack_items = [(v0, v1), (v2, v0), (v1, v2)]
            added |= {(_k(a), _k(b)) for a, b in stack_items}
            seen = set()
            while stack_items and steps < max_steps:
                a, b = stack_items.pop()
                ka, kb = _k(a), _k(b)
                new_item, end_index = step_index(torch.cat([b, a])); steps += 1
                if (kb, ka) == opening or (ka, kb) in seen:
                    if end_index:
                        break
                    continue
                seen.add((ka, kb)); seen.add((kb, ka))
                if new_item is None:
                    if end_index:
                        break
                    continue
                triangles.append(torch.stack([b, a, new_item]))
                kn = _k(new_item)
                for pair, cc in (((kn, kb), (new_item, b)), ((ka, kn), (a, new_item))):
                    if pair not in added:
                        added.add(pair); stack_items.append(cc)
            if end_index:
                break

        if not triangles:
            return {"face_count": np.zeros((0, 3, 3)), "steps": steps}
        tri = torch.stack(triangles).cpu().numpy()
        return {"face_count": dequantize(tri, int(np.log2(self.Q))), "steps": steps}

    def _choose(self, logit, top_k=10, sampling_temperature=0.0):
        """Greedy by default; top-k with temperature if required."""
        if sampling_temperature <= 0:
            return logit.argmax(-1).view(1)
        p = torch.softmax(logit.float() / sampling_temperature, dim=-1)
        pk, ik = torch.topk(p, k=min(top_k, p.shape[-1]), dim=-1)
        j = torch.multinomial(pk, 1)
        return ik.gather(-1, j).view(1)
