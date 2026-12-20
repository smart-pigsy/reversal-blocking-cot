"""Per-request resets and purely tensor-based first-event routing."""

import torch
from bank import ENTROPY


class MixedMessages:
    """Rows of a reset request bypass both attention and MLP message mixers."""

    def __init__(self, bank, reset):
        self.bank = bank
        self.mask = reset[None, :, None]

    def mix(self, layer, destinations, weights, side):
        mixed = self.bank.mix(layer, destinations, weights, side)
        return torch.where(self.mask, torch.stack(destinations).to(mixed), mixed)


class Scanner:
    def __init__(self, idx, bounds, events):
        self.idx = idx
        self.bounds = bounds
        self.events = events
        device = idx.device
        self.stage = torch.zeros(idx.size(1), device=device, dtype=torch.long)
        lengths = torch.tensor([b - a for a, b in zip(bounds, bounds[1:])], device=device)
        self.owner = torch.repeat_interleave(
            torch.arange(len(events), device=device), lengths, output_size=bounds[-1]
        )
        self.locked = torch.zeros(bounds[-1], device=device, dtype=torch.bool)
        self.last = torch.zeros_like(self.stage)
        self.logs = [[] for e in events]
        self.counter = torch.arange(bounds[-1], device=device)
        self.starts = torch.tensor(bounds[:-1], device=device)
        self.nw = len(idx)

    def step(self, p, h, positions, prior, chips):
        # One stage per request per round. All positions remain eligible apart
        # from previously committed slots. Slot labels enter only the log.
        active = self.stage.clone()
        reset = torch.zeros_like(self.locked)
        output = prior
        for w, chip in enumerate(chips):
            eligible = active == w
            score = chip.scores(h, positions)
            unlocked = score.masked_fill(self.locked, -torch.inf)
            winner = torch.stack([unlocked[a:b].argmax() + a for a, b in zip(self.bounds, self.bounds[1:])])
            fire = eligible & (unlocked[winner] > 0)
            mask = torch.zeros_like(self.locked).scatter_(0, winner, fire)
            updated, _, v, k, z = chip(h, positions, output, mask)
            output = updated
            self.stage += fire.long()
            self.last = torch.where(fire, p, self.last)
            self.locked |= mask
            reset |= fire[self.owner]
            # Diagnostic reads are detached from the routing calculation.
            loc = self.idx[w]
            other = self.idx[1 - w] if self.nw == 2 else loc
            above = torch.stack([(unlocked[a:b] > 0).sum() for a, b in zip(self.bounds, self.bounds[1:])])
            diag = torch.stack(
                [
                    eligible,
                    fire,
                    winner - self.starts,
                    winner == loc,
                    winner == other,
                    above,
                    score[other] > 0,
                    v[loc],
                    k[loc],
                    z[loc],
                    v[winner],
                    k[winner],
                    z[winner],
                ],
                1,
            ).tolist()
            for j, (enabled, f, where, hit, cross, n, candidate, a, b, c, av, bv, cv) in enumerate(diag):
                if not enabled:
                    continue
                self.logs[j].append(
                    dict(
                        pass_id=p,
                        wall=w + 1,
                        candidates=n,
                        cross_candidate=bool(candidate) if self.nw == 2 else None,
                        v=a,
                        k=b,
                        z=c,
                    )
                )
                if f:
                    self.events[j].append(
                        dict(
                            pass_id=p,
                            wall=w + 1,
                            position=where,
                            hit=bool(hit),
                            fired=1,
                            cross=bool(cross) if self.nw == 2 else None,
                            v=a,
                            k=b,
                            z=c,
                            actual_v=av,
                            actual_k=bv,
                            written=cv,
                            reset_messages=True,
                        )
                    )
        return output, reset


def dynamic_coda(worker, model, processor, cur, loc, row, wall, p, layers, logs, events):
    src = layers(type(cur)(cur.attn_res, cur.partial, list(cur.blocks)), 18, 24, "inflight_coda")
    slim = type(src)(src.attn_res, src.partial[loc - 1], [b[loc - 1] for b in src.blocks])
    h = model.norm(slim.compute_output())
    logits = processor._compute_lm_head(model.logits_processor, h, model.lm_head)[
        :, : len(worker.emb)
    ].float()
    prob = logits.softmax(-1)
    entropy = float(-torch.special.xlogy(prob, prob).sum())
    t = int(logits.argmax())
    val = worker.lookup.get(t)
    fire = val is not None and entropy <= ENTROPY
    trace = dict(
        wall=wall + 1,
        pass_id=p,
        entropy=entropy,
        token_id=t,
        read=val,
        correct=val == row["zs"][wall],
        demo_copy=val in row["demos"],
        demo_answer_copy=val in row["demo_answers"],
        reset_messages=fire,
    )
    logs.append(trace)
    if fire:
        events.append(trace)
        return prob @ worker.emb
    return None
