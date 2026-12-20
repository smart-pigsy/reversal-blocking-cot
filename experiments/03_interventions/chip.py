"""Frozen affine heads, one affine gate per trigger, compiled exact finite ALU."""

import torch
from torch import nn
from torch.nn import functional as F
from bank import ADD, MOD, T1, T2, XOR, POOLS, operate, OUT, save, SEED

WIDTH = {ADD: 50, MOD: 23, T1: 45, T2: 45, XOR: 16}
GRID = {ADD: 50, MOD: 23, T1: 7, T2: 23, XOR: 16}


def shift(x, positions, n):
    # Zero padding at each request boundary, including in packed prefill.
    return torch.where((positions >= n)[:, None], torch.roll(x, n, 0), 0.0)


def offsets(op):
    return (12, 6) if op in (ADD, XOR) else (17, 10)


def gate_input(h, positions):
    return torch.cat([h, shift(h, positions, 1)], -1)


def heads_input(h, positions, offsets):
    t = shift(h, positions, 1)
    return tuple(torch.cat([shift(h, positions, n), t], -1) for n in offsets)


def ridge(x, y, reg=0.025):
    # Dual ridge, unregularized intercept. Materialize only the frozen affine map.
    x = x.float()
    y = y.float()
    mu, avg = x.mean(0), y.mean(0)
    xc = x - mu
    gram = xc @ xc.T
    gram.diagonal().add_(reg * gram.diagonal().mean().clamp_min(1e-8))
    w = xc.T @ torch.linalg.solve(gram, y - avg)
    return w, avg - mu @ w


def onehot(x, n):
    return F.one_hot(x.long(), n).float()


class Chip(nn.Module):
    def __init__(self, op, readers, book, gate):
        super().__init__()
        self.offsets = offsets(op)
        width, grid = WIDTH[op], GRID[op]
        values = torch.arange(width)
        self.register_buffer("values", values)
        self.register_buffer("reduce", onehot(values % grid, grid))
        self.register_buffer("vw", readers[0][0])
        self.register_buffer("vb", readers[0][1])
        self.register_buffer("kw", readers[1][0])
        self.register_buffer("kb", readers[1][1])
        self.register_buffer("gate_w", gate[0])
        self.register_buffer("gate_b", gate[1])
        pairs = torch.cartesian_prod(torch.arange(grid), torch.arange(grid))
        self.register_buffer(
            "and_w", torch.cat([onehot(pairs[:, i], grid) for i in (0, 1)], 1).T.contiguous()
        )
        outputs = torch.tensor([operate(op, a, b) for a, b in pairs.tolist()])
        self.register_buffer("out_w", onehot(outputs, 99))
        self.register_buffer("book", book)

    def predict(self, h, pos, loc):
        v, k = heads_input(h, pos, self.offsets)
        return (v[loc] @ self.vw + self.vb).argmax(-1), (k[loc] @ self.kw + self.kb).argmax(-1)

    def alu(self, v, k):
        a = (self.values == v[:, None]).float() @ self.reduce
        b = (self.values == k[:, None]).float() @ self.reduce
        return F.relu(torch.cat([a, b], -1) @ self.and_w - 1.0) @ self.out_w

    def scores(self, h, pos):
        return (gate_input(h, pos) @ self.gate_w + self.gate_b).flatten()

    def forward(self, h, pos, prior, forced=None):
        gate = (gate_input(h, pos) @ self.gate_w + self.gate_b).flatten() > 0
        # Static arm switch only. The automatically gated path receives no site.
        if forced is not None:
            gate = forced
        v, k = self.predict(h, pos, slice(None))
        scores = self.alu(v, k)
        result = torch.where(gate[:, None], prior.float() + scores @ self.book, prior.float())
        return result, gate, v, k, scores.argmax(-1)


def fit_gate(blocks, w):
    """Each block holds one live prompt and visit. Mine negatives at all sites.
    Calibrate on first crossings of entire held-out trajectories, not flat tokens.
    """
    # (row, pass, age since last write, target, other, locked, hidden)
    dev = blocks[0][-1].device
    lengths = [len(b[-1]) for b in blocks]
    width = blocks[0][-1].size(1)
    start = torch.tensor([0] + lengths, device=dev).cumsum(0)[:-1]
    row, p, age, at, other, lock = torch.tensor([b[:-1] for b in blocks], device=dev).T
    destination = at + start
    h = torch.cat([b[-1] for b in blocks])
    train = row < 240
    ready = age >= (2 + w)
    valid = at != lock
    positive = train & ready & valid
    early = train & ~ready & valid
    assert int(positive.sum()) > 0 and int(early.sum()) > 0

    def features(i):
        return torch.cat([h[i], h[i - 1]], 1).float()

    def score(weight, bias):
        # Two projections avoid expanding the entire sequence to 2H floats.
        slices = []
        for chunk in h.split(8192):
            slices.append(chunk.float() @ weight.reshape(2, width).T)
        raw = torch.cat(slices)
        s = raw[:, 0] + torch.roll(raw[:, 1], 1) + bias
        s[start] = raw[start, 0] + bias
        return s

    def subset(z, n):
        return z[torch.linspace(0, len(z) - 1, min(n, len(z)), device=dev).long()]

    pos = subset(destination[positive], 500)
    neg = destination[early]
    if w or bool((other >= 0).any()):
        neg = torch.cat([neg, subset((start + other)[train], 480)])
    sample = subset(start[train] + at[train] - 1, 300)
    neg = torch.cat([neg, sample, subset(start[train] + 5, 240)])
    hard = neg
    owner = torch.repeat_interleave(
        torch.arange(len(row), device=dev), torch.tensor(lengths, device=dev), output_size=len(h)
    )
    allowed = train[owner].clone()
    allowed[destination[positive]] = False
    allowed[start] = False
    for _ in range(3):
        ids = torch.cat([pos, hard])
        wgt, bias = ridge(features(ids), (torch.arange(len(ids), device=dev) < len(pos))[:, None], 0.005)
        s = score(wgt, bias)
        difficult = s.masked_fill(~allowed, -torch.inf).topk(256).indices
        hard = torch.cat([hard, difficult]).unique()
    # On the held-out 60, include all early visits and all competing positions.
    # Locking is independent of the label and uses the actual first write.
    scores = s.clone()
    scores[(start + lock)[lock >= 0]] = -torch.inf
    top = torch.full_like(start, -torch.inf, dtype=s.dtype).scatter_reduce_(0, owner, scores, reduce="amax")
    hit = scores[destination] == top
    cross = (other >= 0) & (scores[start + other] == top)
    held = ~train
    assert int((held & ready & valid).sum()) > 0
    trials = top[held].unique().sort().values
    cuts = torch.cat([trials[:1] - 1e-4, (trials[:-1] + trials[1:]) * 0.5])
    chosen = top[held, None] > cuts
    event = torch.full((60, len(cuts)), 9, device=dev, dtype=torch.long)
    event.scatter_reduce_(
        0, (row[held, None] - 240).expand_as(chosen), torch.where(chosen, p[held, None], 9), reduce="amin"
    )
    first = chosen & (event[row[held] - 240] == p[held, None])
    tp = (first & (hit & ready)[held, None]).sum(0)
    fp = (first & (~hit | ~ready)[held, None]).sum(0)
    pre = (first & (~ready)[held, None]).sum(0)
    xc = (first & cross[held, None]).sum(0)
    objective = 2 * tp / (60 + tp + fp) - (pre + xc) / 60
    j = int(objective.argmax())
    threshold = cuts[j]
    meta = dict(
        threshold=float(threshold),
        direction_n=240,
        calibration_n=60,
        positions=len(h),
        early_negatives=int(early.sum()),
        other_negatives=int(((other >= 0) & train).sum()),
        calibration_early=int(pre[j]),
        calibration_tp=int(tp[j]),
        calibration_fires=int(tp[j] + fp[j]),
        calibration_cross=int(xc[j]) if bool((other >= 0).any()) else None,
        visited=len(blocks),
        calibration_visited=int(row[held].unique().numel()),
    )
    return (wgt, bias - threshold), meta


class Training:
    def __init__(self, rows, w):
        self.w = w
        self.rows = rows
        self.op = rows[0]["op"]
        self.offsets = offsets(self.op)
        self.blocks, self.observations, self.deltas, self.traces = [], [], [], []
        self.codes = [i % 99 for i in range(len(rows))]
        assert len(rows) == 300 and all(r["split"] == "train" for r in rows)

    def begin(self, x, idx, bounds):
        self.idx = idx
        self.bounds = bounds
        self.loc = idx[self.w]
        self.before = x[self.loc].float()
        self.start = len(self.traces)

    def observe(self, p, h, positions, scan):
        # Collect only after the preceding automatic commitment and actual reset.
        live = scan.stage.tolist()
        for j, (a, b) in enumerate(zip(self.bounds, self.bounds[1:])):
            if live[j] != self.w:
                continue
            prior = scan.events[j]
            lock = prior[0]["position"] if prior else -1
            age = p - prior[0]["pass_id"] if prior else p
            assert age >= 1 and (not prior or prior[0]["reset_messages"])
            loc = int(self.loc[j])
            other = int(self.idx[1 - self.w, j]) - a if len(self.idx) == 2 else -1
            self.blocks.append(
                (self.start + j, p, age, loc - a, other, lock, h[a:b].to(torch.bfloat16).clone())
            )
            if age == 2 + self.w:
                self.observations.append(
                    (self.start + j, torch.stack([torch.cat((h[loc - n], h[loc - 1])) for n in self.offsets]))
                )
        # No donor edits until the last training visit.

    def write(self, after, events, counts):
        assert counts["core"] == 96 and counts["inflight_coda"] == 0
        self.deltas.append(after[self.loc].float() - self.before)
        for j, e in enumerate(events):
            assert len(e) <= self.w and all(u["reset_messages"] for u in e)
            self.traces.append(
                dict(
                    id=self.rows[self.start + j]["id"],
                    prior=e,
                    layer_counts=counts,
                    code=self.codes[self.start + j],
                )
            )

    def finish(self):
        device = self.before.device
        ix = [i for i, x in self.observations]
        observations = torch.stack([x for i, x in self.observations], 1)
        vw, kw = [
            torch.tensor([self.rows[i][key][self.w] for i in ix], device=device) for key in ["vs", "ks"]
        ]
        readers = [ridge(x, onehot(y, WIDTH[self.op])) for x, y in zip(observations, (vw, kw))]
        gate, meta = fit_gate(self.blocks, self.w)
        classes = onehot(torch.tensor(self.codes, device=device), 99)
        book = classes.T @ torch.cat(self.deltas) / classes.sum(0)[:, None]
        chip = Chip(self.op, readers, book, gate).to(device).eval()
        assert all(torch.isfinite(t).all() for t in chip.buffers())
        a, b = torch.cartesian_prod(
            torch.arange(WIDTH[self.op], device=device), torch.arange(WIDTH[self.op], device=device)
        ).T
        output = torch.cat([chip.alu(v, k) for v, k in zip(a.split(128), b.split(128))])
        expected = torch.tensor(
            [operate(self.op, v, k) for v, k in zip(a.tolist(), b.tolist())], device=device
        )
        assert torch.equal(output, onehot(expected, 99))
        meta.update(
            grid=GRID[self.op],
            alu_verified=len(a),
            n=len(self.rows),
            wall=self.w + 1,
            reader_n=len(ix),
            trajectory="auto_w1_reset_live" if self.w else "unwritten_p1_to_p8",
            prior_writes=sum(bool(t["prior"]) and t["prior"][0]["hit"] for t in self.traces)
            if self.w
            else None,
            prior_firings=sum(bool(t["prior"]) for t in self.traces) if self.w else None,
        )
        name = self.rows[0]["suite"] + f".w{self.w + 1}"
        torch.save({k: v.cpu() for k, v in chip.state_dict().items()}, OUT / (name + ".pt"))
        save(
            name + ".fit.json",
            dict(meta=meta, training=self.traces, visits=[tuple(x[:-1]) for x in self.blocks]),
        )
        return chip, meta


def train(worker, rows, batches):
    chips = []
    for w in range(len(rows[0]["zs"])):
        trainer = Training(rows, w)
        for group in batches(rows):
            worker.run(group, "fit", chips, trainer)
        chip, meta = trainer.finish()
        print("fitted", rows[0]["suite"], meta, flush=True)
        chips.append(chip)
        del trainer
    return chips
