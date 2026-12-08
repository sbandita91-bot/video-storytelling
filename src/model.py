import torch
import torch.nn as nn


class Captioner(nn.Module):
    """BiLSTM encoder over frame features + attention LSTM decoder."""

    def __init__(self, vocab_size, feat_dim=2048, hid=512, emb=300, drop=0.5):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(feat_dim, hid), nn.ReLU(), nn.Dropout(drop))
        self.enc = nn.LSTM(hid, hid // 2, batch_first=True, bidirectional=True)
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.attn_enc = nn.Linear(hid, hid)
        self.attn_dec = nn.Linear(hid, hid)
        self.attn_v = nn.Linear(hid, 1)
        self.cell = nn.LSTMCell(emb + hid, hid)
        self.init_h = nn.Linear(hid, hid)
        self.init_c = nn.Linear(hid, hid)
        self.drop = nn.Dropout(drop)
        self.out = nn.Linear(hid, vocab_size)

    def encode(self, feats):                      # feats: B,T,2048
        enc, _ = self.enc(self.proj(feats))       # B,T,hid
        return enc

    def init_state(self, enc):
        m = enc.mean(1)
        return torch.tanh(self.init_h(m)), torch.tanh(self.init_c(m))

    def attend(self, enc, h):
        e = self.attn_v(torch.tanh(self.attn_enc(enc) + self.attn_dec(h).unsqueeze(1))).squeeze(-1)
        a = torch.softmax(e, dim=1)               # which frames matter for this word
        return (a.unsqueeze(-1) * enc).sum(1)

    def step(self, word, h, c, enc):
        ctx = self.attend(enc, h)
        h, c = self.cell(torch.cat([self.embed(word), ctx], 1), (h, c))
        return self.out(self.drop(h)), h, c

    def forward(self, feats, caps):               # caps: B,L (starts with <start>)
        enc = self.encode(feats)
        h, c = self.init_state(enc)
        logits = []
        for t in range(caps.size(1) - 1):         # teacher forcing
            lo, h, c = self.step(caps[:, t], h, c, enc)
            logits.append(lo)
        return torch.stack(logits, 1)             # B,L-1,V

    @torch.no_grad()
    def beam_search(self, feats, beam=3, max_len=20):
        """feats: 1,T,2048. Returns a list of word ids (beam=1 is greedy)."""
        enc = self.encode(feats)
        h, c = self.init_state(enc)
        beams, done = [(0.0, [1], h, c)], []      # 1 = <start>, 2 = <end>
        for _ in range(max_len):
            cand = []
            for score, seq, h, c in beams:
                lo, h2, c2 = self.step(torch.tensor([seq[-1]], device=feats.device), h, c, enc)
                lp = torch.log_softmax(lo, -1)[0]
                lp[3] = -1e9                      # never output <unk>
                top = lp.topk(beam)
                for v, i in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((score + v, seq + [i], h2, c2))
            cand.sort(key=lambda x: x[0], reverse=True)
            beams = []
            for s, seq, h2, c2 in cand[:beam]:
                if seq[-1] == 2:
                    done.append((s / len(seq), seq))
                else:
                    beams.append((s, seq, h2, c2))
            if not beams:
                break
        if not done:
            done = [(s / len(seq), seq) for s, seq, _, _ in beams]
        best = max(done, key=lambda x: x[0])[1]
        return [i for i in best if i > 3]