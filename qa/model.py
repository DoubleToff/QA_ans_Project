"""Нейросети-ридеры недель 4–6.

Все модели решают одну задачу: для каждого слова текста выдают две оценки —
«ответ начинается здесь» и «ответ заканчивается здесь». Различаются тем, КАК они это считают.

  drqa (неделя 4)  — BiLSTM + внимание, слова кодируются обучаемыми эмбеддингами.
  drqa (неделя 5)  — та же схема, но слова кодируются предобученными векторами Navec
                      + символьной CNN, признаки дополнены совпадением по лемме.
  bidaf (неделя 6) — двунаправленное внимание (текст→вопрос и вопрос→текст) + слой моделирования.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import NAVEC_DIM

NEG = -1e9


# ---------------------------------------------------------------- кодирование слов
class CharCNN(nn.Module):
    """Неделя 5. Слово → вектор по его буквам: свёртка по 3 символа + максимум.
    Нужна для слов, которых нет ни в словаре, ни в Navec: чисел («1991»), имён, терминов."""

    def __init__(self, n_chars, char_dim=24, out_dim=48, kernel=3):
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, out_dim, kernel, padding=1)

    def forward(self, chars):                           # (B, L, W)
        B, L, W = chars.shape
        x = self.emb(chars.view(B * L, W)).transpose(1, 2)   # (B*L, C, W)
        x = F.relu(self.conv(x))
        x = x.masked_fill((chars.view(B * L, 1, W) == 0), 0.0)
        return x.max(-1).values.view(B, L, -1)


class WordEncoder(nn.Module):
    """Собирает вектор слова из включённых частей: [обучаемый эмбеддинг ; Navec ; char-CNN]."""

    def __init__(self, vocab_size, word_dim=64, use_navec=False, n_chars=0,
                 char_out=48, dropout=0.3):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, word_dim, padding_idx=0) if word_dim > 0 else None
        self.use_navec = use_navec
        self.char_cnn = CharCNN(n_chars, out_dim=char_out) if n_chars > 0 else None
        self.out_dim = (word_dim if word_dim > 0 else 0) + (NAVEC_DIM if use_navec else 0) + \
                       (char_out if n_chars > 0 else 0)
        self.drop = nn.Dropout(dropout)

    def forward(self, batch, side):                    # side: "c" или "q"
        parts = []
        if self.word_emb is not None:
            parts.append(self.word_emb(batch[f"{side}_ids"]))
        if self.use_navec:
            parts.append(batch[f"{side}_vec"])          # Navec не обучается — он уже обучен
        if self.char_cnn is not None:
            parts.append(self.char_cnn(batch[f"{side}_chars"]))
        return self.drop(torch.cat(parts, dim=-1))


# ---------------------------------------------------------------- общие блоки
class AlignedAttention(nn.Module):
    """Для каждого слова текста — взвешенная сумма слов вопроса, на которые оно похоже."""

    def __init__(self, dim, proj_dim=128):
        super().__init__()
        self.proj = nn.Linear(dim, proj_dim)

    def forward(self, c_emb, q_emb, q_mask):
        c = F.relu(self.proj(c_emb))
        q = F.relu(self.proj(q_emb))
        scores = (c @ q.transpose(1, 2)).masked_fill(~q_mask.unsqueeze(1), NEG)
        return F.softmax(scores, dim=-1) @ q_emb


def decode_spans(start_logits, end_logits, max_len=15):
    """Лучший отрезок (start, end, вероятность) для каждого примера: максимум p_start·p_end, end−start < max_len."""
    ps, pe = F.softmax(start_logits, -1), F.softmax(end_logits, -1)
    scores = ps.unsqueeze(2) * pe.unsqueeze(1)
    L = scores.size(1)
    allowed = torch.triu(torch.ones(L, L, dtype=torch.bool, device=scores.device))
    allowed &= ~torch.triu(allowed, diagonal=max_len)
    flat = scores.masked_fill(~allowed, 0.0).view(scores.size(0), -1)
    best, idx = flat.max(-1)
    return [(int(i // L), int(i % L), float(b)) for i, b in zip(idx, best)]


# ---------------------------------------------------------------- DrQA (недели 4–5)
class DrQAReader(nn.Module):
    def __init__(self, vocab_size, n_chars=0, word_dim=64, use_navec=False, n_feats=3,
                 hidden=64, dropout=0.5, max_answer_len=15):
        super().__init__()
        self.config = dict(arch="drqa", vocab_size=vocab_size, n_chars=n_chars, word_dim=word_dim,
                           use_navec=use_navec, n_feats=n_feats, hidden=hidden, dropout=dropout,
                           max_answer_len=max_answer_len)
        self.max_answer_len = max_answer_len
        self.enc = WordEncoder(vocab_size, word_dim, use_navec, n_chars, dropout=dropout)
        D = self.enc.out_dim
        self.align = AlignedAttention(D)
        self.c_rnn = nn.LSTM(2 * D + n_feats, hidden, batch_first=True, bidirectional=True)
        self.q_rnn = nn.LSTM(D, hidden, batch_first=True, bidirectional=True)
        self.q_attn = nn.Linear(2 * hidden, 1)
        self.start = nn.Linear(2 * hidden, 2 * hidden, bias=False)
        self.end = nn.Linear(2 * hidden, 2 * hidden, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, b):
        c_mask, q_mask = b["c_ids"] != 0, b["q_ids"] != 0
        c_emb, q_emb = self.enc(b, "c"), self.enc(b, "q")
        aligned = self.align(c_emb, q_emb, q_mask)
        c_h, _ = self.c_rnn(torch.cat([c_emb, aligned, b["c_feats"]], dim=-1))
        c_h = self.drop(c_h)
        q_h, _ = self.q_rnn(q_emb)
        w = self.q_attn(q_h).squeeze(-1).masked_fill(~q_mask, NEG)
        q_vec = (F.softmax(w, -1).unsqueeze(-1) * q_h).sum(1)
        s = (self.start(c_h) * q_vec.unsqueeze(1)).sum(-1).masked_fill(~c_mask, NEG)
        e = (self.end(c_h) * q_vec.unsqueeze(1)).sum(-1).masked_fill(~c_mask, NEG)
        return s, e

    def decode(self, s, e):
        return decode_spans(s, e, self.max_answer_len)


# ---------------------------------------------------------------- BiDAF (неделя 6)
class BiDAF(nn.Module):
    """Bidirectional Attention Flow (Seo et al., 2017), уменьшенная версия.

    1. Кодирование слов (Navec + char-CNN) и BiLSTM-контекст для текста и вопроса.
    2. Матрица похожести S[i, j] = w·[c_i ; q_j ; c_i∘q_j] — каждое слово текста с каждым словом вопроса.
    3. Внимание текст→вопрос (C2Q): какие слова вопроса важны для слова текста.
       Внимание вопрос→текст (Q2C): какие слова текста важнее всего для вопроса в целом.
    4. G = [c ; c2q ; c∘c2q ; c∘q2c] (+ признаки совпадения) → слой моделирования (BiLSTM).
    5. Начало ответа считается по [G ; M], конец — по [G ; M2], где M2 — ещё один BiLSTM поверх M,
       так что конец «знает», где модель поставила начало.
    """

    def __init__(self, vocab_size, n_chars=0, word_dim=0, use_navec=True, n_feats=4,
                 hidden=64, dropout=0.4, max_answer_len=15):
        super().__init__()
        self.config = dict(arch="bidaf", vocab_size=vocab_size, n_chars=n_chars, word_dim=word_dim,
                           use_navec=use_navec, n_feats=n_feats, hidden=hidden, dropout=dropout,
                           max_answer_len=max_answer_len)
        self.max_answer_len = max_answer_len
        H = hidden
        self.enc = WordEncoder(vocab_size, word_dim, use_navec, n_chars, dropout=dropout)
        D = self.enc.out_dim
        self.ctx_rnn = nn.LSTM(D, H, batch_first=True, bidirectional=True)       # общий для текста и вопроса
        self.sim = nn.Linear(6 * H, 1, bias=False)
        self.model_rnn = nn.LSTM(8 * H + n_feats, H, num_layers=2, batch_first=True,
                                 bidirectional=True, dropout=dropout)
        self.end_rnn = nn.LSTM(2 * H, H, batch_first=True, bidirectional=True)
        self.p_start = nn.Linear(10 * H + n_feats, 1)
        self.p_end = nn.Linear(10 * H + n_feats, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, b):
        c_mask, q_mask = b["c_ids"] != 0, b["q_ids"] != 0
        c, _ = self.ctx_rnn(self.enc(b, "c"))           # (B, Lc, 2H)
        q, _ = self.ctx_rnn(self.enc(b, "q"))           # (B, Lq, 2H)
        c, q = self.drop(c), self.drop(q)
        Lc, Lq = c.size(1), q.size(1)

        # 2. Матрица похожести (B, Lc, Lq)
        ce = c.unsqueeze(2).expand(-1, -1, Lq, -1)
        qe = q.unsqueeze(1).expand(-1, Lc, -1, -1)
        S = self.sim(torch.cat([ce, qe, ce * qe], dim=-1)).squeeze(-1)

        # 3. C2Q и Q2C
        a = F.softmax(S.masked_fill(~q_mask.unsqueeze(1), NEG), dim=-1)
        c2q = a @ q                                                   # (B, Lc, 2H)
        bw = F.softmax(S.max(-1).values.masked_fill(~c_mask, NEG), dim=-1)  # (B, Lc)
        q2c = (bw.unsqueeze(-1) * c).sum(1, keepdim=True).expand(-1, Lc, -1)

        # 4. Слой моделирования
        G = torch.cat([c, c2q, c * c2q, c * q2c, b["c_feats"]], dim=-1)
        M, _ = self.model_rnn(G)
        M = self.drop(M)
        M2, _ = self.end_rnn(M)
        M2 = self.drop(M2)

        # 5. Начало и конец
        s = self.p_start(torch.cat([G, M], -1)).squeeze(-1).masked_fill(~c_mask, NEG)
        e = self.p_end(torch.cat([G, M2], -1)).squeeze(-1).masked_fill(~c_mask, NEG)
        return s, e

    def decode(self, s, e):
        return decode_spans(s, e, self.max_answer_len)


def build_model(config):
    cfg = dict(config)
    arch = cfg.pop("arch")
    return {"drqa": DrQAReader, "bidaf": BiDAF}[arch](**cfg)
