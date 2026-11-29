import torch
import math 
import torch.nn as nn 

class AttentionHead(nn.Module):

    def __init__(self, d_model, max_seq_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        # in and out set o d_model since this is a single head. 
        self.Q = torch.nn.Linear(d_model, d_model)
        self.K = torch.nn.Linear(d_model, d_model)
        self.V = torch.nn.Linear(d_model, d_model)

        mask = torch.triu(
            torch.ones((max_seq_len, max_seq_len), dtype=torch.bool),
            diagonal=1
        )
        self.register_buffer('mask', mask)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        q = self.Q(x)
        k = self.K(x)
        v = self.V(x)

        seq_len = x.shape[-2] #... x seq_len x dim_model
        qk = q @ k.transpose(-2, -1)
        qk_masked = qk.masked_fill(self.mask[:seq_len, :seq_len], -torch.inf)
        scores = torch.softmax(qk_masked / math.sqrt(self.d_model), dim=-1)
        # We use dropout here to prevent fixation on a single token.
        scores = self.dropout(scores)
        o = scores @ v
        return o



class MultiHeadAttention(nn.Module):
    '''
    Positional Embeddings
    MHA, scaled-dot product attention
    '''


    def __init__(
        self,
        d_model,
        d_head,
        heads=8,
        max_seq_len=512,
        dropout=0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.d_head = d_head
        self.heads = heads

        # Project all heads together.
        self.Q = nn.Linear(d_model, heads * d_head)
        self.K = nn.Linear(d_model, heads * d_head)
        self.V = nn.Linear(d_model, heads * d_head)

        mask = torch.triu(
            torch.ones((max_seq_len, max_seq_len), dtype=torch.bool),
            diagonal=1
        )
        self.register_buffer('mask', mask)

        # Combine head outputs.
        self.out_proj = nn.Linear(heads * d_head, d_model)
        self.attn_dropout = nn.Dropout(dropout)


    def forward(self, x):
        # x: (B, S, d_model)
        B, S, _ = x.shape

        if S > self.mask.size(0):
            raise ValueError("Sequence length exceeds max_seq_len")

        # (B, S, heads * d_head)
        q = self.Q(x)
        k = self.K(x)
        v = self.V(x)

        # (B, S, heads, d_head) -> (B, heads, S, d_head)
        q = q.view(B, S, self.heads, self.d_head).transpose(1, 2)
        k = k.view(B, S, self.heads, self.d_head).transpose(1, 2)
        v = v.view(B, S, self.heads, self.d_head).transpose(1, 2)

        # Attention logits: (B, heads, S, S)
        logits = (q @ k.transpose(-2, -1)) / (self.d_head ** 0.5)
        logits = logits.masked_fill(self.mask[:S,:S], float('-inf'))
        
        scores = torch.softmax(logits, dim=-1)
        scores = self.attn_dropout(scores) 

        # (B, heads, S, S) @ (B, heads, S, d_head) -> B, heads, S, d_head
        o = scores @ v 
        o = o.transpose(1, 2).reshape(B, S, -1) 

        o_proj = self.out_proj(o)
        return o_proj