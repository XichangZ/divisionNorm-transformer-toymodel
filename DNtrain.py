import argparse, os, random, shutil, time, torch
import torch.nn.functional as F
import tokenizer
from DNmodel import nanoModel, SignedDivNorm
from ckptio import save_ckpt

EXPS = {
    'base':    dict(dn_pos='none', hidden_size=1560, rank=0),
    'dn_r0':   dict(dn_pos='out',  hidden_size=1536, rank=0),
    'dn_r1':   dict(dn_pos='out',  hidden_size=1536, rank=1),
    'dn_r16':  dict(dn_pos='out',  hidden_size=1536, rank=16),
    'pure_dn': dict(dn_pos='mid',  hidden_size=1464, rank=16),
}

SEED  = 547338
EXP   = 'dn_r1'
STEPS = 7001

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=SEED)
parser.add_argument('--exp', type=str, default=EXP, choices=list(EXPS.keys()))
parser.add_argument('--steps', type=int, default=STEPS)
parser.add_argument('--append-log', type=str, default='')
parser.add_argument('--no-save', action='store_true')
args = parser.parse_args()

SEED  = args.seed
EXP   = args.exp
STEPS = args.steps
EXP_CFG = EXPS[EXP]
RANK  = EXP_CFG['rank']
DN_POS = EXP_CFG['dn_pos']

LOG_LINES = []


def log(msg):
    print(msg, flush=True)
    LOG_LINES.append(msg)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


HERE = os.path.dirname(os.path.abspath(__file__))

#处理数据集
texts = open(os.path.join(HERE, 'shakespeare_complete_pg100.txt'), encoding='utf-8').read()
cache = os.path.join(HERE, 'tokens_3000.pt')
if os.path.exists(cache):
    data = torch.load(cache)
    print('loaded')
else:
    data = torch.tensor(tokenizer.tokenizerEncoding(texts), dtype=torch.long)
    torch.save(data, cache)
    print('tokenized')
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

#超参数
block_size = 256
batch_size = 64
n_embd = 384
hidden_size = EXP_CFG['hidden_size']
num_heads = 8
n_layer = 6
dropout = 0.3
max_steps, aver_interval = STEPS, 500
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device, flush=True)

config = dict(vocab_size=tokenizer.LENTH, n_embd=n_embd, n_layer=n_layer,
              num_heads=num_heads, block_size=block_size, dropout=dropout,
              hidden_size=hidden_size, rank=RANK, dn_pos=DN_POS)

set_seed(SEED)
model = nanoModel(**config).to(device)

RUN = f's{SEED}_{EXP}'
log(f'run: {RUN}  rank={RANK}  参数 {sum(p.numel() for p in model.parameters()):,}  '
    f'步数 {max_steps}  (dn_pos={DN_POS}, hidden={hidden_size})')

# 训练数据顺序：独立随机源，保证 A0/A2 的 batch 序列一致
train_gen = torch.Generator().manual_seed(SEED * 1000 + 1)


def get_batch(split, gen):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,), generator=gen)
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y


# 评估批：一次生成、固定复用，val 不再有抽样噪声
def make_eval(split, k=50):
    g = torch.Generator().manual_seed(SEED * 1000 + (2 if split == 'train' else 3))
    return [(x.to(device), y.to(device)) for x, y in (get_batch(split, g) for _ in range(k))]


EVAL = {s: make_eval(s) for s in ('train', 'val')}

KERNEL_REF = {}
for name, m in model.named_modules():
    if isinstance(m, SignedDivNorm):
        KERNEL_REF[name] = m.conv.weight.detach().cpu().clone()


beta_params = [p for n_, p in model.named_parameters() if p.requires_grad and n_.endswith('beta')]
other_params = [p for n_, p in model.named_parameters() if p.requires_grad and not n_.endswith('beta')]
optimizer = torch.optim.AdamW([
    {'params': other_params, 'lr': 3e-4, 'weight_decay': 0.1},
    {'params': beta_params, 'lr': 3e-3, 'weight_decay': 0.0},
], betas=(0.9, 0.99),fused=True)

best_val = float('inf')


@torch.no_grad()
def estimate_loss():
    model.eval()
    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        out = {s: torch.stack([model(x, y)[1] for x, y in EVAL[s]]).mean() for s in ('train', 'val')}
    model.train()
    return out


@torch.no_grad()
def report_divnorm(model, step):
    rows = []
    for name, m in model.named_modules():
        if not isinstance(m, SignedDivNorm):
            continue
        w = m.conv.weight.detach().cpu()
        w0 = KERNEL_REF[name]
        per_ch, per_ch0 = w.mean(dim=(1, 2)), w0.mean(dim=(1, 2))
        rows.append((name,
                     (per_ch > 0).float().mean().item(),
                     ((per_ch > 0) != (per_ch0 > 0)).float().mean().item(),
                     (w - w0).norm().item() / (w0.norm().item() + 1e-8),
                     m.beta.mean().item()))
    if not rows:
        return
    n_ = len(rows)
    avg = lambda i: sum(r[i] for r in rows) / n_
    log(f'  [核] 正核 {avg(1):6.1%} | 翻转 {avg(2):6.1%} | 漂移 {avg(3):.3f} | β {avg(4):+.3f}')


BASE_LRS = [3e-4, 3e-3]
CKPT = os.path.join(HERE, f'ckpt_{RUN}.pt')

time0 = None
for step in range(max_steps):
    if step == 10:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        time0 = time.perf_counter()
    if step == max_steps - 1 and time0 is not None:
        torch.cuda.synchronize()
        log(f'{(time.perf_counter() - time0) / (step - 10) * 1000}')
        log(f'{torch.cuda.max_memory_allocated() / 1024**2}')
    if step <= 0.5*max_steps:
        cur = 3e-4
    elif step <= 0.7*max_steps:
        cur = 3e-5
    else:
        cur = 3e-6 
    for pg, base in zip(optimizer.param_groups, BASE_LRS):
        pg['lr'] = cur * (base / BASE_LRS[0])

    xb, yb = get_batch('train', train_gen)
    xb, yb = xb.to(device), yb.to(device)
    with torch.amp.autocast(device_type='cuda',dtype=torch.bfloat16):
        _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % aver_interval == 0:
        losses = estimate_loss()
        log(f'[{RUN}] step{step}: train {losses["train"]:.4f} | val {losses["val"]:.4f}')
        report_divnorm(model, step)
        v = losses['val'].item()
        if v < best_val:
            best_val = v
            if not args.no_save:
                save_ckpt(CKPT, model, config, step, v)

if not args.no_save:
    shutil.copyfile(CKPT, os.path.join(HERE, 'ckpt.pt'))   # sample.py 照旧能用
log(f'训练完成 [{RUN}] best val = {best_val:.4f}')

if args.append_log:
    log_path = args.append_log if os.path.isabs(args.append_log) else os.path.join(HERE, args.append_log)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    need_sep = os.path.exists(log_path) and os.path.getsize(log_path) > 0
    with open(log_path, 'a', encoding='utf-8') as f:
        if need_sep:
            f.write('\n\n')
        f.write('\n'.join(LOG_LINES) + '\n')
