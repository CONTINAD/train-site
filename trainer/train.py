# $TRAIN trainer: one model, trained from zero on a stream of real text, that never sees the same page twice.
# Resumable. Every checkpoint appends one row to log.jsonl: step, tokens, losses, a fixed-prompt sample,
# the sha256 of the weights, and the exact memo string the engine would post on Solana.
#
#   python train.py --minutes 60            # run for an hour, then save and stop
#   python train.py --minutes 60 --resume   # pick up where the last run stopped
#   python train.py --minutes 0 --resume    # run until stopped (python ctl.py stop, or create run/STOP)
#
# Extras added for the live site (the log row format is unchanged):
#   run/status.json   heartbeat every ~5 s: live step, train loss, speed, GPU numbers
#   run/STOP          create this file and the trainer checkpoints, saves weights and exits cleanly
#   --ingest URL      also POST each checkpoint row (and the heartbeat) to the site's /api/ingest, with INGEST_TOKEN
#   --ckpt PATH       where the resumable weights+optimizer file lives (keep it off a synced folder, it is ~600 MB)
#   --save-every N    write that file every N checkpoints (the weights hash is still computed at every checkpoint)
import argparse, hashlib, io, json, math, os, queue, subprocess, threading, time, urllib.request
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--minutes', type=float, default=60, help='<= 0 runs until stopped')
ap.add_argument('--resume', action='store_true')
ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run'))
ap.add_argument('--ckpt', default='', help='resumable checkpoint file (default: <out>/ckpt.pt)')
ap.add_argument('--every', type=int, default=300, help='steps between checkpoints')
ap.add_argument('--save-every', type=int, default=1, help='write the ckpt file every N checkpoints')
ap.add_argument('--batch', type=int, default=24)
ap.add_argument('--accum', type=int, default=2)
ap.add_argument('--pause-ms', type=float, default=0, help='sleep after each step so the desktop stays responsive')
ap.add_argument('--keep-weights', type=int, default=3, help='how many published weights files to keep')
ap.add_argument('--ingest', default='', help='site base URL; rows are POSTed to <url>/api/ingest with INGEST_TOKEN')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
CK = args.ckpt or os.path.join(args.out, 'ckpt.pt')
os.makedirs(os.path.dirname(os.path.abspath(CK)), exist_ok=True)
STOP = os.path.join(args.out, 'STOP')
PIDF = os.path.join(args.out, 'trainer.pid')
STATUS = os.path.join(args.out, 'status.json')
if os.path.exists(STOP): os.remove(STOP)
with open(PIDF, 'w') as f: f.write(str(os.getpid()))

CFG = dict(layers=8, heads=8, dim=512, block=512, vocab=50304, lr=6e-4, warmup=300, min_lr=6e-5, decay_tokens=2.0e9)
PROMPTS = ['The most important thing I learned today is', 'Once upon a time, there was a', 'The sun is hot because']
DATASET = ('HuggingFaceFW/fineweb-edu', 'sample-10BT')
dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('gpt2')
EOT = tok.eos_token_id

# ---------- ingest: optional push of rows and heartbeats to a hosted site ----------
INGEST_TOKEN = os.environ.get('INGEST_TOKEN', '').strip()
outbox = queue.Queue()
def _nonan(o):  # JSON has no NaN; the site's parser would refuse the whole batch
    if isinstance(o, float) and o != o: return None
    if isinstance(o, dict): return {k: _nonan(v) for k, v in o.items()}
    if isinstance(o, list): return [_nonan(v) for v in o]
    return o
def _post(path, body):
    req = urllib.request.Request(args.ingest.rstrip('/') + path, data=json.dumps(_nonan(body)).encode(), method='POST',
                                 headers={'content-type': 'application/json', 'authorization': 'Bearer ' + INGEST_TOKEN})
    with urllib.request.urlopen(req, timeout=20) as r: return r.status
def ingester():
    pending = []  # rows that failed to send are retried with the next one, in order
    while True:
        kind, body = outbox.get()
        try:
            if kind == 'row':
                pending.append(body)
                _post('/api/ingest', {'rows': pending[-50:]}); pending = []
            else:
                _post('/api/ingest/status', body)
        except Exception as e:
            print(f'ingest {kind} failed: {e}', flush=True)
if args.ingest:
    if not INGEST_TOKEN: print('warning: --ingest set but INGEST_TOKEN is empty, the site will refuse rows', flush=True)
    threading.Thread(target=ingester, daemon=True).start()

# ---------- GPU numbers for the heartbeat (nvidia-smi every 15 s, in its own thread) ----------
gpu = dict(name=torch.cuda.get_device_name(0))
def gpu_poll():
    fields = 'utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu'
    while True:
        try:
            o = subprocess.run(['nvidia-smi', f'--query-gpu={fields}', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout.strip().splitlines()[0]
            u, mu, mt, pw, tc = [x.strip() for x in o.split(',')]
            gpu.update(util=int(float(u)), mem_used_mb=int(float(mu)), mem_total_mb=int(float(mt)), power_w=round(float(pw)), temp_c=int(float(tc)))
        except Exception:
            pass
        gpu['proc_mem_mb'] = round(torch.cuda.memory_reserved() / 2**20)
        time.sleep(15)
threading.Thread(target=gpu_poll, daemon=True).start()

# ---------- data: a background thread streams documents and packs them into token blocks ----------
def stream(skip_docs):
    from datasets import load_dataset
    ds = load_dataset(*DATASET, split='train', streaming=True)
    if skip_docs: ds = ds.skip(skip_docs)
    return ds

# docs: total documents read across all epochs. epoch_start: the value of docs when the current epoch began.
state = dict(docs=0, epoch=1, epoch_start=0, new_epoch=None)
VAL_DOCS = 400  # the first 400 docs are held out for validation and never trained on, in every epoch
q = queue.Queue(maxsize=64)
def producer():
    buf, need = [], args.batch * (CFG['block'] + 1)
    while True:
        # position inside the dataset for this epoch: epoch 1 counts from doc 0, later epochs start after the val docs
        pos = state['docs'] if state['epoch'] == 1 else VAL_DOCS + state['docs'] - state['epoch_start']
        for ex in stream(pos):
            state['docs'] += 1
            buf.extend(tok(ex['text'])['input_ids'] + [EOT])
            while len(buf) >= need:
                x = torch.tensor(buf[:need]).view(args.batch, CFG['block'] + 1); buf = buf[need:]
                q.put(x)
        # the stream ran out: start the next pass over the same data instead of leaving the trainer waiting forever
        state['epoch'] += 1; state['epoch_start'] = state['docs']; state['new_epoch'] = state['epoch']
        print(f"dataset finished, starting epoch {state['epoch']}", flush=True)

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h; s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.fc, s.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(s, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in s.qkv(s.ln1(x)).split(C, 2))
        x = x + s.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C))
        return x + s.out(F.gelu(s.fc(s.ln2(x))))

class GPT(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.tok, s.pos = nn.Embedding(c['vocab'], c['dim']), nn.Embedding(c['block'], c['dim'])
        s.blocks = nn.ModuleList(Block(c['dim'], c['heads']) for _ in range(c['layers']))
        s.ln = nn.LayerNorm(c['dim']); s.head = nn.Linear(c['dim'], c['vocab'], bias=False)
        s.head.weight = s.tok.weight
        for n, p in s.named_parameters():
            if p.dim() == 2: nn.init.normal_(p, 0, .02 / (math.sqrt(2 * c['layers']) if n.endswith(('proj.weight', 'out.weight')) else 1))
    def forward(s, idx):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in s.blocks: x = b(x)
        return s.head(s.ln(x))

m = GPT(CFG).to(dev)
NPARAMS = sum(p.numel() for p in m.parameters())
decay = [p for p in m.parameters() if p.dim() >= 2]; nodecay = [p for p in m.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': .1}, {'params': nodecay, 'weight_decay': 0}], lr=CFG['lr'], betas=(.9, .95), fused=True)

step, tokens, wall = 0, 0, 0.0
legacy = os.path.join(args.out, 'ckpt.pt')
src = CK if os.path.exists(CK) else legacy  # first run with --ckpt elsewhere resumes from the old file in run/
if args.resume and os.path.exists(src):
    s = torch.load(src, map_location=dev)
    m.load_state_dict(s['model']); opt.load_state_dict(s['opt'])
    step, tokens, wall, state['docs'] = s['step'], s['tokens'], s['wall'], s['docs']
    state['epoch'], state['epoch_start'] = s.get('epoch', 1), s.get('epoch_start', 0)
    del s
    print(f'resumed at step {step}, {tokens/1e6:.0f}M tokens from {src}', flush=True)
    # say so in the log: where it resumed from, and how far the last process got (its last heartbeat)
    # clean: the last process wrote phase 'stopped' (ctl.py stop / STOP file), so nothing was lost
    crashed_at, clean = None, False
    try:
        with open(STATUS, encoding='utf-8') as f: last_st = json.load(f)
        crashed_at, clean = int(last_st.get('step')), last_st.get('phase') == 'stopped'
    except Exception: pass
    RESUME_ROW = dict(event='resume', from_step=step, crashed_at=crashed_at, clean=clean, ts=int(time.time()))
    with open(os.path.join(args.out, 'log.jsonl'), 'a', encoding='utf-8') as f: f.write(json.dumps(RESUME_ROW) + '\n')
else:
    RESUME_ROW = None
# while it loads the val set and skips the stream to where it was, say 'starting' every 5 s so the site
# doesn't read the quiet minutes as a stall. Stops at the first training step.
starting = dict(on=True)
def starting_beat():
    while starting['on']:
        st = dict(pid=os.getpid(), phase='starting', step=step, tokens=tokens, wall_s=round(wall), every=args.every,
                  next_ckpt_step=(step // args.every + 1) * args.every, started=int(time.time()), ts=int(time.time()))
        try:
            with open(STATUS + '.s.tmp', 'w', encoding='utf-8') as f: json.dump(st, f)
            if starting['on']: os.replace(STATUS + '.s.tmp', STATUS)
        except OSError: pass
        if args.ingest: outbox.put(('status', st))
        time.sleep(5)
threading.Thread(target=starting_beat, daemon=True).start()
# published weights: the exact hashed bytes, for the checkpoints that also save the resumable file.
# Outside OneDrive, next to the resumable checkpoint; only the newest --keep-weights files are kept.
WDIR = os.path.join(os.path.dirname(os.path.abspath(CK)), 'weights')
os.makedirs(WDIR, exist_ok=True)

# validation set: fixed, from held-out docs
from datasets import load_dataset
val = []
for i, ex in enumerate(load_dataset(*DATASET, split='train', streaming=True)):
    if i >= VAL_DOCS: break
    val.extend(tok(ex['text'])['input_ids'] + [EOT])
val = torch.tensor(val[: (len(val) // (CFG['block'] + 1)) * (CFG['block'] + 1)]).view(-1, CFG['block'] + 1)[:64]
if state['docs'] < VAL_DOCS: state['docs'] = VAL_DOCS
threading.Thread(target=producer, daemon=True).start()

def lr_at(t):
    if step < CFG['warmup']: return CFG['lr'] * (step + 1) / CFG['warmup']
    r = min(1, t / CFG['decay_tokens'])
    return CFG['min_lr'] + .5 * (CFG['lr'] - CFG['min_lr']) * (1 + math.cos(math.pi * r))

def fin(x):  # json has no NaN: a missing loss is written as null
    return None if x is None or not math.isfinite(x) else x

def save_ckpt():
    torch.save(dict(model=m.state_dict(), opt=opt.state_dict(), step=step, tokens=tokens, wall=wall, docs=state['docs'], epoch=state['epoch'], epoch_start=state['epoch_start'], cfg=CFG), CK + '.tmp')
    safe_replace(CK + '.tmp', CK, tries=50)

# keep the exact hashed bytes as a file; only the newest --keep-weights files stay
def write_weights(data, wh):
    fn = os.path.join(WDIR, f'step-{step:07d}-{wh[:12]}.pt')
    with open(fn + '.tmp', 'wb') as f: f.write(data)
    safe_replace(fn + '.tmp', fn, tries=50)
    for old in sorted(x for x in os.listdir(WDIR) if x.endswith('.pt'))[:-max(1, args.keep_weights)]:
        try: os.remove(os.path.join(WDIR, old))
        except OSError: pass

last_ck = dict(step=None, wh=None, saved=False)
n_ckpt = 0
@torch.no_grad()
def checkpoint(save):
    global n_ckpt
    m.eval()
    with torch.autocast(dev, dtype=torch.bfloat16):
        vl = sum(F.cross_entropy(m(v[:, :-1].to(dev)).float().view(-1, CFG['vocab']), v[:, 1:].to(dev).reshape(-1)).item()
                 for v in val.split(16)) / math.ceil(len(val) / 16)
        samples = []
        for p in PROMPTS:
            g = torch.Generator(device=dev).manual_seed(7)  # fixed seed: only the model changes between checkpoints
            idx = torch.tensor([tok(p)['input_ids']], device=dev)
            for _ in range(48):
                pr = F.softmax(m(idx[:, -CFG['block']:])[0, -1].float() / .8, -1)
                pr[50257:] = 0
                idx = torch.cat([idx, torch.multinomial(pr / pr.sum(), 1, generator=g)[None]], 1)
            samples.append(tok.decode(idx[0].tolist()))
    m.train()
    buf = io.BytesIO(); torch.save(m.state_dict(), buf)
    wh = hashlib.sha256(buf.getvalue()).hexdigest()
    if save:
        save_ckpt(); write_weights(buf.getvalue(), wh)
    last_ck.update(step=step, wh=wh, saved=bool(save))
    del buf
    row = dict(step=step, tokens=tokens, val_loss=round(vl, 4), train_loss=fin(round(last_loss, 4)), wall_s=round(wall),
               params=NPARAMS, docs_seen=state['docs'], weights_sha256=wh, samples=samples, ts=int(time.time()), published=bool(save), epoch=state['epoch'])
    # what the engine posts on-chain (Solana memo, <= 566 bytes): enough to verify the weights file later
    row['memo'] = f"TRAIN ckpt {step} tok {tokens} val {vl:.4f} sha256 {wh}"
    with open(os.path.join(args.out, 'log.jsonl'), 'a', encoding='utf-8') as f: f.write(json.dumps(row) + '\n')
    if args.ingest: outbox.put(('row', row))
    n_ckpt += 1
    print(f"ckpt {step} | {tokens/1e6:.1f}M tok | val {vl:.3f} | saved {save} | {samples[0][:90]!r}", flush=True)

# Windows refuses os.replace while another process (the site server, OneDrive) has the target open.
# Retry briefly; if it still fails, keep the old file and carry on instead of crashing the run.
def safe_replace(src, dst, tries=10, wait=0.2):
    for i in range(tries):
        try:
            os.replace(src, dst); return True
        except PermissionError:
            time.sleep(wait)
    print(f'skip replace {os.path.basename(dst)}: file busy', flush=True)
    return False

# ---------- heartbeat ----------
speed = dict(sps=None)  # steps per second, smoothed
t_start = time.time()
def heartbeat(phase):
    nxt = (step // args.every + 1) * args.every
    eta = (nxt - step) / speed['sps'] if speed['sps'] else None
    st = dict(pid=os.getpid(), phase=phase, step=step, tokens=tokens, train_loss=fin(round(last_loss, 4)), wall_s=round(wall),
              params=NPARAMS, every=args.every, next_ckpt_step=nxt, eta_s=None if eta is None else round(eta),
              steps_per_s=None if not speed['sps'] else round(speed['sps'], 3),
              tok_per_s=None if not speed['sps'] else round(speed['sps'] * args.batch * args.accum * CFG['block']),
              batch=args.batch, accum=args.accum, block=CFG['block'], epoch=state['epoch'], gpu=dict(gpu), started=int(t_start), ts=int(time.time()))
    with open(STATUS + '.tmp', 'w', encoding='utf-8') as f: json.dump(st, f)
    safe_replace(STATUS + '.tmp', STATUS)
    if args.ingest: outbox.put(('status', st))

print(f'params {NPARAMS/1e6:.1f}M on {torch.cuda.get_device_name(0)}', flush=True)
last_loss = float('nan')
t_end = time.time() + args.minutes * 60 if args.minutes > 0 else float('inf')
t0, t_hb = time.time(), 0.
heartbeat('starting')
if args.ingest and RESUME_ROW: outbox.put(('row', RESUME_ROW))
if step == 0: checkpoint(True)
while time.time() < t_end and not os.path.exists(STOP):
    ts = time.time()
    for g in opt.param_groups: g['lr'] = lr_at(tokens)
    opt.zero_grad(set_to_none=True); tot = 0.
    for _ in range(args.accum):
        x = q.get().to(dev, non_blocking=True)
        with torch.autocast(dev, dtype=torch.bfloat16):
            loss = F.cross_entropy(m(x[:, :-1]).float().view(-1, CFG['vocab']), x[:, 1:].reshape(-1)) / args.accum
        loss.backward(); tot += loss.item()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    step += 1; tokens += args.batch * args.accum * CFG['block']; dt = time.time() - ts; wall += dt; last_loss = tot
    starting['on'] = False
    speed['sps'] = 1 / dt if speed['sps'] is None else .95 * speed['sps'] + .05 / dt
    if step % args.every == 0: checkpoint((n_ckpt + 1) % max(1, args.save_every) == 0)
    if state['new_epoch']:
        ev = dict(event='epoch', n=state['new_epoch'], step=step, ts=int(time.time())); state['new_epoch'] = None
        with open(os.path.join(args.out, 'log.jsonl'), 'a', encoding='utf-8') as f: f.write(json.dumps(ev) + '\n')
        if args.ingest: outbox.put(('row', ev))
    if time.time() - t_hb > 5: heartbeat('training'); t_hb = time.time()
    if args.pause_ms > 0: time.sleep(args.pause_ms / 1000)
# on the way out: log a final row unless we just logged this step, and always save the resumable file
if step % args.every != 0: checkpoint(True)
else:
    save_ckpt()
    # stopped right on a checkpoint that was hashed but not kept: keep it now, but only if the bytes still hash the same
    if last_ck['step'] == step and not last_ck['saved']:
        buf = io.BytesIO(); torch.save(m.state_dict(), buf)
        if hashlib.sha256(buf.getvalue()).hexdigest() == last_ck['wh']: write_weights(buf.getvalue(), last_ck['wh'])
        del buf
heartbeat('stopped')
if os.path.exists(STOP): os.remove(STOP)
if os.path.exists(PIDF): os.remove(PIDF)
print(f'stopped after {(time.time()-t0)/60:.1f} min', flush=True)
time.sleep(2 if args.ingest else 0)  # let the last heartbeat post
os._exit(0)
