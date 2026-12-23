"""DGS 的單元測試，不需要資料，CPU 跑幾十秒。

    python test_dgs.py
"""
import math

import numpy as np
import torch

import dgs_model as dm
import filament_baseline as fb

torch.manual_seed(0)
ok = True


def check(name, cond, detail=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    ok &= bool(cond)


# ---- 1. 方向標籤
def t_of(points):
    t, m = dm.direction_map([[np.asarray(points, np.float32).ravel().tolist()]])
    return t[:, m].mean(1)

for name, pts, want in [("horizontal", [[400, 800], [1200, 800]], (1, 0)),
                        ("vertical", [[800, 400], [800, 1200]], (-1, 0)),
                        ("diagonal 45", [[400, 400], [1200, 1200]], (0, 1))]:
    got = t_of(pts)
    check(f"label {name}", np.allclose(got, want, atol=1e-3), f"t={got.round(3)}")
check("label head/tail symmetric", np.allclose(t_of([[400, 400], [1200, 1000]]), t_of([[1200, 1000], [400, 400]])))

# ---- 2. 資料增強
G = dm.G
yy, xx = np.mgrid[:G, :G]
spine = np.array([[100, 120], [180, 150], [260, 230], [300, 330]], np.float32) * dm.GRID   # 彎曲骨架（原解析度）
t, m = dm.direction_map([[spine.ravel().tolist()]])
d = np.concatenate([t, m[None], np.zeros((1, G, G))]).astype(np.float32)
for k in range(4):
    for flip in (False, True):
        X, Y = np.rot90(xx, k), np.rot90(yy, k)                  # 旋轉後每一格原本的座標
        if flip:
            X, Y = X[:, ::-1], Y[:, ::-1]
        new_pts = []
        for px, py in spine / dm.GRID:                           # 找出每個骨架點轉換後的位置
            r, c = np.argwhere((X == int(px)) & (Y == int(py)))[0]
            new_pts.append([c, r])
        t2, m2 = dm.direction_map([[(np.array(new_pts, np.float32) * dm.GRID).ravel().tolist()]])
        da = dm.augment_direction(d, k, flip)
        both = m2 & (da[2] > 0.5)
        err = np.abs(da[0:2][:, both] - t2[:, both]).max() if both.any() else 9
        check(f"augment rot{90 * k} flip={flip}", err < 1e-4 and both.sum() > 0.8 * m2.sum(), f"max err {err:.2e}")

# ---- 3. 切線
th = torch.rand(1000) * math.pi - math.pi / 2                    # θ ∈ (−90°, 90°)
dvec = torch.stack([torch.cos(2 * th), torch.sin(2 * th)], -1) * 0.8
e, c = dm.tangent_and_confidence(dvec)
ref = torch.stack([torch.cos(th), torch.sin(th)], -1)
same_line = (e * ref).sum(-1).abs()                             # 細絲沒有頭尾：e 與 ±切線都算對
check("tangent equals 1/2 atan2 (up to head/tail)", torch.allclose(same_line, torch.ones(1000), atol=1e-5)
      and torch.allclose(c[:, 0], torch.full((1000,), 0.8), atol=1e-5))
e0, _ = dm.tangent_and_confidence(torch.tensor([[1.0, 0.0]]))
check("horizontal tangent has no bias", float(e0[0, 1].abs()) < 1e-7, f"e={e0.tolist()}")

# ---- 4. 描線
H = W = 128
cy = cx = 64.0
Y, X = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
tang = torch.atan2(X - cx, -(Y - cy))                            # 圓的切線方向
circle = torch.stack([torch.cos(2 * tang), torch.sin(2 * tang)])[None]
P = dm.trace_paths(circle, K=16, h=1.0)                          # (1, 33, H, W, 2)
start = (64 + 30, 64)                                            # 圓心右邊 30 格出發，半徑 30
radii = torch.hypot(P[0, :, start[1], start[0], 0] - cx, P[0, :, start[1], start[0], 1] - cy)
check("trace follows a circle", (radii - 30).abs().max() < 1.5, f"radius {radii.min():.1f}-{radii.max():.1f}")

line = torch.zeros(1, 2, H, W)
line[0, 0, 60:68, :] = 1.0                                       # 水平細絲（t=(1,0)）
line[0, :, :, 50:60] = 0.0                                       # x=50–59：10 格斷口，信心 0
P = dm.trace_paths(line, K=32, h=1.0)                            # 從 x=40 出發，往前走 32 步
ys = P[0, :, 64, 40, 1]
xs = P[0, :, 64, 40, 0]
check("trace crosses a zero-confidence gap", float((ys - 64).abs().max()) < 1e-4 and float(xs.max()) >= 70,
      f"x reaches {float(xs.max()):.0f} (gap is 50-59), y stays {float(ys.min()):.1f}-{float(ys.max()):.1f}")

# ---- 5. 模型
x = torch.randn(2, 3, 256, 256)
y = (torch.rand(2, 1, 256, 256) > 0.9).float()
dt = torch.zeros(2, 4, 64, 64)
dt[:, 0] = 1; dt[:, 2, 30:34] = 1; dt[:, 3, :10] = 1
for path in dm.PATHS:
    net = dm.SpineLinkNet(pretrained=False, path=path, K=4)
    net.train()
    if path.startswith("oracle"):
        net.oracle = dt[:, :2]
    logits = net(x)
    loss, parts = dm.spinelink_loss(logits, y, net.last_dir, dt)
    loss.backward()
    g = sum(p.grad.abs().sum() for p in net.dir_head.parameters() if p.grad is not None)
    check(f"model {path}: forward/backward", logits.shape == (2, 1, 256, 256) and torch.isfinite(loss),
          f"loss {loss.item():.3f}, dir-head grad {float(g):.2e}")

net = dm.SpineLinkNet(pretrained=False, path="ours", K=4).eval()
base = fb.build_model(pretrained=False).eval()
base.load_state_dict(net.unet.state_dict())
with torch.no_grad():
    same = torch.allclose(net(x), base(x), atol=1e-5)
check("at init (W=0) SpineLink == U-Net", same)

# ---- 6. attn 彙整
torch.manual_seed(0)
m_mean = dm.DGS(16, mid=8, K=4, path="ours", pool="mean")
m_attn = dm.DGS(16, mid=8, K=4, path="ours", pool="attn")
m_attn.load_state_dict(m_mean.state_dict(), strict=False)            # 共用參數相同，只差 score 層
for m in (m_mean, m_attn):
    torch.nn.init.normal_(m.W.weight, std=0.1)                         # 讓 W 非 0，才看得出彙整的差別
m_attn.W.load_state_dict(m_mean.W.state_dict())
Fm = torch.randn(2, 16, 12, 12)
dfield = torch.zeros(2, 2, 12, 12); dfield[:, 0] = 1
c0 = torch.ones(2, 1, 12, 12)
with torch.no_grad():
    same = torch.allclose(m_mean(Fm, dfield, c0), m_attn(Fm, dfield, c0), atol=1e-5)
check("attn at init (score=0) == mean", same)
w = m_attn.last_weights
check("attn weights sum to 1 over the path", w is not None and torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5),
      f"shape {tuple(w.shape)}")
out = m_attn(Fm, dfield, c0).sum()
out.backward()
check("attn score layer receives gradient", m_attn.score.weight.grad is not None and float(m_attn.score.weight.grad.abs().sum()) > 0)
for path in ("ours", "fixed"):
    net = dm.SpineLinkNet(pretrained=False, path=path, K=4, pool="attn")
    logits = net(x)
    loss, _ = dm.spinelink_loss(logits, y, net.last_dir, dt)
    loss.backward()
    check(f"model {path}+attn: forward/backward", logits.shape == (2, 1, 256, 256) and torch.isfinite(loss))

print("ALL PASSED" if ok else "SOME TESTS FAILED")
raise SystemExit(0 if ok else 1)
