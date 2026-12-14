# MDMTRec 公共协议

## 常用协议与身份

现代 M3oE fixed1 矩阵多用自然原行序 80/10/10、train-only 预处理、3 域×2 任务、保留自然尾批、50 epoch、batch 40960、FP32。ML 任务为 rating>3/rating>4，KR 为 click/long_view；KR 的 d0/d1/d2 对应原 tab 0/1/4，训练人数 172782/1743898/89452。ML 训练人数为 155949/318599/325619。常用单 coupled Adam lr=.01、betas(.9,.999)、eps=1e−8、ML/KR 的 WD 分别为 1e−4/1e−5。固定 EMA ρ 分别 .9828205985452511/.995，从初始化开始，每次有效 Adam 更新后更新；online 和 EMA 分开按验证六格 Macro AUC 的最早最高点选取。具体版本以对应记录为准，早期人工人口、V-LL、四 seed、开发种子和历史暴露 Test 均独立标记。分别记录域规模与困难度；相关历史假设按当时的证据解读。

