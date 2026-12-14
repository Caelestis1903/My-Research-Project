# 02 / 03 无损迁移核对

原始快照：d8bfd6f6b841051d4badda5a2e4a89c73da6a818。原 02 blob 372be3363d89ceb2f31b09563edccc2311e1a763；原 03 blob fe1497b485a39f335794ba39f7dd9e619e298ac6。原始文本可通过固定提交恢复：[02](https://github.com/Caelestis1903/My-Research-Project/blob/d8bfd6f6b841051d4badda5a2e4a89c73da6a818/mdmt_research_context/02_AI_EXPERIMENT_DETAILS.md) · [03](https://github.com/Caelestis1903/My-Research-Project/blob/d8bfd6f6b841051d4badda5a2e4a89c73da6a818/mdmt_research_context/03_EXPERIMENT_RESULTS.md)。04 不读取、不改动。无重新裁定、无实验结果生成。

## 迁移校验

- 02/03 原始字符数：376044 / 189471；按原文字符区间完整无重叠分区，逐文件重组与原文完全一致。
- 重复来源 URL 119 个，引用替换 558 次；链接目标可逐项反解为原文。移动后的相对路径与内部章节链接重定位。历史分支/commit 保持原始身份。
- C05 同一原文段落折叠 14 次，段落级反解与变换前正文完全一致；不同中间段落全部保留。
- 02 索引中的 85 个实验 ID 均有详情映射；03 仅对原文确有内联结果的 30 个实验生成数表文件。无内联结果的记录保留来源索引，不构造数据。
- 03 原始来源目录保留所有行，添加 R 编号；去掉编号后与链接重定位前后的原表对应。02/03 原始语义正文无删减（仅去重与路径重定位）。
- 本文件用于一次性迁移审计，不是默认上下文；未来追加实验无需改写历史分区清单。

## 原文区间到新路径

行号为原文件 1-based，终点含该区间最后一个字符所在行；复制的表头、导航、别名锚点不属于新实验结果。

路径缩写：`D/` = `02_AI_EXPERIMENT_DETAILS/`；`R/` = `03_EXPERIMENT_RESULTS/`；`H/` = `historical_evidence/`；`S/` = `shared/`。其余为当前目录文件名。

| 原文件 | 原行范围 | 新路径 |
| --- | --- | --- |
| 02 | 1–4 | 02_AI_EXPERIMENT_DETAILS.md |
| 02 | 5–8 | S/PROTOCOLS.md |
| 02 | 9–13 | D/EXP001.md |
| 02 | 14–14 | D/EXP002.md |
| 02 | 15–15 | D/EXP003.md |
| 02 | 16–16 | D/EXP004.md |
| 02 | 17–17 | D/EXP005.md |
| 02 | 18–18 | D/EXP006.md |
| 02 | 19–19 | D/EXP007.md |
| 02 | 20–20 | D/EXP008.md |
| 02 | 21–21 | D/EXP009.md |
| 02 | 22–22 | D/EXP010.md |
| 02 | 23–23 | D/EXP011.md |
| 02 | 24–24 | D/EXP012.md |
| 02 | 25–25 | D/EXP013.md |
| 02 | 26–26 | D/EXP014.md |
| 02 | 27–27 | D/EXP015.md |
| 02 | 28–28 | D/EXP016.md |
| 02 | 29–29 | D/EXP017.md |
| 02 | 30–30 | D/EXP018.md |
| 02 | 31–32 | D/EXP019.md |
| 02 | 33–37 | D/EXP020.md |
| 02 | 38–38 | D/EXP021.md |
| 02 | 39–39 | D/EXP022.md |
| 02 | 40–40 | D/EXP023.md |
| 02 | 41–41 | D/EXP024.md |
| 02 | 42–42 | D/EXP025.md |
| 02 | 43–43 | D/EXP026.md |
| 02 | 44–44 | D/EXP027.md |
| 02 | 45–45 | D/EXP028.md |
| 02 | 46–46 | D/EXP029.md |
| 02 | 47–47 | D/EXP030.md |
| 02 | 48–48 | D/EXP031.md |
| 02 | 49–50 | D/EXP032.md |
| 02 | 51–55 | D/EXP033.md |
| 02 | 56–56 | D/EXP034.md |
| 02 | 57–57 | D/EXP035.md |
| 02 | 58–58 | D/EXP036.md |
| 02 | 59–59 | D/EXP037.md |
| 02 | 60–60 | D/EXP038.md |
| 02 | 61–61 | D/EXP039.md |
| 02 | 62–62 | D/EXP040.md |
| 02 | 63–63 | D/EXP041.md |
| 02 | 64–65 | D/EXP042.md |
| 02 | 66–70 | D/EXP043.md |
| 02 | 71–71 | D/EXP044.md |
| 02 | 72–72 | D/EXP045.md |
| 02 | 73–73 | D/EXP046.md |
| 02 | 74–74 | D/EXP047.md |
| 02 | 75–75 | D/EXP048.md |
| 02 | 76–76 | D/EXP049.md |
| 02 | 77–77 | D/EXP050.md |
| 02 | 78–79 | D/EXP051.md |
| 02 | 80–84 | D/EXP052.md |
| 02 | 85–85 | D/EXP053.md |
| 02 | 86–86 | D/EXP054.md |
| 02 | 87–87 | D/EXP055.md |
| 02 | 88–88 | D/EXP056.md |
| 02 | 89–89 | D/EXP057.md |
| 02 | 90–90 | D/EXP058.md |
| 02 | 91–91 | D/EXP059.md |
| 02 | 92–93 | D/EXP060.md |
| 02 | 94–98 | D/EXP061.md |
| 02 | 99–99 | D/EXP062.md |
| 02 | 100–100 | D/EXP063.md |
| 02 | 101–102 | D/EXP064.md |
| 02 | 103–108 | D/EXP065.md |
| 02 | 109–114 | D/EXP066.md |
| 02 | 115–120 | D/EXP067.md |
| 02 | 121–126 | D/EXP068.md |
| 02 | 127–132 | D/EXP069.md |
| 02 | 133–138 | D/EXP070.md |
| 02 | 139–144 | D/EXP071.md |
| 02 | 145–148 | D/EXP072.md |
| 02 | 149–154 | D/EXP073.md |
| 02 | 155–160 | D/EXP074.md |
| 02 | 161–166 | D/EXP075.md |
| 02 | 167–174 | D/EXP076-077.md |
| 02 | 175–182 | D/EXP078-079.md |
| 02 | 183–190 | D/EXP080.md |
| 02 | 191–196 | D/EXP081.md |
| 02 | 197–206 | D/EXP083.md |
| 02 | 207–250 | H/handoff.md |
| 02 | 251–280 | H/evidence-chain.md |
| 02 | 281–317 | H/anchor-numbers.md |
| 02 | 318–345 | H/conclusion-evolution.md |
| 02 | 346–411 | H/exp079-snapshot.md |
| 02 | 412–571 | H/questions-01.md |
| 02 | 572–727 | H/questions-02.md |
| 02 | 728–909 | H/questions-03.md |
| 02 | 910–1086 | H/questions-04.md |
| 02 | 1087–1206 | H/conflicts-01.md |
| 02 | 1207–1332 | H/conflicts-02.md |
| 02 | 1333–1455 | H/conflicts-03.md |
| 02 | 1456–1624 | H/stopped-and-downgraded-01.md |
| 02 | 1625–1711 | H/stopped-and-downgraded-02.md |
| 02 | 1712–1810 | H/evidence-records-01.md |
| 02 | 1811–1922 | H/evidence-records-02.md |
| 02 | 1923–2006 | H/evidence-records-03.md |
| 02 | 2007–2090 | H/evidence-records-04.md |
| 02 | 2091–2160 | H/evidence-records-05.md |
| 02 | 2161–2259 | H/evidence-records-06.md |
| 02 | 2260–2365 | H/evidence-records-07.md |
| 02 | 2366–2479 | H/evidence-records-08.md |
| 02 | 2480–2487 | H/evidence-records-09.md |
| 02 | 2488–2583 | H/historical-rulings-01.md |
| 02 | 2584–2658 | H/historical-rulings-02.md |
| 02 | 2659–2703 | H/historical-rulings-03.md |
| 02 | 2704–2790 | H/historical-rulings-04.md |
| 02 | 2791–2965 | H/hypothesis-revisions-01.md |
| 02 | 2966–3114 | H/hypothesis-revisions-02.md |
| 02 | 3115–3267 | H/hypothesis-revisions-03.md |
| 02 | 3268–3414 | H/historical-questions-01.md |
| 02 | 3415–3561 | H/historical-questions-02.md |
| 02 | 3562–3743 | H/stable-facts-01.md |
| 02 | 3744–3865 | H/stable-facts-02.md |
| 02 | 3866–3926 | H/stable-facts-03.md |
| 02 | 3927–4032 | H/october-branch-audit-01.md |
| 02 | 4033–4075 | H/october-branch-audit-02.md |
| 02 | 4076–4141 | H/october-26-synthesis-01.md |
| 02 | 4142–4148 | H/october-26-synthesis-02.md |
| 02 | 4149–4204 | H/coverage-review.md |
| 02 | 4205–4232 | H/migration-review.md |
| 02 | 4233–4236 | D/EXP085.md |
| 02 | 4237–4240 | D/EXP086.md |
| 02 | 4241–4243 | D/EXP087.md |
| 03 | 1–4 | 03_EXPERIMENT_RESULTS.md |
| 03 | 5–31 | R/EXP080.md |
| 03 | 32–46 | R/EXP072.md |
| 03 | 47–61 | R/EXP081.md |
| 03 | 62–83 | R/EXP083.md |
| 03 | 84–136 | R/SOURCE_INDEX.md |
| 03 | 137–140 | R/READING_RULES.md |
| 03 | 141–144 | R/EXP078.md |
| 03 | 145–194 | R/EXP078.md |
| 03 | 195–236 | R/EXP077.md |
| 03 | 237–279 | R/EXP076.md |
| 03 | 280–323 | R/EXP075.md |
| 03 | 324–379 | R/EXP074.md |
| 03 | 380–387 | R/READING_RULES.md |
| 03 | 388–395 | R/READING_RULES.md |
| 03 | 396–397 | R/READING_RULES.md |
| 03 | 398–403 | R/EXP061.md |
| 03 | 404–440 | R/EXP062.md |
| 03 | 441–457 | R/EXP063.md |
| 03 | 458–489 | R/EXP064.md |
| 03 | 490–523 | R/EXP071.md |
| 03 | 524–710 | R/EXP070.md |
| 03 | 711–780 | R/EXP068.md |
| 03 | 781–798 | R/EXP069.md |
| 03 | 799–904 | R/EXP067.md |
| 03 | 905–926 | R/EXP054.md |
| 03 | 927–949 | R/EXP056.md |
| 03 | 950–979 | R/EXP057.md |
| 03 | 980–1001 | R/EXP058.md |
| 03 | 1002–1037 | R/EXP059.md |
| 03 | 1038–1069 | R/EXP060.md |
| 03 | 1070–1099 | R/EXP065.md |
| 03 | 1100–1130 | R/EXP066.md |
| 03 | 1131–1137 | R/READING_RULES.md |
| 03 | 1138–1243 | R/EXP079.md |
| 03 | 1244–1247 | R/EXP080.md |
| 03 | 1248–1259 | R/EXP085.md |
| 03 | 1260–1275 | R/EXP086.md |
| 03 | 1276–1286 | R/EXP087.md |
