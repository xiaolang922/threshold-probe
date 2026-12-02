# 引用、复算与联系：唯一入口

本文件解决三个问题：别人想引用怎么引、想复算怎么找我、我想知道谁引用了我。

---

## 1. 别人要引用，用这一条

仓库根目录有 `CITATION.cff`，GitHub 页面右侧会显示 **"Cite this repository"** 按钮，点开就能复制 BibTeX / APA。不要手打作者名。

BibTeX 等价形式：

```
@software{xu_threshold_probe_2026,
  author  = {Xu, Jianjun},
  title   = {threshold-probe: shell-resolved dissipation budget of a
             threshold-gated feedback term in three-dimensional Navier-Stokes},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/xiaolang922/threshold-probe},
  note    = {Code and data}
}
```

（引用靠 `CITATION.cff` 里的仓库地址即可，不必额外办任何编号。`:doi:` 字段留空。）

---

## 2. 别人要复算或提问，只走一个入口

**首选：GitHub Issues** — https://github.com/xiaolang922/threshold-probe/issues/new/choose

仓库已配 `.github/ISSUE_TEMPLATE/replication.yml`，选"复算请求"会强制填写 `N / λ / ν / μ / D / Q_c / 统计窗`，缺一项就没法提交。这样收到的第一条消息就可复现，不用来回追参数。

**备选（不熟 GitHub 的人）：** 1021902566@qq.com

邮件只在对方明确不会用 GitHub 时用。不要开微信、不要开多个渠道——渠道一多就会漏。

**我收到后怎么回：** 一律先回 Issue 里（公开可查），再考虑邮件。公开回复能把同一个问题一次性答给所有人。

---

## 3. 我怎么知道谁引用了我

三种手段，按"什么时候能用"排序：

### 3.1 立即可用：仓库自带的 `who_cites.py`

不需要任何 API key，靠 OpenAlex 公开接口。拿到 DOI 后：

```
python who_cites.py --doi 10.5281/zenodo.XXXXXXX
```

没有 DOI、只有标题时：

```
python who_cites.py --title "threshold-gated feedback term"
```

输出：引用这篇的论文列表（题目、年份、期刊、DOI、第一作者），并给出 OpenAlex 的计数。**每季度跑一次就够。**

### 3.2 发出去之后：Google Scholar 引用提醒

1. 用作者账号在 Google Scholar 建个人主页（"My Profile"），把仓库对应的工作加进去（有 DOI 或 arXiv 号才能识别）；
2. 主页里点 **Follow new citations**，填邮箱；
3. 之后有人引用，Scholar 发一封汇总邮件。

这一步依赖"工作进了学术索引"；查不到就跳过，不影响仓库使用。

### 3.3 被动但省事：GitHub 通知

- 在仓库页点 **Watch → All Activity**，Issue、PR、Fork、Star、Release 都会进通知；
- 通知设置里把 "Participating and @mentions" 改成 "All activity"，否则只有 @ 你才提醒；
- 每周扫一次通知即可，不用常驻。

---

## 4. 对方找我的成本要压到一次点击

别人看到论文/仓库后，正常路径是：仓库 → README → 找联系方式。所以 README 顶部必须有一段固定位置：

```
Citation: see CITATION.cff (button on the right).
Replication requests: open an Issue (template enforces all run parameters).
Contact: 1021902566@qq.com
```

这三行不写在 README 里，对方就要翻 docs，多数人不会翻。

---

## 5. 检查清单（上传后照着点一遍）

- [ ] README 顶部有 Citation / Replication / Contact 三行
- [ ] 仓库右侧出现 "Cite this repository" 按钮（说明 `CITATION.cff` 被识别）
- [ ] Issues 页面点 New issue 能看到"复算请求"模板
- [ ] 仓库已 Watch，通知设为 All activity
- [ ] `python who_cites.py --doi ...` 能返回列表（有编号时可选，无编号跳过）
