/* EviTrust 前端交互（原生 JS，无依赖） */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const r = await fetch(path, opt);
  let j;
  try { j = await r.json(); } catch (e) { throw new Error("响应解析失败"); }
  if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
  return j;
}
const pct = (x) => (x * 100).toFixed(1) + "%";
const num = (x, n = 3) => Number(x).toFixed(n);

/* ---------------- 标签页 ---------------- */
function activate(name) {
  const btn = $$("#tabs button").find((b) => b.dataset.tab === name);
  if (!btn) return;
  $$("#tabs button").forEach((x) => x.classList.toggle("on", x === btn));
  $$("section.tab").forEach((s) => s.classList.toggle("on", s.id === "tab-" + name));
}
$$("#tabs button").forEach((b) => b.addEventListener("click", () => {
  activate(b.dataset.tab);
  history.replaceState(null, "", "#" + b.dataset.tab);
}));
const _h = location.hash.slice(1);
const _tabName = _h.split("&q=")[0];
const _ask = _h.includes("&q=") ? decodeURIComponent(_h.split("&q=")[1]) : null;
if (_tabName) activate(_tabName);

/* ================= 1. 知识推理台 ================= */
let KB = null;
let tri = new Array(12).fill(null);

function renderTri() {
  $("#triTable").innerHTML = KB.symptoms.map((s, i) => `
    <tr>
      <td class="name">${esc(s.name)}<small>${esc(s.note)}</small></td>
      <td style="text-align:right">
        <span class="tri-group">
          <button data-i="${i}" data-v="null" class="${tri[i] === null ? "on" : ""}">未记录</button>
          <button data-i="${i}" data-v="1" class="pos ${tri[i] === 1 ? "on" : ""}">阳性</button>
          <button data-i="${i}" data-v="0" class="neg ${tri[i] === 0 ? "on" : ""}">阴性</button>
        </span>
      </td>
    </tr>`).join("");
  $$("#triTable .tri-group button").forEach((b) => b.addEventListener("click", () => {
    const i = Number(b.dataset.i), v = b.dataset.v === "null" ? null : Number(b.dataset.v);
    tri[i] = v;
    renderTri();
  }));
}

function bar(label, value, max, cls = "") {
  const w = max > 0 ? Math.max(2, (value / max) * 100) : 0;
  return `<div class="bar-row"><span>${esc(label)}</span><span class="bar ${cls}"><i style="width:${w}%"></i></span>
    <span class="bar-val">${typeof value === "number" ? value.toFixed(3) : value}</span></div>`;
}

function renderInfer(r) {
  const v = r.verdict;
  const levelCls = { candidate: "ok", insufficient: "warn", refuse: "bad" }[v.level] || "warn";
  const label = { candidate: "给出候选", insufficient: "证据不足", refuse: "拒绝推理" }[v.level];
  const rule = r.rule;
  const fired = rule.fired || [];

  const ruleCard = fired.length ? fired.map((f) => `
      <div class="path" style="margin:4px 0">
        <span class="node"><code>${f.rule}</code> ${esc(f.text)}</span>
        <span class="edge">权重 ${f.weight}</span>
      </div>`).join("")
    : `<p class="msg">未触发任何规则。扫描式检查 ${r.rule_scan_checks} 次，议程式检查 ${rule.checks} 次，推理 ${rule.rounds} 轮收敛。</p>`;

  const nb = r.nb.ranking.map((x) => bar(x.name, x.p, 1, "blue")).join("");
  const ds = r.ds.ranking.length ? r.ds.ranking.map((x) =>
    bar(x.name, x.bel, 1)).join("") : `<p class="msg">完全冲突，已拒识（返回全集质量 1）。</p>`;
  const dsPairs = r.ds.ranking.map((x) => `${x.name} Bel ${x.bel.toFixed(3)} / Pl ${x.pl.toFixed(3)}`).join("；");
  const hy = r.hybrid.ranking.map((x) => bar(x.name, x.h, 1, "grey")).join("");

  const paths = r.advice_paths.map((p) => `
      <div class="path">
        ${p.nodes.map((n, i) => `${i ? `<span class="edge">${esc(p.edges[i - 1].rel)} <code>${esc(p.edges[i - 1].src)}</code> →</span>` : ""}<span class="node">${esc(n)}</span>`).join("")}
      </div>
      <p class="hint">${esc(p.advice)}</p>`).join("");

  const rel = r.graph_support.length ? r.graph_support.map((e) =>
    `<div class="path"><span class="node">${esc(e.symptom_name)}</span><span class="edge">提示 <code>${e.src}</code> →</span><span class="node">${esc(e.disease_name)}</span></div>`).join("")
    : `<p class="msg">阳性观察在语义网络中没有关联边。</p>`;

  $("#inferOut").innerHTML = `
    <div class="card">
      <div class="verdict ${levelCls}"><b>${label}</b><span>${esc(v.text)}</span></div>
      <h3>一、规则前向链（约束）</h3>
      ${ruleCard}
      <p class="hint">检查次数：扫描式 ${r.rule_scan_checks} 次 / 议程式 ${rule.checks} 次（${rule.rounds} 轮收敛）。候选分：${rule.ranking.length ? rule.ranking.map((x) => `${esc(x.name)} ${x.score}`).join("、") : "无"}。</p>
    </div>
    <div class="card">
      <h2>二、不确定性量化（校准）</h2>
      <div class="grid g-2b" style="gap:20px">
        <div>
          <h3>朴素贝叶斯后验</h3>
          ${nb}
          <p class="hint">使用显性阴性与阳性，跳过未记录维度。</p>
        </div>
        <div>
          <h3>折扣 D-S 信念/似然</h3>
          ${ds}
          <p class="hint">${dsPairs || "—"}。累计冲突 K = ${r.ds.conflict.toFixed(3)}；未知质量 m(Θ) = ${r.ds.refused ? "—" : num(r.ds.mass["Θ"] || 0)}。无折扣 D-S：${r.ds_nodiscount.refused ? "完全冲突，拒识" : "冲突 " + r.ds_nodiscount.conflict.toFixed(3)}。</p>
        </div>
      </div>
      <h3>线性融合 H(d) = 0.05·规则指示 + 0.60·P_NB + 0.35·m_DS</h3>
      ${hy}
    </div>
    <div class="card">
      <h2>三、可追溯路径</h2>
      <h3>建议路径（BFS，附来源编号）</h3>
      ${paths || `<p class="msg">无候选，故不生成建议路径。</p>`}
      <h3>观察在语义网络中的关联边</h3>
      ${rel}
    </div>`;
}

async function loadInfer() {
  KB = await api("/api/kb");
  renderTri();
  $("#presets").innerHTML = KB.example_cases.map((c, i) =>
    `<button class="chip" data-i="${i}">${esc(c.name)}</button>`).join("");
  $$("#presets .chip").forEach((b) => b.addEventListener("click", () => {
    const c = KB.example_cases[Number(b.dataset.i)];
    tri = KB.symptoms.map((s) => (c.obs.includes(s.id) ? 1 : null));
    renderTri();
    doInfer();
  }));
  $("#ruleList").innerHTML = KB.rules.map((r) => `
    <div class="path" style="margin:5px 0">
      <span class="node"><code>${r.id}</code> ${esc(r.text)}</span>
      <span class="edge">权重 ${r.weight}</span>
    </div>`).join("");
  $("#btnInfer").addEventListener("click", doInfer);
  $("#btnClear").addEventListener("click", () => { tri = new Array(12).fill(null); renderTri(); doInfer(); });
  tri = KB.symptoms.map((s) => (KB.example_cases[0].obs.includes(s.id) ? 1 : null));
  renderTri();
  doInfer();
}

async function doInfer() {
  try {
    const r = await api("/api/infer", { state: tri });
    renderInfer(r);
  } catch (e) {
    $("#inferOut").innerHTML = `<div class="card"><p class="msg err">${esc(e.message)}</p></div>`;
  }
}

/* ================= 2. 图谱检索台 ================= */
let KG = null;
let picked = new Set();

function renderSymptomPicker() {
  const crop = $("#selCrop").value;
  const groups = KG.by_crop[crop] || [];
  const seen = new Set();
  let html = "";
  groups.forEach((g) => {
    const items = g.symptoms.filter((s) => !seen.has(s.id)).map((s) => {
      seen.add(s.id);
      return `<button class="chip" data-id="${s.id}" style="${picked.has(s.id) ? "border-color:#1d6f5c;color:#1d6f5c;background:#e8f3ef" : ""}">${esc(s.label)}</button>`;
    });
    if (items.length) html += `<div style="margin-bottom:6px"><span class="msg" style="margin-right:6px">${esc(g.disease)}</span>${items.join("")}</div>`;
  });
  $("#symptomPicker").innerHTML = html || `<p class="msg">该作物暂无可用症状。</p>`;
  $$("#symptomPicker .chip").forEach((b) => b.addEventListener("click", () => {
    const id = b.dataset.id;
    if (picked.has(id)) picked.delete(id); else picked.add(id);
    renderSymptomPicker();
  }));
}

function renderSearch(r) {
  const stateCls = { found: "ok", unsupported: "bad", unknown: "warn" }[r.state];
  const stateTxt = { found: "找到答案", unsupported: "无支持（穷尽）", unknown: "预算耗尽（未知）" }[r.state];
  const path = r.path_labels.length ? `<div class="path">${r.path_labels.map((n, i) =>
    `${i ? `<span class="edge">${esc(r.path_edges[i - 1].rel)} <code>${esc(r.path_edges[i - 1].src)}</code> →</span>` : ""}<span class="node">${esc(n)}</span>`).join("")}</div>`
    : `<p class="msg">未得到路径。</p>`;
  const trace = r.trace.map((t) => {
    if (t.kind === "expand") return `<li class="expand">展开 <b>${esc(t.label)}</b>（${t.type}，深度 ${t.depth}，剩余预算 ${t.budget_left}）</li>`;
    if (t.kind === "prune") return `<li class="prune">剪枝 <b>${esc(t.label)}</b>：${esc(t.reason)}${t.missing ? "（缺 " + t.missing.map(esc).join("、") + "）" : ""}</li>`;
    if (t.kind === "goal") return `<li class="goal">目标 <b>${esc(t.label)}</b>：与全部观察一致</li>`;
    return `<li class="recover">恢复 ${t.count} 个暂存状态重新入队</li>`;
  }).join("");
  return `
    <div class="card">
      <div class="row between"><span class="pill ${stateCls}">${stateTxt}</span>
        <span class="msg">方法 ${esc((KG.methods.find((m) => m.id === r.method) || { name: r.method }).name)}${r.method === "learned" || r.method === "ga" ? ` · 权重 [${r.weights.join(", ")}]` : ""} · 预算 ${r.budget}${r.prune !== "none" ? " · 剪枝 " + ({ permanent: "永久", recoverable: "可恢复" }[r.prune] || r.prune) : ""}</span></div>
      <p class="hint">${esc(r.explanation)}</p>
      <h3>答案路径</h3>
      ${path}
      <div class="kv" style="margin-top:14px">
        <dt>展开节点</dt><dd>${r.expanded}</dd>
        <dt>边检查次数</dt><dd>${r.edge_checks}</dd>
        <dt>剪枝次数</dt><dd>${r.pruned}</dd>
        <dt>恢复状态</dt><dd>${r.recovered}</dd>
        <dt>评分调用</dt><dd>${r.score_calls}</dd>
      </div>
      <details style="margin-top:12px"><summary>逐步轨迹（${r.trace.length} 条）</summary><ul class="trace">${trace}</ul></details>
    </div>`;
}

async function loadSearch() {
  KG = await api("/api/kg");
  $("#selCrop").innerHTML = KG.crops.map((c) => `<option value="${c.id}">${esc(c.label)}</option>`).join("");
  $("#selMethod").innerHTML = KG.methods.map((m) => `<option value="${m.id}">${esc(m.name)}</option>`).join("");
  $("#selCrop").addEventListener("change", () => {
    picked = new Set();
    const g = (KG.by_crop[$("#selCrop").value] || [])[0];
    if (g) g.symptoms.forEach((s) => picked.add(s.id));
    renderSymptomPicker();
    $("#btnSearch").click();
  });
  $("#rngBudget").addEventListener("input", () => { $("#lblBudget").textContent = $("#rngBudget").value; });
  const g0 = (KG.by_crop[$("#selCrop").value] || [])[0];
  if (g0) g0.symptoms.forEach((s) => picked.add(s.id));
  renderSymptomPicker();
  $("#btnSearch").addEventListener("click", async () => {
    try {
      const r = await api("/api/search", {
        crop: $("#selCrop").value, symptoms: Array.from(picked), method: $("#selMethod").value,
        budget: Number($("#rngBudget").value), prune: $("#selPrune").value,
      });
      $("#searchOut").innerHTML = renderSearch(r);
    } catch (e) {
      $("#searchOut").innerHTML = `<div class="card"><p class="msg err">${esc(e.message)}</p></div>`;
    }
  });
  $("#btnBatch").addEventListener("click", async () => {
    try {
      const r = await api("/api/search/batch", { budget: Number($("#rngBudget").value) });
      const mName = (id) => (KG.methods.find((m) => m.id === id) || { name: id }).name;
      const rows = r.rows.map((x) => `<tr><td>${esc(mName(x.method))}</td><td class="num">${x.hit_rate}%</td>
        <td class="num">${x.exhaust_rate}%</td><td class="num">${x.mean_expanded}</td>
        <td class="num">${x.mean_edge_checks}</td></tr>`).join("");
      $("#searchOut").innerHTML = `
        <div class="card">
          <h2>同题库方法对比（${r.n} 题，预算 ${r.budget}）</h2>
          <div class="table-wrap"><table class="data">
            <tr><th>方法</th><th class="num">可答命中率</th><th class="num">不支持穷尽率</th><th class="num">平均展开</th><th class="num">平均边检查</th></tr>
            ${rows}
          </table></div>
          <p class="hint">现场运行值：题库由本仓库图谱自动生成（32 题 = 24 可答 + 8 不支持），与论文表 6 的 100 题半合成题库规模不同，不逐一比较；机制方向一致——学习评分命中率不提升而边检查次数明显增加。</p>
        </div>`;
    } catch (e) {
      $("#searchOut").innerHTML = `<div class="card"><p class="msg err">${esc(e.message)}</p></div>`;
    }
  });
  // 默认跑一次，避免空屏
  $("#btnSearch").click();
}

/* ================= 3. 视觉校准台 ================= */
function renderSupport(sup) {
  const rows = sup.rows.map((r) => `<tr><td>${esc(r.cls)}</td>
      ${r.clarity.map((c, i) => `<td class="num">${c.toFixed(2)}<br><span class="msg">${(r.weight_share[i] * 100).toFixed(1)}%</span></td>`).join("")}</tr>`).join("");
  $("#supportTable").innerHTML = `<table class="data">
      <tr><th>类别</th><th class="num">图1</th><th class="num">图2</th><th class="num">图3</th><th class="num">图4</th><th class="num">图5（失焦）</th></tr>
      ${rows}</table>`;
}

function renderVision(insp) {
  const rows = insp.variants.map((v) => `<tr class="${v.correct ? "hl" : ""}">
      <td>${v.condition}</td><td>${esc(v.method)}</td>
      <td>${esc(v.top1)}</td>
      <td>${v.correct ? '<span class="pill ok">与真值一致</span>' : '<span class="pill bad">判错</span>'}</td>
      <td class="num">${v.neff.toFixed(2)}</td><td class="num">${(v.prior_share * 100).toFixed(1)}%</td>
      <td class="num">${v.top3.map((t) => t.sim.toFixed(3)).join(" / ")}</td></tr>`).join("");
  $("#visionTable").innerHTML = `<table class="data">
      <tr><th>条件</th><th>处理</th><th>top-1</th><th>结果</th><th class="num">n_eff</th><th class="num">先验占比</th><th class="num">top-3 余弦</th></tr>
      ${rows}</table>
      <p class="hint" style="margin-top:8px">条件 A = 4 张清晰图；B = 再加第 5 张清晰图；C = 第 5 张换成同一张图的失焦版本。查询真值：${esc(insp.query.label)}（${esc(insp.query.id)}）。</p>`;
}

async function loadVision() {
  const v = await api("/api/vision");
  const qs = v.queries;
  $("#selQuery").innerHTML = qs.map((q) => `<option value="${q.id}">${q.id} · ${esc(q.label)}</option>`).join("");
  renderSupport(v.support[2]);
  renderVision(v.before);
  if (v.before && v.before.query) $("#selQuery").value = v.before.query.id;
  $("#selQuery").addEventListener("change", async () => {
    const r = await api("/api/vision/inspect", { query_id: $("#selQuery").value, condition: "C" });
    renderVision(r.inspect);
    renderSupport(r.support);
  });
}

/* ================= 4. 粤语问答台 ================= */
function renderQA(r) {
  const cls = { answered: "ok", fallback: "warn", refused: "bad" }[r.status];
  const txt = { answered: "已回答（通过校验）", fallback: "原句回退", refused: "拒答" }[r.status];
  const steps = (r.verify.steps || []).map((s) => `
      <li class="${s.pass ? "ok" : "fail"}"><b>${esc(s.name)}</b><span class="detail">${esc(s.detail)}</span></li>`).join("");
  const tr = r.trace;
  const rerank = tr.rerank.map((x) => `<tr><td><code>${x.id}</code></td><td>${esc((window.SEG = window.SEG || {})[x.id] || "")}</td>
      <td class="num">${x.score}</td><td class="msg">作物${x.features.crop} / 季节${x.features.season} / 阶段${x.features.stage} / 字面${x.features.lexical}${x.features.conflict ? " / <b>冲突</b>" : ""}</td></tr>`).join("");
  return `
    <div class="card">
      <div class="row between"><span class="pill ${cls}">${txt}</span><span class="msg">${r.steps || ""}</span></div>
      <div class="answer ${r.status === "refused" ? "refused" : ""}" style="margin-top:10px">${esc(r.answer)}</div>
      ${r.draft && r.draft !== r.answer ? `<p class="hint">生成初稿：${esc(r.draft)}</p>` : ""}
      ${r.fallback ? `<p class="hint">回退说明：${esc(r.fallback)}</p>` : ""}
      ${steps ? `<h3>五步事实校验</h3><ol class="steps">${steps}</ol>` : ""}
      <p class="hint">归一化后的问题：${esc(tr.normalized)}</p>
    </div>
    <div class="card">
      <h2>检索与重排轨迹</h2>
      <div class="grid g-2b" style="gap:18px">
        <div><h3>BM25 top-5</h3>${tr.bm25_top.map((x) => `<div class="bar-row"><code>${x.id}</code><span class="bar blue"><i style="width:${Math.min(100, x.score * 3)}%"></i></span><span class="bar-val">${x.score}</span></div>`).join("")}</div>
        <div><h3>二元组向量 top-5</h3>${tr.bigram_top.map((x) => `<div class="bar-row"><code>${x.id}</code><span class="bar grey"><i style="width:${Math.min(100, x.score * 100)}%"></i></span><span class="bar-val">${x.score}</span></div>`).join("")}</div>
      </div>
      <h3>RRF 融合 top-8</h3>
      <p class="msg">${tr.rrf_top.map((x) => `<code>${x.id}</code> ${x.score}`).join(" · ")}</p>
      <h3>规则重排</h3>
      <div class="table-wrap"><table class="data">
        <tr><th>片段</th><th>内容</th><th class="num">重排分</th><th>特征</th></tr>${rerank}</table></div>
      <p class="hint">检索为离线精简实现（BM25 + 字符二元组 + RRF + 规则重排）；论文中的对比框架还包括 multilingual-e5-small 共享缩放与 BGE 难负例重排。</p>
    </div>`;
}

async function loadQA() {
  const d = await api("/api/qa/samples");
  $("#segCount").textContent = d.segments.length;
  window.SEG = {};
  d.segments.forEach((s) => { window.SEG[s.id] = `${s.title}｜${s.crop}｜${s.season}｜${s.stage}`; });
  $("#segList").innerHTML = d.segments.map((s) => `
      <div style="padding:6px 0;border-bottom:1px dashed #eef2f7">
        <code>${s.id}</code> <span class="msg">${esc(s.title)}｜${esc(s.crop)}｜${esc(s.season)}｜${esc(s.stage)}</span>
        <div style="font-size:12.5px">${esc(s.text)}</div>
      </div>`).join("");
  const chips = d.samples.map((q) => `<button class="chip" data-q="${esc(q.yue)}">${esc(q.yue)}${q.answerable ? "" : "（缺记录）"}</button>`).join("");
  $("#qaSamples").innerHTML = chips;
  $$("#qaSamples .chip").forEach((b) => b.addEventListener("click", () => {
    $("#txtQuestion").value = b.dataset.q;
    doAsk();
  }));
  $("#btnAsk").addEventListener("click", doAsk);
  if (_ask) {
    activate("qa");
    $("#txtQuestion").value = _ask;
    doAsk();
  }
}

async function doAsk() {
  const q = $("#txtQuestion").value.trim();
  if (!q) return;
  try {
    const r = await api("/api/qa/ask", { question: q, tamper: $("#selTamper").value });
    $("#qaOut").innerHTML = renderQA(r);
  } catch (e) {
    $("#qaOut").innerHTML = `<div class="card"><p class="msg err">${esc(e.message)}</p></div>`;
  }
}

/* ================= 5. 实验记录 ================= */
async function loadTables() {
  const t = await api("/api/tables");
  $("#tableNote").textContent = (t.meta && t.meta.note) || "";
  const order = ["t4_symbolic_800", "t5_rule_scaling", "t6_kg_search", "t7_vision", "t8_retrieval", "t9_answer_quality"];
  $("#tablesOut").innerHTML = order.filter((k) => t[k]).map((k) => {
    const tb = t[k];
    let cols = tb.cols ? tb.cols.slice() : (tb.caption.includes("（") ? tb.caption.split("（")[1].replace("）", "").split(" / ") : []);
    if (cols.length && cols.length === tb.rows[0].length - 1) cols = ["方法", ...cols];
    const head = (cols.length === tb.rows[0].length)
      ? `<tr>${cols.map((c, i) => `<th class="${i ? "num" : ""}">${esc(c)}</th>`).join("")}</tr>` : "";
    const rows = tb.rows.map((r) => `<tr>${r.map((c, i) => `<td class="${i && /^[\d.%/]+$/.test(String(c)) ? "num" : ""}">${esc(c)}</td>`).join("")}</tr>`).join("");
    return `<div class="card">
      <h2>${esc(tb.caption.split("（")[0])}</h2>
      <div class="table-wrap"><table class="data">${head}${rows}</table></div>
      ${tb.extra ? `<p class="hint">${esc(tb.extra)}</p>` : ""}
    </div>`;
  }).join("");

  const m = await api("/api/bench/mechanism", {});
  const cov = m.coverage;
  const sc = m.scaling;
  $("#mechOut").innerHTML = `<table class="data">
      <tr><th>指标</th><th class="num">现场值</th><th>说明</th></tr>
      <tr><td>规则层预测覆盖率</td><td class="num">${cov.rule_coverage_pct}%</td><td>800 例合成病例，规则未触发即不给候选</td></tr>
      <tr><td>折扣 D-S 覆盖率</td><td class="num">${cov.ds_discounted_coverage_pct}%</td><td>折扣降低完全冲突导致的拒识</td></tr>
      <tr><td>无折扣 D-S 覆盖率</td><td class="num">${cov.ds_undiscounted_coverage_pct}%</td><td>冲突保护触发，拒识比例显著上升</td></tr>
      <tr><td>平均规则轮数</td><td class="num">${cov.mean_rule_rounds}</td><td>首轮出候选，下一轮确认收敛</td></tr>
      <tr><td>扫描式检查次数（7 条规则）</td><td class="num">${sc.rows[0].scan_checks}</td><td>规则数 × 轮数</td></tr>
      <tr><td>议程式检查次数（7 条规则）</td><td class="num">${sc.rows[0].agenda_checks}</td><td>进入议程的规则数</td></tr>
      <tr><td>扫描式检查次数（280 条规则）</td><td class="num">${sc.rows[1].scan_checks}</td><td>等价复制规则</td></tr>
      <tr><td>议程式检查次数（280 条规则）</td><td class="num">${sc.rows[1].agenda_checks}</td><td>等价复制规则</td></tr>
      <tr><td>检查次数减少（280 条）</td><td class="num">${sc.reduction_pct_large}%</td><td>${esc(sc.note)}</td></tr>
    </table>`;
}

/* ---------------- 启动 ---------------- */
(async function boot() {
  try {
    const h = await api("/api/health");
    $("#badges").innerHTML = [
      `症状 ${h.knowledge.symptoms} · 病害 ${h.knowledge.diseases} · 规则 ${h.knowledge.rules}`,
      `图谱 ${h.kg.nodes} 节点 / ${h.kg.edges} 关系 / ${h.kg.sources} 来源`,
      `视觉演示 ${h.vision.classes} 类 × ${h.vision.queries} 查询`,
      `问答语料 ${h.qa.segments} 段`,
    ].map((t) => `<span class="badge">${t}</span>`).join("");
  } catch (e) { /* 忽略 */ }
  await Promise.all([loadInfer(), loadSearch(), loadVision(), loadQA(), loadTables()]);
})();
