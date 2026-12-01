export function renderDiagramPage() {
    return `<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>專案架構流程圖</title>
  <style>
    :root {
      color-scheme: light;
      font-family: Inter, "Segoe UI", "Microsoft JhengHei", sans-serif;
      color: #17263c;
      background: #f3f6fb;
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-width: 360px; }
    .shell { max-width: 1500px; margin: 0 auto; padding: 28px clamp(16px, 3vw, 40px) 40px; }
    header { margin-bottom: 20px; }
    h1 { margin: 0; font-size: clamp(24px, 3vw, 36px); letter-spacing: -0.03em; }
    #summary { max-width: 900px; margin: 9px 0 0; color: #52647e; line-height: 1.6; }
    #status { min-height: 24px; margin: 12px 0; color: #52647e; font-size: 14px; }
    .viewport { overflow: auto; border: 1px solid #dce5f0; border-radius: 18px; background: #fff; box-shadow: 0 12px 35px #203b5a12; }
    .diagram-canvas { position: relative; width: 100%; min-width: 1000px; aspect-ratio: 10 / 9; }
    #edges { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; pointer-events: none; }
    .edge { fill: none; stroke: #91a6bf; stroke-width: 2.2; }
    .node {
      position: absolute;
      z-index: 1;
      width: 18%;
      height: 12%;
      transform: translate(-50%, -50%);
      border: 1px solid #c9d8e9;
      border-left: 5px solid #3978c5;
      border-radius: 13px;
      padding: 12px 14px;
      background: #fff;
      color: inherit;
      text-align: left;
      box-shadow: 0 5px 15px #213c5c12;
      cursor: pointer;
    }
    .node:hover { border-color: #75a5dd; box-shadow: 0 8px 20px #1f4d7b20; }
    .node:focus-visible { outline: 3px solid #1769c2; outline-offset: 3px; }
    .node[aria-pressed="true"] { border-color: #3978c5; background: #f2f7ff; box-shadow: 0 0 0 2px #3978c526; }
    .node-title { display: block; font-size: 15px; font-weight: 700; line-height: 1.35; }
    .node-group { display: block; margin-top: 7px; color: #667992; font-size: 12px; }
    .details {
      margin-top: 16px;
      padding: 18px 20px;
      border: 1px solid #dce5f0;
      border-radius: 14px;
      background: #fff;
    }
    .details h2 { margin: 0 0 6px; font-size: 18px; }
    #detail-group { color: #3978c5; font-size: 13px; font-weight: 650; }
    .lesson-list { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; margin-top: 14px; }
    .lesson-item { padding: 12px 14px; border-radius: 10px; background: #f5f8fc; }
    .lesson-item h3 { margin: 0 0 5px; color: #345b88; font-size: 13px; }
    .lesson-item p { margin: 0; color: #52647e; font-size: 14px; line-height: 1.55; overflow-wrap: anywhere; }
    .hint { margin: 10px 0 0; color: #78889d; font-size: 12px; line-height: 1.5; }
    @media (prefers-reduced-motion: no-preference) {
      .node { transition: border-color 120ms ease, box-shadow 120ms ease, background 120ms ease; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header>
      <h1 id="project-name">專案架構流程圖</h1>
      <p id="summary"></p>
    </header>
    <p id="status" role="status" aria-live="polite">正在載入流程圖…</p>
    <section class="viewport" aria-label="可捲動的架構流程圖">
      <div id="diagram" class="diagram-canvas" role="group" aria-label="架構節點與資料流">
        <svg id="edges" viewBox="0 0 1000 900" preserveAspectRatio="none" aria-hidden="true">
          <defs>
            <marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" fill="#91a6bf"></path>
            </marker>
          </defs>
        </svg>
      </div>
    </section>
    <section class="details" aria-live="polite" aria-atomic="true">
      <h2 id="detail-title">選取流程節點</h2>
      <div id="detail-group"></div>
      <p id="detail-overview"></p>
      <div id="lesson-list" class="lesson-list"></div>
    </section>
    <p class="hint">可用滑鼠或鍵盤選取節點；圖表可水平捲動。小字典：Panel＝整齊的股價表；IC＝分數排名和之後漲跌的相似程度；t 值／p 值＝證據強弱／巧合的可能性；樣本外＝最後才拿來考試的資料；bps＝交易費單位，20 bps 等於 0.2%；Sharpe＝每承受一份波動換到多少報酬；beta＝和市場一起漲跌的程度；ICIR＝IC 的穩定程度。</p>
  </main>
  <script>
    const canvas = document.getElementById("diagram");
    const svg = document.getElementById("edges");
    const status = document.getElementById("status");
    const nodeById = new Map();

    function selectNode(node, button) {
      document.querySelectorAll(".node").forEach((item) => item.setAttribute("aria-pressed", "false"));
      button.setAttribute("aria-pressed", "true");
      document.getElementById("detail-title").textContent = node.title;
      document.getElementById("detail-group").textContent = node.group;
      document.getElementById("detail-overview").textContent = node.detail;
      const lessonList = document.getElementById("lesson-list");
      lessonList.replaceChildren();
      const labels = [
        ["input", "收到什麼"],
        ["process", "程式怎麼做"],
        ["output", "產生什麼"],
        ["meaning", "數字代表什麼"],
        ["next", "交給誰、影響什麼"],
        ["insight", "可以看出什麼"],
      ];
      labels.forEach(([key, label]) => {
        const section = document.createElement("section");
        section.className = "lesson-item";
        const heading = document.createElement("h3");
        heading.textContent = label;
        const text = document.createElement("p");
        text.textContent = node.lesson[key];
        section.append(heading, text);
        lessonList.append(section);
      });
    }

    function addEdge(edge) {
      const source = nodeById.get(edge.source);
      const target = nodeById.get(edge.target);
      const from = { x: source.x * 10, y: source.y * 9 };
      const to = { x: target.x * 10, y: target.y * 9 };
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const scale = Math.min(90 / Math.max(Math.abs(dx), 1), 54 / Math.max(Math.abs(dy), 1));
      const start = { x: from.x + dx * scale, y: from.y + dy * scale };
      const end = { x: to.x - dx * scale, y: to.y - dy * scale };
      const bend = start.y + (end.y - start.y) / 2;
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("class", "edge");
      path.setAttribute("marker-end", "url(#arrow)");
      path.setAttribute("d", "M " + start.x + " " + start.y + " C " + start.x + " " + bend + ", " + end.x + " " + bend + ", " + end.x + " " + end.y);
      svg.append(path);
    }

    async function render() {
      try {
        const response = await fetch("/diagram.json", { headers: { Accept: "application/json" } });
        if (!response.ok) throw new Error("HTTP " + response.status);
        const diagram = await response.json();
        document.title = diagram.projectName + " 架構流程圖";
        document.getElementById("project-name").textContent = diagram.projectName;
        document.getElementById("summary").textContent = diagram.summary;

        diagram.nodes.forEach((node) => {
          nodeById.set(node.id, node);
          const button = document.createElement("button");
          button.type = "button";
          button.className = "node";
          button.style.left = node.x + "%";
          button.style.top = node.y + "%";
          button.setAttribute("aria-pressed", "false");
          button.setAttribute("aria-label", node.title + "，" + node.group + "。選取以查看說明。");

          const title = document.createElement("span");
          title.className = "node-title";
          title.textContent = node.title;
          const group = document.createElement("span");
          group.className = "node-group";
          group.textContent = node.group;
          button.append(title, group);
          button.addEventListener("click", () => selectNode(node, button));
          canvas.append(button);
        });

        diagram.edges.forEach(addEdge);
        const firstButton = canvas.querySelector(".node");
        if (firstButton) firstButton.click();
        status.textContent = diagram.nodes.length + " 個模組，" + diagram.edges.length + " 條資料流。";
      } catch {
        status.textContent = "無法載入流程圖資料，請重新開啟此 canvas。";
      }
    }

    render();
  </script>
</body>
</html>`;
}
