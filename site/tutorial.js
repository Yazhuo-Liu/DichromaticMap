"use strict";

// Keep the highlighted controls usable, and place the guide beside them.
function tutorialPosition(target, size, viewport) {
  const margin = 12, gap = 12;
  const clamp = (n, min, max) => Math.max(min, Math.min(n, max));
  const left = viewport.left || 0, top = viewport.top || 0;
  const minX = left + margin, minY = top + margin;
  const maxX = Math.max(minX, left + viewport.width - size.width - margin);
  const maxY = Math.max(minY, top + viewport.height - size.height - margin);
  const x = clamp((target.left + target.right - size.width) / 2, minX, maxX);
  const y = clamp((target.top + target.bottom - size.height) / 2, minY, maxY);
  const choices = [
    {left: target.left - size.width - gap, top: y},
    {left: target.right + gap, top: y},
    {left: x, top: target.bottom + gap},
    {left: x, top: target.top - size.height - gap},
  ];
  const fits = p => p.left >= minX && p.top >= minY &&
    p.left + size.width <= left + viewport.width - margin &&
    p.top + size.height <= top + viewport.height - margin;
  const fitted = choices.find(fits);
  if (fitted) return fitted;
  const corners = [{left: minX, top: minY}, {left: maxX, top: minY},
                   {left: minX, top: maxY}, {left: maxX, top: maxY}];
  const overlap = p => Math.max(0, Math.min(p.left + size.width, target.right) - Math.max(p.left, target.left)) *
    Math.max(0, Math.min(p.top + size.height, target.bottom) - Math.max(p.top, target.top));
  return corners.reduce((best, p) => overlap(p) < overlap(best) ? p : best);
}

const tutorialSteps = [
  {target: "map", en: ["Explore the pattern", "The plot overlays two grains. Colors identify grains; marker shapes identify axial layers.", "Drag to pan, then use the wheel or pinch to zoom. You can try each feature while this guide is open."],
   zh: ["先感受一下双色图", "图中叠加了两个晶粒：颜色区分晶粒，符号形状区分轴向层。", "拖动平移，再用滚轮或双指缩放。引导期间可以直接操作控件，不必完成操作也可进入下一步。"], keys: [["C", "Center view", "视野居中"]]},
  {target: "crystal-controls", tab: "orientation", en: ["Choose a crystal and axis", "Select FCC, BCC or SC and a viewing axis. Custom [h k l] accepts an integer triple. Check Set G2 separately to give G2 its own structure, axis and a₀(G2)/a₀(G1), e.g. FCC/BCC.", "Try a different structure or axis, then return to FCC / ⟨110⟩. Changing geometry clears earlier selections."],
   zh: ["选择晶体与晶轴", "选择 FCC、BCC 或 SC，再选择观察晶轴。Custom [h k l] 可输入整数三元组。勾选 Set G2 separately 可为 G2 单独设置结构、晶轴和 a₀(G2)/a₀(G1)，构建 FCC/BCC 等异相界面。", "试着切换结构或晶轴，再回到 FCC / ⟨110⟩。改变几何参数会清除已有选点。"]},
  {target: "angle-controls", tab: "orientation", en: ["Find an exact CSL", "CSL presets give commensurate orientations with gold coincidence markers. You can also enter or slide the misorientation angle.", "Try the Σ9 preset for FCC ⟨110⟩. Later, 22° is useful for exploring local near pairs."],
   zh: ["找到精确重合点", "CSL 预设给出公度取向，精确重合点显示为金色标记。也可输入错取向角或拖动滑块。", "先试 FCC ⟨110⟩ 的 Σ9 预设。后面体验局部近邻配对时，可使用 22°。"]},
  {target: "rotation-controls", tab: "orientation", en: ["Rotate the drawing", "Display rotation turns the view without changing the grains' relative misorientation.", "Move the slider, then use 0° to return. The grain reference axes rotate with the view."],
   zh: ["旋转显示方向", "Display rotation 旋转画面，不改变两个晶粒之间的错取向角。", "拖动滑块，再点击 0° 恢复。晶粒参考轴也会跟着画面旋转。"]},
  {target: "show-guides", tab: "guides", en: ["Trace crystal planes", "Show one line per independent plane trace in each grain. The labels can show plane indices or the in-plane direction.", "Enable guides. Pick a point in the plot to move the shared anchor, or click Origin to reset it."],
   zh: ["显示晶面迹线", "每个晶粒的独立迹线方向各画一条线。标注可以选择晶面指数或面内晶向。", "勾选 Show guides，点击 Pick point 后在图上设置共同交点，点击 Origin 返回原点。"]},
  {target: "layers-tab", tab: "layers", en: ["Separate the axial layers", "Each grain has independent layer visibility. Coincidence and near-pair markers need that layer visible in both grains.", "Click No layers, then enable only G1 A and G2 A. This makes later cell picking easier."],
   zh: ["分开观察轴向层", "两个晶粒可以分别显示或隐藏各层。重合点和近邻配对要求同一层在两个晶粒中都可见。", "点击 No layers，再只勾选 G1 A 与 G2 A。这也能让后面的晶胞选点更清楚。"]},
  {target: "common-cell-controls", tab: "layers", en: ["Show an automatic common cell", "Automatic common cell displays an available exact CSL cell or a fitted manual cell.", "At the Σ9 preset, enable the cell and click Fit cell to frame it. Fit is unavailable when no cell exists."],
   zh: ["显示自动共同胞", "Automatic common cell 显示可用的精确 CSL 胞，或手动选胞拟合的共同胞。", "在 Σ9 预设下勾选该选项，再点击 Fit cell 居中显示。没有可用晶胞时，Fit 不可用。"]},
  {target: "pick-gb", en: ["Define a grain boundary", "Pick two visible atoms, B1 then B2, to define a line. Left and right are relative to B1 → B2.", "Click Pick GB, then two atoms in the plot. The side controls appear after B2; try arrangements 1 and 2, then show all sides."],
   zh: ["定义晶界参考线", "依次选择两个可见原子 B1、B2 定义直线。左右两侧以 B1 → B2 的方向为准。", "点击 Pick GB，再在图中选两个原子。B2 选完后出现侧别控件；可试排列 1、2，再恢复全部两侧。"], keys: [["R", "Pick GB", "选晶界"], ["1 / 2", "Side arrangements", "切换侧别排列"], ["F", "All sides", "显示全部两侧"]]},
  {target: "gb-mode", en: ["Index or define the GB", "At 22° around [110], choose Two families. Preview 111 and 331 and select one of the four pairs.", "Apply GB keeps θ fixed. Align pair + apply GB changes θ to the displayed target so the selected traces coincide."],
   zh: ["标定或定义晶界", "在 [110] 轴、22° 下选择 Two families，预览 111 和 331，从四组配对中选一组。", "Apply GB 保持 θ 不变。Align pair + apply GB 将 θ 调至显示的目标角，沿重合的两条迹线定线。"]},
  {target: "gb-analyze", en: ["Check GB periodicity", "In Experimental, find layer-preserving repeats along B1 → B2. G1 ∶ G2 gives the number of row steps in each grain.", "Click Analyze and pick a minimum on E(L). Its translations give the first edge. When symmetry supplies a second edge, Fit cell frames both polygons. Use cell copies them to Manual common cell without applying strain."],
   zh: ["分析晶界周期性", "在 Experimental 中沿 B1 → B2 搜索保持轴向层的近似重复长度。G1 ∶ G2 表示两个晶粒各自的原子行步数。", "点击 Analyze，在 E(L) 上选择一个极小值。对应的平移给出第一条边。若可由对称性得到第二条边，Fit cell 显示两侧晶胞，Use cell 将顶点复制到手动选胞区，不施加应变。"]},
  {target: "registry-run", en: ["Inspect local registry", "Sample a finite band around the GB independently of the displayed area. Arrows point from G2 to G1.", "Choose a layer and pairing method. Click Analyze and Fit band, then pick a point in the disregistry plot to inspect its atoms."],
   zh: ["检查局部配准", "在晶界周围指定带状区域内配对，计算独立于当前视野。箭头从 G2 指向 G1。", "选择轴向层和配对方式，点击 Analyze 和 Fit band，再点击位移差图中的点查看对应原子。"]},
  {target: "primary-run", en: ["Inspect primary geometry", "C1 uses the selected GB repeat to compare occupied planes and estimate closure in the G2 − G1 convention.", "Analyze a plane family, compare its signed intervals with the crossings along the ideal segment, and inspect candidate decompositions."],
   zh: ["检查主位错几何", "C1 根据选定的晶界重复长度比较占据晶面，并按 G2 − G1 的符号约定估算闭合差。", "分析一个晶面族，比较有符号晶面间隔数和理想晶界段上的实际交点，再查看候选向量分解。"]},
  {target: "secondary-run", en: ["Compare secondary phase models", "C2 estimates a tangential phase spacing for the selected repeat. It uses your assumed phase at B1.", "Switch between equal axial shifts and fixed layers, then rerun Analyze. Move the slider to inspect phase samples. View E(L) shows the predicted spacing on the return curve."],
   zh: ["比较次级相位模型", "C2 根据选定的晶界重复长度和 B1 处假设的初相位，估算切向相位的重复间距。", "切换等轴向位移和固定轴向层模式，重新点击 Analyze。拖动滑块检查相位采样值，点击 View E(L) 对照回归误差曲线中的预测间距。"]},
  {target: "pick-vector", en: ["Measure a crystal vector", "Choose P1 and P2 to see the vector length and coordinates in the relevant grain frames, each line in its grain's color. Endpoints at different heights also list the in-plane component. P2 axial periodic image adds an axial repeat.", "Click Measure vector and pick two distinct atoms. Compare a same-grain vector with one across the grains."],
   zh: ["测量晶体向量", "选择 P1、P2，查看向量长度及相应晶粒坐标，读数按晶粒着色；两端点高度不同时还会给出面内分量。P2 axial periodic image 可为第二个端点增加轴向周期。", "点击 Measure vector，再选两个不同原子。分别试同一晶粒内的向量与跨晶粒向量。"], keys: [["V", "Measure vector", "测量向量"]]},
  {target: "view-tab", view: "view", en: ["Frame the view and reference axes", "Field size changes the visible region. Grain reference axes show each grain's orientation, with colors matching the grains.", "Try 2× and Center view. Toggle the reference axes; you can also collapse the legend in the plot."],
   zh: ["调整视野与参考轴", "Field size 改变可见范围。Grain reference axes 显示各晶粒的方向，颜色与晶粒一致。", "试试 2× 和 Center view，再开关参考轴。图中的 Legend 也可以折叠。"], keys: [["C", "Center view", "视野居中"]]},
  {target: "appearance-tab", view: "appearance", en: ["Customize the markers", "Set grain colors and each layer's unique symbol and marker size. These settings are included in PNG exports and saved sessions.", "Change a grain color or layer size, then try Reset appearance."],
   zh: ["调整颜色、形状与大小", "设置晶粒颜色、各层的唯一符号和标记大小。这些设置会保留在 PNG 和保存的会话中。", "换一个晶粒颜色或调整层标记大小，再试 Reset appearance。"]},
  {target: "performance-tab", view: "performance", en: ["Understand the length units", "Lattice constant a₀ sets the reference length in Å. Plot coordinates remain normalized: 1 means one lattice constant.", "Inspect this value. Larger fields need more computation on your device."],
   zh: ["理解长度单位", "Lattice constant a₀ 给出以 Å 为单位的参考长度。图中坐标仍归一化，1 表示一个晶格常数。", "查看该数值。更大的视野会增加设备上的计算量。"]},
  {target: "near-toggle", en: ["Find local near pairs", "Local matching finds close, same-layer mutual nearest pairs without moving atoms. Purple rings mark the pairs.", "At 22°, enable Near-CSL and adjust Local pair distance. Keep one layer visible in both grains."],
   zh: ["寻找局部近邻配对", "Local matching 寻找同层、互为最近邻的原子配对，不移动原子。配对用紫色圆环标出。", "在 22° 下启用 Near-CSL，再调整 Local pair distance。两个晶粒都保留同一可见层。"]},
  {target: "pick-cell", en: ["Pick and count a manual cell", "Pick four gold CSL or purple near-pair markers of one layer around a convex cell. Each grain is counted inside its own actual atom vertices.", "Return to an exact CSL preset or Local matching. Click Pick 4 CSL vertices and pick around the perimeter. Read the separate G1/G2 interior and boundary counts."],
   zh: ["手动选胞并计数", "在同一层上沿凸晶胞周边选择四个金色 CSL 或紫色近邻标记。两个晶粒按各自实际原子顶点计数。", "回到精确 CSL 预设或 Local matching，点击 Pick 4 CSL vertices 并依次选点。查看 G1/G2 各自的内部和边界原子数。"], keys: [["M", "Pick a manual cell", "选择手动胞"]]},
  {target: "complete-cell", en: ["Complete a cell with fewer picks", "After two vertices, symmetry can suggest completions. After three, parallelogram completion can supply the fourth vertex.", "With two or three vertices selected, open Complete by symmetry… and inspect a candidate. Undo vertex removes the last pick; Clear removes the cell."],
   zh: ["用更少的选点补全晶胞", "选完两个顶点后可按对称性建议补全；选完三个顶点后，可按平行四边形生成第四个顶点。", "保留两个或三个顶点，打开补全按钮并查看候选。Undo vertex 撤销最后一个点，Clear 清除晶胞。"]},
  {target: "apply-strain", en: ["Fit strain to your selected cell", "A four-vertex local-pair cell can be fitted within the selected strain and rotation limits. This deforms the grains; it does not relax atoms.", "With a local-pair cell selected, apply bulk strain and inspect the readout. The same button restores the original local structure."],
   zh: ["对所选晶胞拟合应变", "四顶点局部配对胞可在应变和转动限制内拟合。这会改变晶粒几何形状，不会进行原子弛豫。", "选好局部配对胞后施加应变，查看读数。再次点击同一按钮可恢复原始局部结构。"]},
  {target: "translation-grain", en: ["Translate a grain or region", "Translation in Experimental shifts atoms in all axial layers, including hidden ones. Regional shifts interrupt bulk periodicity.", "Choose the grain and inspect its x and y offsets. Set whole-grain shift applies them. Undo reverses the last move for that grain."],
   zh: ["平移晶粒或局部区域", "Experimental 中的 Translation 会移动所有轴向层的原子，包括隐藏层。局部平移会破坏整体周期性。", "选择晶粒，查看其 x 和 y 偏移量。Set whole-grain shift 会应用偏移，Undo 可撤销该晶粒的上一次移动。"]},
  {target: "export-controls", en: ["Export your figure", "Clean PNG keeps only visible atoms. White background chooses pure white; uncheck it for transparency. Export SVG saves atoms as vector shapes with the same background choice.", "Try a transparent PNG or SVG. Your atom colors, shapes and sizes are retained."],
   zh: ["导出图片", "Clean PNG 只保留可见原子。勾选 White background 使用正白背景，取消则透明。Export SVG 使用相同背景选项导出原子矢量图。", "试着导出透明 PNG 或 SVG。你设置的原子颜色、形状和大小都会保留。"]},
  {target: "save-session", en: ["Save a restorable session", "Save session stores the structure, selections, strain, display settings and numerical CSV tables in one .dmap file.", "Save a session to your device so you can return to this analysis later."],
   zh: ["保存可恢复的会话", "Save session 把结构、选点、应变、显示设置和数值 CSV 表保存到一个 .dmap 文件中。", "将会话保存到设备，之后可以继续这次分析。"]},
  {target: "import-session", tab: "orientation", en: ["Restore a session and keep exploring", "Import session restores a .dmap file in this window. You can restart this guide whenever you need it.", "Try importing the session you just saved. Click Finish to close the guide; your own changes stay in the app."],
   zh: ["恢复会话，继续探索", "Import session 在当前窗口恢复 .dmap 文件。需要时可以再次点击 Tutorial 重启引导。", "试着导入刚保存的会话。点击完成结束引导；你自己做的修改会保留在应用中。"]},
];

if (typeof module !== "undefined") module.exports = {tutorialPosition, tutorialSteps};

if (typeof document !== "undefined") (() => {
  const get = id => document.getElementById(id);
  const start = get("tutorial-start"), bubble = get("tutorial-bubble"), highlight = get("tutorial-highlight");
  const language = get("tutorial-language");
  language.value = "en";
  let index = -1, target = null, saved = null, frame = 0;
  const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(schedule) : null;
  let observedViewport = null;

  function schedule() {
    if (index < 0 || frame) return;
    frame = requestAnimationFrame(() => { frame = 0; position(); });
  }
  function position() {
    if (index < 0) return;
    const visual = window.visualViewport;
    const viewport = {left:visual?.offsetLeft || 0, top:visual?.offsetTop || 0,
      width:visual?.width ?? innerWidth, height:visual?.height ?? innerHeight};
    // CSS viewport units still describe the layout viewport after pinch zoom.
    bubble.style.maxWidth = `${Math.max(0, viewport.width - 24)}px`;
    bubble.style.maxHeight = `${Math.max(0, viewport.height - 24)}px`;
    bubble.classList.toggle("tutorial-compact", viewport.height < 300);
    const raw = target.getBoundingClientRect();
    let rect = {left: Math.max(viewport.left, raw.left - 5), top: Math.max(viewport.top, raw.top - 5),
                right: Math.min(viewport.left + viewport.width, raw.right + 5),
                bottom: Math.min(viewport.top + viewport.height, raw.bottom + 5)};
    const scroll = target.closest(".control-scroll");
    if (scroll && getComputedStyle(scroll).overflowY !== "visible") {
      const clip = scroll.getBoundingClientRect();
      rect = {left: Math.max(rect.left, clip.left), top: Math.max(rect.top, clip.top),
              right: Math.min(rect.right, clip.right), bottom: Math.min(rect.bottom, clip.bottom)};
    }
    const visible = target.getClientRects().length && rect.right > rect.left && rect.bottom > rect.top;
    highlight.hidden = !visible;
    if (visible) Object.assign(highlight.style, {left: `${rect.left}px`, top: `${rect.top}px`,
      width: `${rect.right - rect.left}px`, height: `${rect.bottom - rect.top}px`});
    else rect = {left:viewport.left + viewport.width, right:viewport.left + viewport.width,
      top:viewport.top, bottom:viewport.top};
    const p = tutorialPosition(rect, bubble.getBoundingClientRect(), viewport);
    Object.assign(bubble.style, {left: `${p.left}px`, top: `${p.top}px`});
  }
  function selectTab(attribute, name) {
    if (name) document.querySelector(`[${attribute}="${name}"]`)?.click();
  }
  function show(nextIndex, focus = true) {
    index = nextIndex;
    const step = tutorialSteps[index], zh = language.value === "zh";
    const [title, description, trial] = step[zh ? "zh" : "en"];
    selectTab("data-main-tab", step.tab);
    selectTab("data-view-tab", step.view);
    target = get(step.target);
    for (let parent = target.parentElement; parent; parent = parent.parentElement) {
      if (parent.tagName === "DETAILS") parent.open = true;
    }
    bubble.hidden = false;
    bubble.lang = zh ? "zh-CN" : "en";
    const languageLabel = get("tutorial-language-label");
    languageLabel.textContent = zh ? "language" : "语言";
    languageLabel.lang = zh ? "en" : "zh-CN";
    bubble.dataset.step = String(index + 1);
    get("tutorial-title").textContent = title;
    get("tutorial-description").textContent = description;
    get("tutorial-try").textContent = `${zh ? "试一试：" : "Try it: "}${trial}`;
    bubble.querySelector("[aria-live]").scrollTop = 0;
    get("tutorial-progress").textContent = zh ? `${index + 1} / ${tutorialSteps.length} 步` : `Step ${index + 1} of ${tutorialSteps.length}`;
    get("tutorial-close").setAttribute("aria-label", zh ? "关闭引导" : "Close tutorial");
    get("tutorial-back").textContent = zh ? "上一步" : "Back";
    get("tutorial-back").disabled = index === 0;
    get("tutorial-next").textContent = index === tutorialSteps.length - 1 ? (zh ? "完成" : "Finish") : (zh ? "下一步" : "Next");
    get("tutorial-hint").textContent = zh ? "Esc 退出引导 · 气泡内 ← / → 切换步骤 · 功能快捷键在输入框外使用" : "Esc closes guide · ← / → inside guide change steps · App shortcuts work outside inputs";
    const shortcuts = get("tutorial-shortcuts"); shortcuts.replaceChildren();
    shortcuts.hidden = !step.keys?.length;
    for (const [key, en, chinese] of step.keys || []) {
      const kbd = document.createElement("kbd"); kbd.textContent = key;
      shortcuts.append(kbd, ` ${zh ? chinese : en}  `);
    }
    observer?.disconnect(); observer?.observe(target); observer?.observe(bubble);
    target.scrollIntoView({block: "center", inline: "nearest", behavior: "instant"});
    position(); schedule();
    if (focus) get("tutorial-next").focus({preventScroll: true});
  }
  function close() {
    if (index < 0) return;
    index = -1; bubble.hidden = true; highlight.hidden = true;
    start.setAttribute("aria-expanded", "false");
    observer?.disconnect(); cancelAnimationFrame(frame); frame = 0;
    observedViewport?.removeEventListener("resize", schedule);
    observedViewport?.removeEventListener("scroll", schedule);
    observedViewport = null;
    for (const [section, open] of saved.sections) section.open = open;
    selectTab("data-main-tab", saved.main); selectTab("data-view-tab", saved.view);
    document.querySelector(".control-scroll").scrollTop = saved.scroll;
    window.scrollTo({left: saved.x, top: saved.y, behavior: "instant"});
    start.focus({preventScroll: true});
  }
  start.addEventListener("click", () => {
    if (index >= 0 || start.disabled) return;
    saved = {sections: Array.from(document.querySelectorAll("details.section"), section => [section, section.open]),
      main: document.querySelector("[data-main-tab].active")?.dataset.mainTab,
      view: document.querySelector("[data-view-tab].active")?.dataset.viewTab,
      scroll: document.querySelector(".control-scroll").scrollTop, x: scrollX, y: scrollY};
    start.setAttribute("aria-expanded", "true");
    observedViewport = window.visualViewport || null;
    observedViewport?.addEventListener("resize", schedule);
    observedViewport?.addEventListener("scroll", schedule);
    show(0);
  });
  get("tutorial-close").addEventListener("click", close);
  get("tutorial-back").addEventListener("click", () => { if (index > 0) show(index - 1); });
  get("tutorial-next").addEventListener("click", () => { if (index === tutorialSteps.length - 1) close(); else if (index >= 0) show(index + 1); });
  language.addEventListener("change", () => { if (index >= 0) show(index, false); });
  document.addEventListener("keydown", event => {
    if (index < 0 || event.ctrlKey || event.metaKey || event.altKey || document.querySelector("dialog[open]")) return;
    if (event.key === "Escape") { event.preventDefault(); event.stopImmediatePropagation(); close(); }
    else if (bubble.contains(event.target) && !["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName)) {
      if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
        event.preventDefault(); event.stopImmediatePropagation();
        get(event.key === "ArrowRight" ? "tutorial-next" : "tutorial-back").click();
      }
    }
  }, true);
  document.addEventListener("scroll", schedule, true);
  document.addEventListener("click", schedule);
  window.addEventListener("resize", schedule);
})();
