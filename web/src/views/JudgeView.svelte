<script>
  import { onMount, tick, untrack } from "svelte";
  import { api, sessionId, device, outbox, newClientId } from "../lib/api.js";
  import { renderers } from "../lib/tasks.js";
  import ScaleBar from "../components/ScaleBar.svelte";
  import Lens from "../components/Lens.svelte";
  import EditSheet from "../components/EditSheet.svelte";
  import ReasonSheet from "../components/ReasonSheet.svelte";

  let {
    config,
    task = "",
    poolOpen = {},
    keeperRunning = false,
    onProgress = () => {},
    onPoolSync = () => {},
    onTask = () => {},
  } = $props();

  const tasks = $derived(config.tasks.filter((t) => t.enabled).sort((a, b) => (a.order ?? 9) - (b.order ?? 9)));
  const taskId = $derived(tasks.some((t) => t.id === task) ? task : tasks[0]?.id);
  const tcfg = $derived(tasks.find((t) => t.id === taskId));
  const otherOpenTasks = $derived(tasks.filter((t) => t.id !== taskId && (poolOpen[t.id] || 0) > 0));

  let item = $state(null);
  let prefetched = null;
  let loading = $state(true);
  let empty = $state(false);
  let refilling = $state(false);
  let offline = $state(false);
  let flash = $state(""); // 'left' | 'right' | 'tie' | 'yes' | 'no' | 'maybe' | 'skip' | 'reject' | 'rate'
  let pickedKey = $state("");
  let toast = $state("");
  let editing = $state(false);
  let editStartBlank = $state(false);
  let asking = $state(false);
  let showHelp = $state(false);
  let showExcerpt = $state(false);
  let undoStack = $state([]);
  let sessionCount = $state(0);
  let sessionLatencies = $state([]);
  let busy = false;

  // latency: visible time only (hidden tab time is subtracted)
  let shownAt = 0;
  let hiddenMs = 0;
  let hiddenSince = 0;

  const fmt = $derived(item ? config.formats[item.format] : null);
  const leftSide = $derived(item?.left_is || "a");
  const rightSide = $derived(leftSide === "a" ? "b" : "a");
  const R = $derived(item ? renderers[item.renderer] : null);
  const actions = $derived((tcfg?.actions || []).map((id) => ({ id, ...config.actions[id] })));
  const avgSec = $derived.by(() => {
    if (!sessionLatencies.length) return null;
    const sum = sessionLatencies.reduce((a, b) => a + b, 0);
    return (sum / sessionLatencies.length / 1000).toFixed(1);
  });

  async function fetchNext() {
    try {
      const r = await api.next(taskId);
      offline = false;
      if (r.empty) {
        refilling = !!r.refilling;
        if (r.pool_open || r.keeper_running !== undefined) onPoolSync(r.pool_open, r.keeper_running);
      }
      return r.empty ? null : r;
    } catch (e) {
      if (e.offline) {
        offline = true;
        waitForServer();
        return null;
      }
      toast = `Não consegui buscar o próximo: ${e.message}`;
      return null;
    }
  }

  async function show(next) {
    item = next;
    empty = !next;
    loading = false;
    showExcerpt = false;
    flash = "";
    pickedKey = "";
    await tick();
    requestAnimationFrame(() => {
      shownAt = performance.now();
      hiddenMs = 0;
    });
    if (next && !prefetched) fetchNext().then((p) => (prefetched = p && p.item_id !== item?.item_id ? p : null));
  }

  async function loadTask() {
    loading = true;
    prefetched = null;
    item = null;
    await show(await fetchNext());
  }

  $effect(() => {
    taskId; // reload when the task changes
    untrack(() => loadTask());
  });

  function onVisibility() {
    if (document.hidden) hiddenSince = performance.now();
    else if (hiddenSince) {
      hiddenMs += performance.now() - hiddenSince;
      hiddenSince = 0;
    }
  }

  async function submit(body, flashKind, method, keyUsed = "") {
    if (!item || busy) return;
    busy = true;
    const current = item;
    const latency = Math.max(0, Math.round(performance.now() - shownAt - hiddenMs));
    flash = flashKind;
    pickedKey = keyUsed;
    const payload = {
      item_id: current.item_id,
      format: current.format,
      left_is: current.left_is,
      shown_side: current.shown_side,
      is_repeat: current.is_repeat,
      repeat_of: current.repeat_of,
      served_at_utc: current.served_at_utc,
      latency_ms: latency,
      device: device(),
      input_method: method,
      session_id: sessionId,
      client_id: newClientId(),
      ...body,
    };
    const saving = api.judge(payload);
    saving.catch(() => {}); // handled below; avoids an unhandled rejection while the flash plays

    // If marking no_reply, drop prefetched sibling pair for the same comment (server closes all siblings).
    if (body.action === "no_reply" && prefetched?.payload?.comment && prefetched.payload.comment === current.payload?.comment) {
      prefetched = null;
    }

    await new Promise((r) => setTimeout(r, 150));
    const next = prefetched;
    prefetched = null;
    busy = false;
    if (body.action !== "skip") {
      sessionCount += 1;
      if (latency > 300 && latency < 60000) sessionLatencies = [...sessionLatencies.slice(-19), latency];
    }
    show(next || (await fetchNext()));
    try {
      const res = await saving;
      undoStack = [...undoStack.slice(-19), res.judgment_id];
      onProgress(res.today, res.pool_open, res.keeper_running);
      if (body.action === "edit") {
        toast =
          res.gate && res.gate.passed === false
            ? "Reescrita ouro salva (aviso dos filtros: " + res.gate.reasons.join(", ") + ")."
            : "Reescrita ouro salva — os próximos rascunhos já aprendem com ela.";
      }
    } catch (e) {
      if (e.offline) {
        outbox.add(payload);
        pending = outbox.size();
        toast = "Servidor fora do ar. Sua resposta ficou guardada neste aparelho e será enviada quando ele voltar.";
        waitForServer();
        return;
      }
      toast = `Não salvou (${e.message}). O item voltou para a tela.`;
      prefetched = item;
      show(current);
    }
  }

  // Re-send judgments kept while the server was down, then resume the queue.
  let pending = $state(outbox.size());
  let retryTimer = null;
  async function flushOutbox() {
    if (!outbox.size()) return;
    const r = await outbox.flush();
    pending = r.pending;
    if (r.last) onProgress(r.last.today, r.last.pool_open, r.last.keeper_running);
    if (r.sent && !r.pending)
      toast = `Pronto: ${r.sent === 1 ? "1 resposta guardada foi salva" : r.sent + " respostas guardadas foram salvas"}.`;
  }
  function waitForServer() {
    clearInterval(retryTimer);
    retryTimer = setInterval(async () => {
      await flushOutbox();
      if (pending) return;
      clearInterval(retryTimer);
      if (!item) show(await fetchNext());
    }, 8000);
  }
  onMount(() => {
    flushOutbox().then(() => pending && waitForServer());
    const online = () => flushOutbox();
    window.addEventListener("online", online);
    return () => {
      window.removeEventListener("online", online);
      clearInterval(retryTimer);
    };
  });

  function pick(opt, method = "click") {
    if (!fmt) return;
    let kind = "tie";
    if (fmt.kind === "pairwise") kind = opt.value < 0 ? "left" : opt.value > 0 ? "right" : "tie";
    else if (fmt.kind === "label") kind = opt.choice;
    else kind = "rate";
    submit({ action: "judged", response: opt.key }, kind, method, opt.key);
  }

  function pickSide(side, strong = false) {
    if (!fmt || fmt.kind !== "pairwise") return;
    const sign = side === "left" ? -1 : 1;
    const want = sign * (strong && fmt.options.length > 3 ? 2 : 1);
    const opt = fmt.options.find((x) => x.value === want) || fmt.options.find((x) => Math.sign(x.value) === sign);
    if (opt) pick(opt, device() === "mobile" ? "tap" : "click");
  }

  function act(id, method = "click") {
    if (id === "edit") {
      editStartBlank = false;
      editing = true;
      return;
    }
    if (config.actions[id]?.asks_reason) {
      asking = true;
      return;
    }
    submit({ action: id }, id === "skip" ? "skip" : "reject", method);
  }

  async function undo() {
    const jid = undoStack.at(-1);
    if (!jid || busy) return;
    try {
      const r = await api.undo(jid);
      undoStack = undoStack.slice(0, -1);
      sessionCount = Math.max(0, sessionCount - 1);
      onProgress(r.today);
      if (r.item) {
        if (item) prefetched = item;
        show(r.item);
      }
      toast = "Desfeito. O julgamento anterior fica marcado como desfeito, sem apagar o histórico.";
    } catch (e) {
      toast = `Não deu para desfazer: ${e.message}`;
    }
  }

  function saveReason(tags, note) {
    asking = false;
    submit({ action: "neither_good", extra: { reason_tags: tags, reason_text: note } }, "reject", "key");
  }

  function pivotReasonToEdit() {
    asking = false;
    editStartBlank = true;
    editing = true;
  }

  function saveEdit(text, base) {
    editing = false;
    editStartBlank = false;
    submit({ action: "edit", edited_text: text, edit_base: base }, "reject", "key");
  }

  function onKey(e) {
    if (editing || asking || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target instanceof HTMLElement && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (showHelp) {
      if (e.key === "Escape" || e.key === "?") {
        e.preventDefault();
        showHelp = false;
      }
      return;
    }
    if (e.key === "?") {
      e.preventDefault();
      showHelp = true;
      return;
    }
    const k = e.key.toLowerCase();
    if (k === "t" && item?.payload?.excerpt) {
      e.preventDefault();
      showExcerpt = !showExcerpt;
      return;
    }
    if (k === "z" || k === "backspace") {
      e.preventDefault();
      return undo();
    }
    if (!item || !fmt) return;
    const opt = fmt.options.find((o) => o.key === e.key);
    if (opt) {
      e.preventDefault();
      return pick(opt, "key");
    }
    if (fmt.kind === "pairwise" && (k === "arrowleft" || k === "arrowright")) {
      const strong = e.shiftKey && fmt.options.length > 3;
      const want = (k === "arrowleft" ? -1 : 1) * (strong ? 2 : 1);
      const o = fmt.options.find((x) => x.value === want) || fmt.options.find((x) => Math.sign(x.value) === Math.sign(want));
      if (o) {
        e.preventDefault();
        return pick(o, "key");
      }
    }
    if (fmt.kind === "label") {
      const dir = { arrowright: "right", arrowleft: "left", arrowup: "up" }[k];
      const o = dir && fmt.options.find((x) => x.swipe === dir);
      if (o) {
        e.preventDefault();
        return pick(o, "key");
      }
    }
    const a = actions.find((x) => x.key === k);
    if (a) {
      e.preventDefault();
      act(a.id, "key");
    }
  }

  // Swipe: labels follow option.swipe (right = sim, left = não, up = talvez); pairwise swipe-left = pular.
  let drag = $state({ x: 0, y: 0, active: false });
  let start = null;
  function pDown(e) {
    if (e.pointerType === "mouse" || editing || asking) return;
    start = { x: e.clientX, y: e.clientY };
  }
  function pMove(e) {
    if (!start) return;
    const dx = e.clientX - start.x;
    const dy = e.clientY - start.y;
    if (!drag.active && Math.abs(dx) > 14 && Math.abs(dx) > 1.6 * Math.abs(dy)) drag.active = true;
    if (!drag.active && fmt?.kind === "label" && dy < -24 && Math.abs(dy) > 1.6 * Math.abs(dx)) drag.active = true;
    if (drag.active) drag = { x: dx, y: Math.min(0, dy), active: true };
  }
  function pUp() {
    if (!start) return;
    const { x, y, active } = drag;
    start = null;
    drag = { x: 0, y: 0, active: false };
    if (!active || !fmt) return;
    let dir = null;
    if (Math.abs(x) > 90) dir = x > 0 ? "right" : "left";
    else if (y < -90) dir = "up";
    if (!dir) return;
    if (fmt.kind === "label") {
      const o = fmt.options.find((q) => q.swipe === dir);
      if (o) pick(o, "swipe");
    } else if (dir === "left" && actions.some((a) => a.id === "skip")) act("skip", "swipe");
  }
  const swipeHint = $derived.by(() => {
    if (!drag.active || fmt?.kind !== "label") return "";
    if (drag.x > 50) return "yes";
    if (drag.x < -50) return "no";
    if (drag.y < -50) return "maybe";
    return "";
  });

  onMount(() => {
    window.addEventListener("keydown", onKey);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  });

  $effect(() => {
    if (!toast) return;
    const t = setTimeout(() => (toast = ""), 4600);
    return () => clearTimeout(t);
  });

  // While the server's pool keeper refills an empty queue, poll quietly and resume on its own.
  $effect(() => {
    if (!empty || !refilling) return;
    const t = setInterval(async () => {
      const next = await fetchNext();
      if (next) show(next);
    }, 15000);
    return () => clearInterval(t);
  });
</script>

<div class="subbar">
  <div class="tasks" role="tablist" aria-label="Tipo de julgamento">
    {#each tasks as t}
      {@const openN = poolOpen[t.id]}
      <button role="tab" aria-selected={t.id === taskId} class:on={t.id === taskId} onclick={() => onTask(t.id)}>
        <span>{t.short}</span>
        {#if openN !== undefined}
          <span class="cnt">{openN}</span>
        {/if}
        {#if t.id === "reply_ab" && keeperRunning}
          <span class="pulse" title="Gerando novos rascunhos em segundo plano" aria-label="Gerando mais"></span>
        {/if}
      </button>
    {/each}
  </div>

  <div class="pace">
    {#if pending > 0}
      <button class="pending-pill" onclick={flushOutbox} title="Tentar reenviar respostas guardadas">
        {pending} {pending === 1 ? "guardada" : "guardadas"}
      </button>
    {/if}
    {#if sessionCount > 0}
      <span class="pace-txt">
        sessão <strong>{sessionCount}</strong>{#if avgSec}&nbsp;· {avgSec} s/item{/if}
      </span>
    {/if}
    <button class="help-btn" onclick={() => (showHelp = !showHelp)} title="Atalhos de teclado (?)" aria-label="Atalhos de teclado">?</button>
  </div>
</div>

<section class="stage" class:with-bar={!!item} aria-live="polite">
  {#if loading}
    <div class="skeleton" aria-busy="true">
      <div class="sk-line short"></div>
      <div class="sk-line big"></div>
      <div class="sk-grid">
        <div class="sk-box"></div>
        <div class="sk-box"></div>
      </div>
    </div>
  {:else if offline && !item}
    <div class="empty">
      <h2>Servidor fora do ar</h2>
      <p>No PC, rode <code>./judge --lan</code> na pasta do projeto. Esta tela reconecta sozinha{pending ? ` e envia ${pending === 1 ? "a resposta guardada" : `as ${pending} respostas guardadas`}` : ""}.</p>
      <button class="ghost" onclick={loadTask}>Tentar agora</button>
    </div>
  {:else if empty}
    <div class="empty">
      <h2>Fila zerada em “{tcfg?.short}”</h2>
      {#if refilling}
        <p>
          <span class="pulse inline"></span>
          Gerando novos rascunhos com <code>gemma2:9b</code> em segundo plano (custo zero). Novos pares entram aqui a cada ~2 minutos.
        </p>
      {:else}
        <p>O reabastecimento automático está desligado. Reinicie com <code>./judge</code> ou rode:</p>
        <pre>python3 scripts/judge_pool.py --replies 10 --worth --clips 40</pre>
      {/if}
      {#if otherOpenTasks.length}
        <div class="jump-row">
          <span class="jump-lbl">Enquanto gera, continue em:</span>
          {#each otherOpenTasks as ot}
            <button class="jump" onclick={() => onTask(ot.id)}>
              {ot.short} <span>{poolOpen[ot.id]}</span>
            </button>
          {/each}
        </div>
      {/if}
      <button class="ghost" onclick={loadTask}>Verificar agora</button>
    </div>
  {:else if item && R}
    <div class="prompt-row">
      <h1 class="prompt">{tcfg.prompt}</h1>
      {#if fmt?.kind === "rating"}
        <span class="fmt-pill">Nota individual</span>
      {/if}
    </div>

    {#if R.context}
      {@const Ctx = R.context}
      <Ctx payload={item.payload} bind:showExcerpt />
    {/if}

    <div
      class="lenses {fmt.kind === 'rating' ? 'rating' : item.layout}"
      class:flash-left={flash === "left"}
      class:flash-right={flash === "right"}
      class:flash-tie={flash === "tie"}
      class:out={flash !== ""}
      onpointerdown={pDown}
      onpointermove={pMove}
      onpointerup={pUp}
      onpointercancel={pUp}
      style="--dx: {drag.x}px; --dy: {drag.y}px"
      class:dragging={drag.active}
      data-hint={swipeHint}
    >
      {#if item.layout === "pair" && fmt.kind !== "rating"}
        {@const Side = R.side}
        <Lens
          letter="A"
          tone="a"
          interactive
          onPick={(strong) => pickSide("left", strong)}
          state={flash === "left" ? "chosen" : flash === "right" ? "dim" : ""}
        >
          <Side side={item.payload.sides[leftSide]} />
        </Lens>
        <Lens
          letter="B"
          tone="b"
          interactive
          onPick={(strong) => pickSide("right", strong)}
          state={flash === "right" ? "chosen" : flash === "left" ? "dim" : ""}
        >
          <Side side={item.payload.sides[rightSide]} />
        </Lens>
      {:else if item.layout === "pair"}
        {@const Side = R.side}
        <Lens letter="" tone="n" wide>
          <Side side={item.payload.sides[item.shown_side || "a"]} />
        </Lens>
      {:else if R.single}
        {@const Single = R.single}
        <Single payload={item.payload} hint={swipeHint} />
      {/if}
    </div>
  {/if}
</section>

{#if item && fmt}
  <div class="thumb">
    <ScaleBar format={fmt} {flash} {pickedKey} onPick={(o) => pick(o, device() === "mobile" ? "tap" : "click")} />
    <div class="acts">
      {#each actions as a}
        <button
          class="act"
          class:act-gold={a.id === "edit"}
          onclick={() => act(a.id)}
        >
          {a.label} <kbd>{a.key.toUpperCase()}</kbd>
        </button>
      {/each}
      <button class="act undo" onclick={undo} disabled={!undoStack.length}>Desfazer <kbd>Z</kbd></button>
    </div>
  </div>
{/if}

{#if editing && item}
  <EditSheet
    {item}
    {leftSide}
    {rightSide}
    startBlank={editStartBlank}
    onSave={saveEdit}
    onCancel={() => {
      editing = false;
      editStartBlank = false;
    }}
  />
{/if}

{#if asking && item}
  <ReasonSheet
    reasons={config.actions.neither_good?.reasons || []}
    {item}
    {leftSide}
    {rightSide}
    onSave={saveReason}
    onRewrite={pivotReasonToEdit}
    onCancel={() => (asking = false)}
  />
{/if}

{#if showHelp}
  <div class="scrim" onclick={() => (showHelp = false)} aria-hidden="true"></div>
  <div class="help-sheet" role="dialog" aria-modal="true" aria-labelledby="help-title">
    <h2 id="help-title">Atalhos de teclado</h2>
    <dl class="keys">
      <dt><kbd>1</kbd>–<kbd>5</kbd></dt><dd>Escolher na escala (ou clicar direto no cartão A / B; Shift+clique = escolha forte)</dd>
      <dt><kbd>←</kbd> <kbd>→</kbd></dt><dd>Escolher A ou B (com Shift = Muito A / Muito B); em “Vale responder?”: Não / Sim / ↑ Talvez</dd>
      <dt><kbd>T</kbd></dt><dd>Abrir ou esconder o trecho da transcrição do corte</dd>
      <dt><kbd>N</kbd></dt><dd>Nenhuma presta (abre motivos rápidos)</dd>
      <dt><kbd>X</kbd></dt><dd>Não responderia (fecha automaticamente outros pares desse mesmo comentário)</dd>
      <dt><kbd>E</kbd></dt><dd>Reescrever resposta (vira exemplo ouro de treino)</dd>
      <dt><kbd>S</kbd></dt><dd>Pular sem registrar</dd>
      <dt><kbd>Z</kbd></dt><dd>Desfazer o último julgamento</dd>
    </dl>
    <div class="help-foot">
      <button class="ghost" onclick={() => (showHelp = false)}>Fechar <kbd>Esc</kbd></button>
    </div>
  </div>
{/if}

{#if toast}
  <div class="toast" role="status">{toast}</div>
{/if}

<style>
  .subbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 8px 0 14px;
    flex-wrap: wrap;
  }
  .tasks {
    display: flex;
    gap: 6px;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .tasks button {
    border: 1px solid var(--line);
    background: var(--paper-2);
    border-radius: 999px;
    padding: 6px 13px;
    color: var(--ink-2);
    white-space: nowrap;
    font-weight: 650;
    font-size: var(--step--1);
    display: inline-flex;
    align-items: center;
    gap: 7px;
    transition: background-color 0.12s ease, color 0.12s ease, border-color 0.12s ease;
  }
  .tasks button .cnt {
    font-size: 0.78rem;
    opacity: 0.78;
    font-weight: 700;
  }
  .tasks button.on {
    background: var(--ink);
    color: var(--paper);
    border-color: var(--ink);
  }
  .pulse {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: var(--ok);
    display: inline-block;
    animation: pulse 1.6s ease-in-out infinite;
  }
  .pulse.inline {
    margin-right: 6px;
    vertical-align: middle;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(0.8); }
  }
  .pace {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: var(--step--1);
    color: var(--ink-3);
  }
  .pace-txt strong {
    color: var(--ink);
  }
  .pending-pill {
    border: 1px solid color-mix(in srgb, var(--warn) 45%, transparent);
    background: var(--warn-soft);
    color: var(--warn);
    border-radius: 999px;
    padding: 4px 10px;
    font-size: 0.78rem;
    font-weight: 700;
  }
  .help-btn {
    width: 28px;
    height: 28px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: var(--paper-2);
    color: var(--ink-2);
    font-weight: 800;
    font-size: 0.82rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }
  .help-btn:hover {
    color: var(--ink);
    border-color: var(--ink-3);
  }
  @media (pointer: coarse) {
    .help-btn {
      display: none;
    }
  }
  .stage {
    min-height: 0;
  }
  .prompt-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 8px;
  }
  .prompt {
    font-size: var(--step--1);
    font-weight: 650;
    color: var(--ink-2);
    margin: 0;
  }
  .fmt-pill {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--paper-3);
    color: var(--ink-2);
  }
  .lenses.rating {
    max-width: 760px;
    margin-top: 14px;
  }
  .lenses.pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 16px;
  }
  .lenses {
    transition: opacity 0.14s ease, transform 0.14s ease;
    touch-action: pan-y;
  }
  .lenses.dragging {
    transition: none;
    transform: translate(var(--dx), var(--dy)) rotate(calc(var(--dx) / 40 * 1deg));
  }
  .lenses.out {
    opacity: 0.35;
  }
  .lenses.flash-left {
    transform: translateX(-8px);
  }
  .lenses.flash-right {
    transform: translateX(8px);
  }
  .thumb {
    position: sticky;
    bottom: 0;
    z-index: 10;
    margin-top: 16px;
    padding: 12px 0 calc(12px + env(safe-area-inset-bottom));
    background: linear-gradient(to bottom, transparent, color-mix(in srgb, var(--paper) 92%, transparent) 16px, var(--paper) 34px);
    backdrop-filter: blur(8px);
  }
  .acts {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 9px;
  }
  .act {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    padding: 7px 12px;
    color: var(--ink-2);
    display: inline-flex;
    gap: 7px;
    align-items: center;
    font-size: var(--step--1);
    font-weight: 650;
    transition: color 0.12s ease, border-color 0.12s ease, background-color 0.12s ease;
  }
  .act:hover {
    color: var(--ink);
    border-color: var(--ink-3);
  }
  .act.act-gold {
    border-color: color-mix(in srgb, var(--ok) 45%, var(--line));
    color: var(--ok);
    background: color-mix(in srgb, var(--ok-soft) 50%, var(--paper-2));
  }
  .act.act-gold:hover {
    border-color: var(--ok);
    background: var(--ok-soft);
  }
  .act.undo {
    margin-left: auto;
  }
  .act:disabled {
    opacity: 0.38;
    cursor: default;
  }
  .skeleton {
    margin-top: 22px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .sk-line,
  .sk-box {
    background: var(--paper-3);
    border-radius: var(--r-ctl);
    opacity: 0.7;
  }
  .sk-line.short {
    width: 30%;
    height: 16px;
  }
  .sk-line.big {
    width: 70%;
    height: 44px;
  }
  .sk-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }
  .sk-box {
    height: 120px;
    border-radius: var(--r-lens);
  }
  .empty {
    max-width: 36rem;
    margin: 8vh auto 0;
  }
  .empty h2 {
    font-size: var(--step-2);
    margin: 0 0 8px;
  }
  .jump-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin: 16px 0 14px;
  }
  .jump-lbl {
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .jump {
    border: 1px solid var(--ink);
    background: var(--ink);
    color: var(--paper);
    border-radius: 999px;
    padding: 7px 14px;
    font-weight: 700;
    font-size: var(--step--1);
    display: inline-flex;
    gap: 7px;
    align-items: center;
  }
  .jump span {
    opacity: 0.75;
    font-size: 0.85em;
  }
  pre {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    padding: 10px 12px;
    overflow-x: auto;
    font-size: var(--step--1);
  }
  .ghost {
    border: 1px solid var(--ink);
    background: transparent;
    border-radius: var(--r-ctl);
    padding: 8px 14px;
    font-weight: 650;
    display: inline-flex;
    gap: 8px;
    align-items: center;
  }
  .scrim {
    position: fixed;
    inset: 0;
    background: color-mix(in srgb, var(--ink) 35%, transparent);
    z-index: 50;
  }
  .help-sheet {
    position: fixed;
    z-index: 51;
    left: 50%;
    top: 14vh;
    transform: translateX(-50%);
    width: min(560px, calc(100vw - 32px));
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: var(--r-lens);
    padding: 20px 22px;
    box-shadow: var(--shadow-sheet);
  }
  .help-sheet h2 {
    margin: 0 0 12px;
    font-size: var(--step-2);
  }
  .keys {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 9px 14px;
    margin: 0;
    font-size: var(--step--1);
    align-items: center;
  }
  .keys dt {
    display: flex;
    gap: 4px;
  }
  .keys dd {
    margin: 0;
    color: var(--ink-2);
  }
  .help-foot {
    display: flex;
    justify-content: flex-end;
    margin-top: 16px;
  }
  .toast {
    position: fixed;
    left: 50%;
    bottom: calc(152px + env(safe-area-inset-bottom));
    transform: translateX(-50%);
    background: var(--ink);
    color: var(--paper);
    padding: 10px 16px;
    border-radius: var(--r-ctl);
    max-width: min(92vw, 34rem);
    font-size: var(--step--1);
    z-index: 40;
    box-shadow: var(--shadow-sheet);
  }
  @media (max-width: 760px) {
    .subbar {
      margin: 6px 0 10px;
    }
    .lenses.pair,
    .sk-grid {
      grid-template-columns: 1fr;
      gap: 9px;
    }
    .acts {
      gap: 5px;
    }
    .act {
      padding: 8px 10px;
      min-height: 40px;
    }
    .act.undo {
      margin-left: 0;
    }
  }
</style>
