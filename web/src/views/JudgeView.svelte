<script>
  import { onMount, tick, untrack } from "svelte";
  import { api, sessionId, device, outbox, newClientId } from "../lib/api.js";
  import { renderers } from "../lib/tasks.js";
  import ScaleBar from "../components/ScaleBar.svelte";
  import Lens from "../components/Lens.svelte";
  import EditSheet from "../components/EditSheet.svelte";
  import ReasonSheet from "../components/ReasonSheet.svelte";

  let { config, task = "", onProgress = () => {}, onTask = () => {} } = $props();

  const tasks = $derived(config.tasks.filter((t) => t.enabled).sort((a, b) => (a.order ?? 9) - (b.order ?? 9)));
  const taskId = $derived(tasks.some((t) => t.id === task) ? task : tasks[0]?.id);
  const tcfg = $derived(tasks.find((t) => t.id === taskId));

  let item = $state(null);
  let prefetched = null;
  let loading = $state(true);
  let empty = $state(false);
  let refilling = $state(false);
  let offline = $state(false);
  let flash = $state(""); // 'left' | 'right' | 'tie' | 'yes' | 'no' | 'maybe' | 'skip'
  let toast = $state("");
  let editing = $state(false);
  let asking = $state(false);
  let showExcerpt = $state(false);
  let undoStack = $state([]);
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

  async function fetchNext() {
    try {
      const r = await api.next(taskId);
      offline = false;
      if (r.empty) refilling = !!r.refilling;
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

  async function submit(body, flashKind, method) {
    if (!item || busy) return;
    busy = true;
    const current = item;
    const latency = Math.max(0, Math.round(performance.now() - shownAt - hiddenMs));
    flash = flashKind;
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
    await new Promise((r) => setTimeout(r, 170));
    const next = prefetched;
    prefetched = null;
    busy = false;
    show(next || (await fetchNext()));
    try {
      const res = await saving;
      undoStack = [...undoStack.slice(-19), res.judgment_id];
      onProgress(res.today);
      if (res.gate && res.gate.passed === false) toast = "Reescrita salva. Os filtros do Prism Reply marcaram: " + res.gate.reasons.join(", ");
    } catch (e) {
      if (e.offline) {
        outbox.add(payload);
        pending = outbox.size();
        toast = "Servidor fora do ar. Sua resposta ficou guardada neste aparelho e vai ser enviada quando ele voltar (./judge no PC).";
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
    if (r.last) onProgress(r.last.today);
    if (r.sent && !r.pending) toast = `Pronto: ${r.sent === 1 ? "1 resposta guardada foi salva" : r.sent + " respostas guardadas foram salvas"}.`;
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
    submit({ action: "judged", response: opt.key }, kind, method);
  }

  function act(id, method = "click") {
    if (id === "edit") {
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
      onProgress(r.today);
      if (r.item) {
        if (item) prefetched = item;
        show(r.item);
      }
      toast = "Desfeito. O julgamento anterior fica registrado como desfeito, não apagado.";
    } catch (e) {
      toast = `Não deu para desfazer: ${e.message}`;
    }
  }

  function saveReason(tags, note) {
    asking = false;
    submit({ action: "neither_good", extra: { reason_tags: tags, reason_text: note } }, "reject", "key");
  }

  function saveEdit(text, base) {
    editing = false;
    submit({ action: "edit", edited_text: text, edit_base: base }, "reject", "key");
  }

  function onKey(e) {
    if (editing || asking || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target instanceof HTMLElement && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
    const k = e.key.toLowerCase();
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
    if (e.pointerType === "mouse" || editing) return;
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
    const t = setTimeout(() => (toast = ""), 5200);
    return () => clearTimeout(t);
  });

  // While the server's pool keeper refills an empty queue, poll quietly and resume on its own.
  $effect(() => {
    if (!empty || !refilling) return;
    const t = setInterval(async () => {
      const next = await fetchNext();
      if (next) show(next);
    }, 20000);
    return () => clearInterval(t);
  });
</script>

<div class="tasks" role="tablist" aria-label="Tipo de julgamento">
  {#each tasks as t}
    <button role="tab" aria-selected={t.id === taskId} class:on={t.id === taskId} onclick={() => onTask(t.id)}>{t.short}</button>
  {/each}
</div>

<section class="stage" class:with-bar={!!item} aria-live="polite">
  {#if loading}
    <p class="quiet">Carregando…</p>
  {:else if offline && !item}
    <div class="empty">
      <h2>O servidor está fora do ar</h2>
      <p>No PC, rode <code>./judge --lan</code> na pasta do projeto. Esta tela volta sozinha{pending ? `, e ${pending === 1 ? "a resposta guardada é enviada" : `as ${pending} respostas guardadas são enviadas`}` : ""}.</p>
      <button class="ghost" onclick={loadTask}>Tentar agora</button>
    </div>
  {:else if empty}
    <div class="empty">
      <h2>Acabaram os itens desta fila</h2>
      {#if refilling}
        <p>Já estou gerando mais no seu computador (custo zero). Pode levar alguns minutos; esta tela volta sozinha.</p>
      {:else}
        <p>O reabastecimento automático está desligado. Reinicie com <code>./judge</code> ou rode:</p>
        <pre>python3 scripts/judge_pool.py --replies 20 --worth --clips 40</pre>
      {/if}
      <button class="ghost" onclick={loadTask}>Tentar agora</button>
    </div>
  {:else if item && R}
    <h1 class="prompt">{tcfg.prompt}</h1>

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
        <Lens letter="A" tone="a" state={flash === "left" ? "chosen" : flash === "right" ? "dim" : ""}>
          <Side side={item.payload.sides[leftSide]} />
        </Lens>
        <Lens letter="B" tone="b" state={flash === "right" ? "chosen" : flash === "left" ? "dim" : ""}>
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
    <ScaleBar format={fmt} {flash} onPick={(o) => pick(o, device() === "mobile" ? "tap" : "click")} />
    <div class="acts">
      {#each actions as a}
        <button class="act" onclick={() => act(a.id)}>{a.label} <kbd>{a.key.toUpperCase()}</kbd></button>
      {/each}
      <button class="act undo" onclick={undo} disabled={!undoStack.length}>Desfazer <kbd>Z</kbd></button>
    </div>
  </div>
{/if}

{#if editing && item}
  <EditSheet {item} {leftSide} {rightSide} onSave={saveEdit} onCancel={() => (editing = false)} />
{/if}

{#if asking && item}
  <ReasonSheet reasons={config.actions.neither_good?.reasons || []} onSave={saveReason} onCancel={() => (asking = false)} />
{/if}

{#if toast}
  <div class="toast" role="status">{toast}</div>
{/if}

<style>
  .tasks {
    display: flex;
    gap: 6px;
    margin: 10px 0 18px;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .tasks button {
    border: 1px solid var(--line);
    background: transparent;
    border-radius: 999px;
    padding: 7px 14px;
    color: var(--ink-2);
    white-space: nowrap;
    font-weight: 600;
  }
  .tasks button.on {
    background: var(--ink);
    color: var(--paper);
    border-color: var(--ink);
  }
  .stage {
    min-height: 0;
  }
  .lenses.rating {
    max-width: 760px;
    margin-top: 18px;
  }
  .prompt {
    font-size: var(--step-0);
    font-weight: 600;
    color: var(--ink-2);
    margin: 0 0 10px;
  }
  .lenses.pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-top: 18px;
  }
  .lenses {
    transition: opacity 0.16s ease, transform 0.16s ease;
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
    transform: translateX(-10px);
  }
  .lenses.flash-right {
    transform: translateX(10px);
  }
  .thumb {
    position: sticky;
    bottom: 0;
    z-index: 10;
    margin-top: 18px;
    padding: 12px 0 calc(12px + env(safe-area-inset-bottom));
    background: linear-gradient(to bottom, transparent, var(--paper) 14px);
  }
  .acts {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
  }
  .act {
    background: transparent;
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    padding: 7px 11px;
    color: var(--ink-2);
    display: inline-flex;
    gap: 8px;
    align-items: center;
    font-size: var(--step--1);
    font-weight: 600;
  }
  .act:hover {
    color: var(--ink);
    border-color: var(--ink-3);
  }
  .act.undo {
    margin-left: auto;
  }
  .act:disabled {
    opacity: 0.4;
    cursor: default;
  }
  .empty {
    max-width: 34rem;
    margin: 10vh auto 0;
  }
  .empty h2 {
    font-size: var(--step-2);
    margin: 0 0 8px;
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
  }
  .quiet {
    color: var(--ink-3);
  }
  .toast {
    position: fixed;
    left: 50%;
    bottom: calc(150px + env(safe-area-inset-bottom));
    transform: translateX(-50%);
    background: var(--ink);
    color: var(--paper);
    padding: 10px 16px;
    border-radius: var(--r-ctl);
    max-width: min(92vw, 34rem);
    font-size: var(--step--1);
    z-index: 40;
  }
  @media (max-width: 760px) {
    .lenses.pair {
      grid-template-columns: 1fr;
      gap: 10px;
    }
    .acts {
      gap: 5px;
    }
    .act {
      padding: 8px 10px;
    }
    .act.undo {
      margin-left: 0;
    }
  }
</style>
