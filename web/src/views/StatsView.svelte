<script>
  import { onMount } from "svelte";
  import qrcode from "qrcode-generator";
  import { api } from "../lib/api.js";
  import IntervalBar from "../components/IntervalBar.svelte";

  let { config } = $props();
  let s = $state(null);
  let history = $state([]);
  let lan = $state(null);
  let error = $state("");
  let updating = $state(false);
  let copied = $state(false);

  async function copyLan() {
    if (!lan?.url) return;
    try {
      await navigator.clipboard.writeText(lan.url);
      copied = true;
      setTimeout(() => (copied = false), 2200);
    } catch {
      /* ignore */
    }
  }

  const pct = (x) => (x === null || x === undefined ? "–" : `${Math.round(x * 100)}%`);
  const ms = (x) => (x == null ? "–" : `${(x / 1000).toFixed(1)} s`);
  const fmtLabel = (id) => config.formats[id]?.label || id;
  const actionLabel = (id) => (id === "judged" ? "Julgados" : config.actions[id]?.label || id);

  async function load() {
    try {
      [s, history, lan] = await Promise.all([api.stats(), api.weights().then((r) => r.history), api.lan().catch(() => null)]);
    } catch (e) {
      error = e.message;
    }
  }

  async function recompute() {
    updating = true;
    try {
      await api.updateWeights();
      await load();
    } finally {
      updating = false;
    }
  }

  onMount(load);

  const qrSvg = $derived.by(() => {
    if (!lan?.url) return "";
    const q = qrcode(0, "M");
    q.addData(lan.url);
    q.make();
    return q.createSvgTag({ cellSize: 4, margin: 2, scalable: true });
  });

  const versions = $derived.by(() => {
    const m = new Map();
    for (const r of history) {
      if (r.level !== "all") continue;
      if (!m.has(r.version_id)) m.set(r.version_id, { id: r.version_id, at: r.created_at_utc, rows: [] });
      m.get(r.version_id).rows.push(r);
    }
    return [...m.values()].slice(0, 8);
  });

  function weightNote(t) {
    const n = t.outcome_accuracy.n || 0;
    if (!n) return `Ainda no valor inicial (${t.prior_weight.toFixed(2)}): nenhum resultado real amadureceu para comparar.`;
    const w = t.weight.all ?? t.prior_weight;
    const dir = w > t.prior_weight + 0.02 ? "subiu" : w < t.prior_weight - 0.02 ? "caiu" : "ficou perto do inicial";
    return `Comparado com ${n.toFixed(n % 1 ? 1 : 0)} resultados reais, o peso ${dir}.`;
  }
</script>

{#if error}
  <p class="err">Não carregou os números: {error}</p>
{:else if !s}
  <p class="quiet">Carregando…</p>
{:else}
  <section class="head">
    <div>
      <p class="big"><strong>{s.today}</strong> de {s.daily_target} hoje</p>
      <p class="sub">{s.total} julgamentos no total. Sequência de {s.streak_days} {s.streak_days === 1 ? "dia" : "dias"}.</p>
    </div>
    <div class="ver">
      <p>
        Pesos <strong>{s.weight_version}</strong>
        {#if s.keeper?.running}
          · <span class="live-gen">gerando novos rascunhos…</span>
        {:else if s.keeper?.last}
          · fila atualizada às {s.keeper.last}
        {/if}
      </p>
      <button onclick={recompute} disabled={updating}>{updating ? "Recalculando…" : "Recalcular com resultados reais"}</button>
    </div>
  </section>

  <p class="lede">
    Seu julgamento é um sinal, não a verdade. Views reais e respostas reais nos comentários decidem. Cada tipo de julgamento tem um peso que
    começa num valor inicial e sobe ou desce conforme seus palpites batem com o que aconteceu de fato.
  </p>

  {#each s.tasks as t}
    <section class="task">
      <h2>{t.label}</h2>
      <div class="grid">
        <dl>
          <dt>Julgados</dt>
          <dd><strong>{t.n_total}</strong> ({t.n_today} hoje)</dd>
          <dt>Fila restante</dt>
          <dd>{t.pool_open} de {t.pool_total}</dd>
          <dt>Ações</dt>
          <dd class="acts">
            {#each Object.entries(t.actions) as [a, n]}<span>{actionLabel(a)} {n}</span>{/each}
          </dd>
        </dl>

        <div class="metric">
          <h3>Peso atual <strong>{(t.weight.all ?? t.prior_weight).toFixed(2)}</strong></h3>
          <p class="note">{weightNote(t)}</p>
          {#if Object.keys(t.weight).length > 1}
            <p class="levels">
              {#each Object.entries(t.weight).filter(([l]) => l !== "all") as [lvl, w]}
                <span>{{ strong: "certeza forte", weak: "certeza leve", unspecified: "sem intensidade", yes: "sim", no: "não", all_posted: "respostas postadas" }[lvl] || lvl}: {w.toFixed(2)}</span>
              {/each}
            </p>
          {/if}
        </div>

        <div class="metric">
          <h3>Acerto contra o resultado real</h3>
          {#if t.outcome_accuracy.n}
            <p class="val">{pct(t.outcome_accuracy.raw)} <span>em {Math.round(t.outcome_accuracy.n)} itens, estimativa {pct(t.outcome_accuracy.posterior)} ({pct(t.outcome_accuracy.ci[0])} a {pct(t.outcome_accuracy.ci[1])})</span></p>
            <IntervalBar value={t.outcome_accuracy.posterior} lo={t.outcome_accuracy.ci[0]} hi={t.outcome_accuracy.ci[1]} label="Acerto estimado com intervalo de 95%" />
            {#if Object.keys(t.outcome_accuracy.by_source || {}).length}
              <p class="levels">
                {#each Object.entries(t.outcome_accuracy.by_source) as [src, v]}
                  <span>{{ own_known: "seus cortes", public_known: "cortes públicos", scout_pending: "candidatos" }[src] || src}: {v.k} de {v.n}</span>
                {/each}
              </p>
            {/if}
          {:else}
            <p class="note">Sem resultado maduro ainda.{t.task_type === "reply_ab" ? " Precisa de respostas postadas com resultado de 72 h, inclusive algumas que você não preferiu." : ""}</p>
          {/if}
        </div>

        <div class="metric">
          <h3>Consistência</h3>
          {#if t.consistency.n}
            <p class="val">{pct(t.consistency.agreement)} <span>iguais em {t.consistency.n} repetições com lados trocados</span></p>
          {:else}
            <p class="note">Cerca de 1 em 20 itens volta com os lados trocados. Nenhuma repetição ainda.</p>
          {/if}
          {#if t.position_bias.n}
            <h3 class="mt">Escolheu o lado A (esquerda ou topo)</h3>
            <p class="val">{pct(t.position_bias.left_rate)} <span>de {t.position_bias.n} escolhas</span></p>
            <IntervalBar value={t.position_bias.left_rate} lo={t.position_bias.ci[0]} hi={t.position_bias.ci[1]} tone="a" label="Taxa de escolha do lado A" />
          {/if}
          {#if t.latency.median_ms}
            <p class="note">Tempo mediano {ms(t.latency.median_ms)}. {pct(t.latency.fast_share)} abaixo de {(config.fast_latency_ms / 1000).toFixed(1)} s (esses valem menos).</p>
          {/if}
        </div>
      </div>

      {#if t.formats.length > 1 || t.formats.some((f) => f.n)}
        <table>
          <caption>Formatos em teste</caption>
          <thead>
            <tr><th>Formato</th><th>Fatia</th><th>Itens</th><th>Decididos</th><th>Decisões por minuto</th><th>Tempo mediano</th><th>Repetições iguais</th></tr>
          </thead>
          <tbody>
            {#each t.formats as f}
              <tr>
                <td>{fmtLabel(f.format)}</td>
                <td>{pct(f.share)}</td>
                <td>{f.n}</td>
                <td>{pct(f.decisive_rate)}</td>
                <td>{f.decisive_per_min ?? "–"}</td>
                <td>{ms(f.median_latency_ms)}</td>
                <td>{f.repeat_n ? `${pct(f.repeat_agreement)} (${f.repeat_n})` : "–"}</td>
              </tr>
            {/each}
          </tbody>
        </table>
      {/if}
    </section>
  {/each}

  <section class="task">
    <h2>Histórico de pesos</h2>
    <p class="note">Uma versão nova é gravada sempre que a evidência muda. Cada linha guarda n, acerto e intervalo.</p>
    <div class="scroll">
      <table>
        <thead><tr><th>Versão</th><th>Quando</th>{#each config.tasks as t}<th>{t.short}</th>{/each}</tr></thead>
        <tbody>
          {#each versions as v}
            <tr>
              <td>{v.id}</td>
              <td>{new Date(v.at).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" })}</td>
              {#each config.tasks as t}
                {@const r = v.rows.find((x) => x.task_type === t.id)}
                <td>{r ? `${r.weight.toFixed(2)} (n ${Math.round(r.n)})` : "–"}</td>
              {/each}
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  </section>

  <section class="task phone">
    <h2>Abrir no celular</h2>
    {#if lan?.url}
      <div class="phone-row">
        <div class="qr">{@html qrSvg}</div>
        <div>
          <p class="note">Aponte a câmera do celular (mesmo Wi-Fi) ou copie o link abaixo:</p>
          <p class="lan-code"><code>{lan.url}</code></p>
          <button class="copy-btn" onclick={copyLan}>{copied ? "Link copiado ✓" : "Copiar link"}</button>
        </div>
      </div>
    {:else}
      <p class="note">Reinicie o servidor com <code>./judge --lan</code> e volte aqui para ver o QR code.</p>
    {/if}
  </section>
{/if}

<style>
  .head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 16px;
    align-items: end;
    margin: 18px 0 8px;
  }
  .big {
    margin: 0;
    font-size: var(--step-3);
    line-height: 1.1;
  }
  .big strong {
    font-size: var(--step-5);
    font-weight: 800;
  }
  .sub,
  .note {
    color: var(--ink-2);
    font-size: var(--step--1);
    margin: 4px 0 0;
    max-width: 62ch;
  }
  .ver {
    text-align: right;
    font-size: var(--step--1);
    color: var(--ink-2);
  }
  .ver p {
    margin: 0 0 6px;
  }
  .ver button {
    border: 1px solid var(--ink);
    background: transparent;
    border-radius: var(--r-ctl);
    padding: 7px 12px;
    font-weight: 650;
  }
  .lede {
    max-width: 68ch;
    color: var(--ink-2);
    margin: 10px 0 8px;
  }
  .task {
    border-top: 1px solid var(--line);
    padding: 22px 0 10px;
    margin-top: 18px;
  }
  h2 {
    font-size: var(--step-2);
    margin: 0 0 14px;
  }
  h3 {
    font-size: var(--step--1);
    font-weight: 700;
    color: var(--ink-2);
    margin: 0 0 6px;
  }
  h3 strong {
    color: var(--ink);
    font-size: var(--step-2);
    margin-left: 6px;
  }
  .mt {
    margin-top: 14px;
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 22px;
  }
  dl {
    margin: 0;
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 6px 12px;
    font-size: var(--step--1);
    align-content: start;
  }
  dt {
    color: var(--ink-2);
  }
  dd {
    margin: 0;
  }
  .acts {
    display: flex;
    flex-wrap: wrap;
    gap: 2px 10px;
  }
  .val {
    margin: 0 0 6px;
    font-size: var(--step-2);
    font-weight: 750;
  }
  .val span {
    font-size: var(--step--1);
    font-weight: 400;
    color: var(--ink-2);
  }
  .levels {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 12px;
    font-size: var(--step--1);
    color: var(--ink-2);
    margin: 8px 0 0;
  }
  table {
    border-collapse: collapse;
    margin-top: 18px;
    font-size: var(--step--1);
    width: 100%;
  }
  caption {
    text-align: left;
    font-weight: 700;
    color: var(--ink-2);
    padding-bottom: 6px;
  }
  th,
  td {
    text-align: left;
    padding: 6px 10px 6px 0;
    border-bottom: 1px solid var(--line);
    white-space: nowrap;
  }
  th {
    color: var(--ink-2);
    font-weight: 600;
  }
  .scroll {
    overflow-x: auto;
  }
  .qr {
    width: 170px;
    flex-shrink: 0;
    background: #fff;
    border-radius: 10px;
    padding: 6px;
  }
  .phone-row {
    display: flex;
    flex-wrap: wrap;
    gap: 18px;
    align-items: center;
  }
  .lan-code {
    margin: 8px 0 10px;
  }
  .copy-btn {
    border: 1px solid var(--ink);
    background: transparent;
    border-radius: var(--r-ctl);
    padding: 7px 13px;
    font-weight: 650;
    font-size: var(--step--1);
  }
  .live-gen {
    color: var(--ok);
    font-weight: 700;
  }
  code {
    font-family: ui-monospace, monospace;
    font-size: 0.85em;
    overflow-wrap: anywhere;
  }
  .err,
  .quiet {
    color: var(--ink-2);
    margin-top: 10vh;
  }
  @media (max-width: 960px) {
    .grid {
      grid-template-columns: 1fr 1fr;
    }
  }
  @media (max-width: 600px) {
    .grid {
      grid-template-columns: 1fr;
      gap: 18px;
    }
    .ver {
      text-align: left;
    }
    table {
      display: block;
      overflow-x: auto;
    }
  }
</style>
