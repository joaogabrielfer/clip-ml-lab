<script>
  import { api } from "../../lib/api.js";
  import { lab, PRESETS } from "./state.svelte.js";

  let titles = $state(
    "POR QUE SÓ QUEM TRABALHA PAGA IMPOSTO NA FONTE?\nANÁLISE DO IMPOSTO SOBRE LUCROS E DIVIDENDOS\n27,5% DE IMPOSTO NO SALÁRIO VS 0% NOS DIVIDENDOS: FAZ SENTIDO?",
  );
  let rows = $state([]);
  let busy = $state(false);
  let error = $state("");

  const usingPreset = $derived(!lab.transcript.trim() && !lab.subtitles);

  async function compare() {
    const list = titles.split("\n").map((t) => t.trim()).filter(Boolean);
    if (!list.length) return;
    busy = true;
    error = "";
    try {
      const tr = usingPreset ? PRESETS.debate.transcript : lab.transcript;
      const dur = usingPreset ? PRESETS.debate.duration : lab.duration;
      const r = await api.lab(list[0], tr, dur, usingPreset ? "" : lab.subtitles, list.slice(1));
      rows = [...r.results].sort((a, b) => b.viral_score_0_100 - a.viral_score_0_100 || b.raw_score - a.raw_score);
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }
</script>

<section class="tc">
  <p class="lede">
    Mesmo corte, títulos diferentes. A transcrição vem da aba Analisar corte
    {#if usingPreset}(vazia agora, então uso o exemplo “Debate concreto”){/if}. Um título por linha.
  </p>
  <label class="visually-hidden" for="tc-titles">Títulos candidatos</label>
  <textarea id="tc-titles" rows="5" bind:value={titles}></textarea>
  <button class="primary" onclick={compare} disabled={busy}>{busy ? "Comparando…" : "Comparar títulos"}</button>
  {#if error}<p class="warn">{error}</p>{/if}

  {#if rows.length}
    <ol class="rank">
      {#each rows as r, i}
        <li>
          <span class="pos">{i + 1}</span>
          <span class="t">{r.title}</span>
          <span class="s"><strong>{r.viral_score_0_100.toFixed(0)}</strong> faixa {r.tier}</span>
          <span class="o">{r.title_overlap != null ? `${Math.round(r.title_overlap * 100)}% na fala` : ""}</span>
          <span class="w">{r.editorial_warnings.length ? r.editorial_warnings.join("; ") : "sem avisos"}</span>
        </li>
      {/each}
    </ol>
    <p class="fine">Títulos muito parecidos empatam: o Sieve mede estilo e gancho, não o assunto. Para desempate semântico use o Prism Duel 1.0 (<code>scripts/judge_v3.py</code>) ou mande o par para a fila “Cortes” do Julgar.</p>
  {/if}
</section>

<style>
  .lede {
    color: var(--ink-2);
    max-width: 70ch;
    margin: 0 0 10px;
  }
  textarea {
    width: 100%;
    max-width: 760px;
    border: 1px solid var(--line);
    background: var(--paper-2);
    border-radius: var(--r-ctl);
    padding: 10px 12px;
    line-height: 1.6;
    display: block;
  }
  .primary {
    margin-top: 12px;
    background: var(--ink);
    color: var(--paper);
    border: 0;
    border-radius: var(--r-ctl);
    padding: 11px 18px;
    font-weight: 700;
  }
  .rank {
    list-style: none;
    padding: 0;
    margin: 22px 0 0;
    max-width: 900px;
  }
  .rank li {
    display: grid;
    grid-template-columns: 2rem minmax(0, 1fr) 8rem;
    grid-template-areas: "pos t s" "pos o w";
    gap: 2px 12px;
    padding: 12px 0;
    border-bottom: 1px solid var(--line);
  }
  .pos {
    grid-area: pos;
    font-size: var(--step-2);
    font-weight: 800;
    color: var(--ink-3);
  }
  .t {
    grid-area: t;
    font-weight: 700;
  }
  .s {
    grid-area: s;
    text-align: right;
  }
  .s strong {
    font-size: var(--step-2);
  }
  .o {
    grid-area: o;
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .w {
    grid-area: w;
    color: var(--ink-3);
    font-size: var(--step--1);
    text-align: right;
  }
  .warn {
    color: var(--warn);
  }
  .fine {
    color: var(--ink-3);
    font-size: var(--step--1);
    max-width: 70ch;
  }
  code {
    font-family: ui-monospace, monospace;
    font-size: 0.85em;
  }
  @media (max-width: 600px) {
    .rank li {
      grid-template-columns: 1.6rem minmax(0, 1fr);
      grid-template-areas: "pos t" "pos s" "pos o" "pos w";
    }
    .s,
    .w {
      text-align: left;
    }
  }
</style>
