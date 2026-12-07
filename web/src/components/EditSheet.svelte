<script>
  import { onMount, untrack } from "svelte";
  import { api } from "../lib/api.js";

  // Owner rewrites the reply -> stored as a gold SFT example (Prism Reply gates are shown, never blocking).
  let { item, leftSide, rightSide, startBlank = false, onSave, onCancel } = $props();

  const init = untrack(() => ({
    single: !!item.shown_side,
    side: startBlank ? null : item.shown_side || leftSide,
    sides: item.payload.sides || {},
  }));
  const single = init.single;
  let base = $state(init.side);
  let text = $state(init.side ? init.sides[init.side]?.text || "" : "");
  let showExcerpt = $state(false);
  let gate = $state(null);
  let area;

  const n = $derived(text.trim().length);
  const lengthState = $derived(n >= 20 && n <= 85 ? "ideal" : n >= 20 && n <= 140 ? "ok" : "bad");
  const meterPct = $derived(Math.min(100, Math.round((n / 140) * 100)));

  const GATE_LABELS = {
    too_short: "curta demais (<20)",
    too_long: "longa demais (>140)",
    more_than_2_sentences: "mais de 2 frases",
    ai_cliche: "clichê de IA",
    formal_punctuation_dash_or_semicolon: "travessão ou ponto e vírgula",
    excessive_exclamation: "muitas exclamações",
    too_many_emojis: "mais de 1 emoji",
    hashtag_or_mention: "hashtag ou @menção",
    url: "link não permitido",
    persona_speaks_as_speaker: "falou como se fosse quem está no vídeo",
    aggressive_or_lecturing: "tom agressivo ou sermão",
    insults_speaker: "diminuiu quem fala no vídeo",
    generic_template: "pergunta genérica de modelo",
    mocking_laughter_on_criticism: "risada em crítica",
    laughter_on_question: "risada em dúvida",
    concedes_criticism_premise: "concordou com a crítica",
    invented_number: "número não citado no corte",
    timecode_unverifiable: "minuto/tempo sem verificação",
    name_not_in_clip: "nome fora do corte",
    quote_not_in_transcript: "citação fora do corte",
    attributed_claim_not_in_transcript: "atribuição fora do trecho",
    first_person_plural_page_voice: "evite 'a gente'/'nós' com a voz da página",
    first_person_possessive_page_voice: "evite 'meu'/'minha'",
    page_political_stance: "posição política na voz da página",
    ungrounded_claim: "afirmação fora do corte",
    parrots_comment: "repetiu demais o comentário",
    near_duplicate_of_recent_reply: "muito parecida com resposta recente",
  };

  function explainReason(r) {
    const [code, detail] = String(r).split(":", 2);
    const baseTxt = GATE_LABELS[code] || code;
    return detail && !["too_short", "too_long"].includes(code) ? `${baseTxt} (${detail})` : baseTxt;
  }

  function from(side) {
    base = side;
    text = side ? item.payload.sides?.[side]?.text || "" : "";
    area?.focus();
    setTimeout(() => area?.setSelectionRange(text.length, text.length), 0);
  }

  let timer;
  $effect(() => {
    const t = text;
    const b = base;
    clearTimeout(timer);
    if (t.trim().length < 5) {
      gate = null;
      return;
    }
    timer = setTimeout(async () => {
      try {
        gate = await api.checkReply(item.item_id, t, b);
      } catch {
        gate = null;
      }
    }, 420);
  });

  function onKey(e) {
    if (e.key === "Escape") {
      e.preventDefault();
      return onCancel();
    }
    if (e.key === "Enter" && !e.shiftKey && n > 0) {
      e.preventDefault();
      return onSave(text.trim(), base);
    }
  }

  onMount(() => {
    area?.focus();
    area?.setSelectionRange(text.length, text.length);
  });
</script>

<div class="scrim" onclick={onCancel} aria-hidden="true"></div>
<div class="sheet" role="dialog" aria-modal="true" aria-labelledby="edit-title" onkeydown={onKey} tabindex="-1">
  <div class="head">
    <h2 id="edit-title">Reescrever resposta</h2>
    <span class="gold-pill">Exemplo ouro</span>
  </div>
  <p class="sub">Fica salva para ensinar seu tom ao Prism Reply. Nada é postado.</p>

  <div class="ctx-box">
    <div class="ctx-top">
      <span class="clip">{item.payload.clip_title || "sem título"}</span>
      {#if item.payload.excerpt}
        <button class="peek" type="button" onclick={() => (showExcerpt = !showExcerpt)}>
          {showExcerpt ? "Esconder trecho" : "Ver trecho"}
        </button>
      {/if}
    </div>
    <p class="comment">“{item.payload.comment}”</p>
    {#if showExcerpt && item.payload.excerpt}
      <p class="excerpt">{item.payload.excerpt}</p>
    {/if}
  </div>

  {#if !single}
    <div class="from" role="group" aria-label="Começar a partir de">
      <button type="button" class:on={!base} onclick={() => from(null)}>Em branco</button>
      <button type="button" class:on={base === leftSide} onclick={() => from(leftSide)}>Partir de A</button>
      <button type="button" class:on={base === rightSide} onclick={() => from(rightSide)}>Partir de B</button>
    </div>
  {/if}

  <label class="visually-hidden" for="edit-text">Sua resposta</label>
  <textarea
    id="edit-text"
    bind:this={area}
    bind:value={text}
    rows="2"
    maxlength="300"
    placeholder="como você responderia no celular? (ex.: curto, direto, 20 a 85 caracteres)"
  ></textarea>

  <div class="meter-track" aria-hidden="true">
    <div class="meter-fill {lengthState}" style="width: {meterPct}%"></div>
  </div>

  <div class="meta">
    <span class={lengthState}>{n} caracteres {lengthState === "ideal" ? "· tamanho ideal" : "(ideal: 20 a 85, máx. 140)"}</span>
    {#if gate && gate.passed === true}
      <span class="okay">✓ Passa nos filtros</span>
    {:else if gate && gate.passed === false}
      <span class="warn">Aviso: {gate.reasons.map(explainReason).join(" · ")}</span>
    {/if}
  </div>

  <div class="row">
    <button type="button" class="cancel" onclick={onCancel}>Cancelar <kbd>Esc</kbd></button>
    <button type="button" class="save" disabled={!n} onclick={() => onSave(text.trim(), base)}>Salvar reescrita <kbd>↵</kbd></button>
  </div>
</div>

<style>
  .scrim {
    position: fixed;
    inset: 0;
    background: color-mix(in srgb, var(--ink) 38%, transparent);
    z-index: 50;
  }
  .sheet {
    position: fixed;
    z-index: 51;
    left: 50%;
    top: 8vh;
    transform: translateX(-50%);
    width: min(660px, calc(100vw - 32px));
    max-height: 86vh;
    overflow-y: auto;
    background: var(--paper);
    border-radius: var(--r-lens);
    padding: 20px 22px 18px;
    border: 1px solid var(--line);
    box-shadow: var(--shadow-sheet);
    outline: none;
  }
  .head {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  h2 {
    margin: 0;
    font-size: var(--step-2);
  }
  .gold-pill {
    font-size: 0.74rem;
    font-weight: 750;
    padding: 2px 9px;
    border-radius: 999px;
    background: var(--ok-soft);
    color: var(--ok);
  }
  .sub {
    margin: 3px 0 12px;
    color: var(--ink-2);
    font-size: var(--step--1);
  }
  .ctx-box {
    background: var(--paper-2);
    border: 1px solid var(--line);
    border-radius: var(--r-ctl);
    padding: 10px 12px;
    margin-bottom: 12px;
  }
  .ctx-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 4px;
  }
  .clip {
    font-size: 0.78rem;
    color: var(--ink-3);
    font-weight: 650;
  }
  .peek {
    background: transparent;
    border: 0;
    padding: 0;
    color: var(--a);
    font-size: 0.78rem;
    font-weight: 700;
    text-decoration: underline;
    text-underline-offset: 2px;
    white-space: nowrap;
  }
  .comment {
    margin: 0;
    font-weight: 650;
    line-height: 1.35;
    white-space: pre-line;
  }
  .excerpt {
    margin: 8px 0 0;
    padding-top: 8px;
    border-top: 1px solid var(--line);
    font-size: var(--step--1);
    color: var(--ink-2);
    line-height: 1.45;
    max-height: 8em;
    overflow-y: auto;
  }
  .from {
    display: flex;
    gap: 6px;
    margin-bottom: 8px;
    flex-wrap: wrap;
  }
  .from button {
    border: 1px solid var(--line);
    background: var(--paper-2);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: var(--step--1);
    font-weight: 650;
    color: var(--ink-2);
  }
  .from button.on {
    border-color: var(--ink);
    background: var(--ink);
    color: var(--paper);
  }
  textarea {
    width: 100%;
    border: 1.5px solid var(--line);
    border-radius: var(--r-ctl);
    background: var(--paper-2);
    padding: 12px;
    font-size: var(--step-1);
    line-height: 1.4;
    resize: vertical;
  }
  textarea:focus {
    border-color: var(--focus);
  }
  .meter-track {
    height: 4px;
    background: var(--paper-3);
    border-radius: 99px;
    margin-top: 8px;
    overflow: hidden;
  }
  .meter-fill {
    height: 100%;
    transition: width 0.12s ease, background-color 0.15s ease;
  }
  .meter-fill.ideal {
    background: var(--ok);
  }
  .meter-fill.ok {
    background: var(--a);
  }
  .meter-fill.bad {
    background: var(--warn);
  }
  .meta {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    font-size: var(--step--1);
    color: var(--ink-2);
    margin: 8px 0 14px;
  }
  .ideal,
  .okay {
    color: var(--ok);
    font-weight: 650;
  }
  .bad,
  .warn {
    color: var(--warn);
  }
  .row {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
  }
  .row button {
    border-radius: var(--r-ctl);
    padding: 10px 16px;
    font-weight: 700;
    display: inline-flex;
    gap: 8px;
    align-items: center;
  }
  .cancel {
    background: transparent;
    border: 1px solid var(--line);
  }
  .save {
    background: var(--ink);
    color: var(--paper);
    border: 1px solid var(--ink);
  }
  .save:disabled {
    opacity: 0.4;
  }
  @media (max-width: 760px) {
    .sheet {
      top: auto;
      bottom: 0;
      border-radius: var(--r-lens) var(--r-lens) 0 0;
      width: 100vw;
      max-height: 92vh;
      padding-bottom: calc(18px + env(safe-area-inset-bottom));
    }
    .row button {
      flex: 1;
      justify-content: center;
      min-height: 48px;
    }
  }
</style>
