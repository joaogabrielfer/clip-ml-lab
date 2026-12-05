<script>
  import { api } from "../../lib/api.js";
  import { lab, PRESETS, FEATURE_LABELS } from "./state.svelte.js";

  let videoEl = $state(null);
  let videoUrl = $state("");

  const bucket = (d) => (d < 35 ? "menos de 35 s" : d < 60 ? "35 a 59 s" : d <= 90 ? "60 a 90 s" : "mais de 90 s");

  async function analyze() {
    if (!lab.title.trim() && !lab.transcript.trim()) return;
    lab.busy = true;
    lab.error = "";
    try {
      const r = await api.lab(lab.title, lab.transcript, lab.duration, lab.subtitles);
      lab.result = { ...r.results[0], tier_stats: r.tier_stats };
    } catch (e) {
      lab.error = e.message;
    } finally {
      lab.busy = false;
    }
  }

  function preset(p) {
    Object.assign(lab, { title: p.title, transcript: p.transcript, duration: p.duration, subtitles: "", subName: "" });
    analyze();
  }

  async function onSubs(file) {
    if (!file) return;
    lab.subtitles = await file.text();
    lab.subName = file.name;
    lab.transcript = "";
    analyze();
  }

  // Video stays in the browser: duration, 9:16 check and opening silence via Web Audio. Nothing is uploaded or saved.
  async function onVideo(file) {
    if (!file) return;
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    videoUrl = URL.createObjectURL(file);
    lab.video = { name: file.name, duration: null, width: null, height: null, silence: null };
    try {
      const buf = await file.arrayBuffer();
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const audio = await ctx.decodeAudioData(buf.slice(0));
      const data = audio.getChannelData(0);
      const sr = audio.sampleRate;
      const win = Math.floor(sr * 0.05);
      const max = Math.min(data.length, sr * 3);
      let silence = 0;
      for (let i = 0; i < max; i += win) {
        let sum = 0;
        const end = Math.min(i + win, max);
        for (let j = i; j < end; j++) sum += data[j] * data[j];
        if (Math.sqrt(sum / Math.max(1, end - i)) > 0.015) break;
        silence += 0.05;
      }
      lab.video.silence = +silence.toFixed(2);
      ctx.close();
    } catch {
      lab.video.silence = null;
    }
  }

  function onMeta() {
    if (!videoEl || !lab.video) return;
    lab.video.duration = +videoEl.duration.toFixed(1);
    lab.video.width = videoEl.videoWidth;
    lab.video.height = videoEl.videoHeight;
    lab.duration = lab.video.duration;
  }

  const r = $derived(lab.result);
  const stats = $derived(r?.tier_stats?.[r?.tier]);
  const maxAbs = $derived(r ? Math.max(0.004, ...r.contributions.map((c) => Math.abs(c.contrib))) : 1);
  const browserWarnings = $derived.by(() => {
    const w = [];
    const v = lab.video;
    if (!v) return w;
    if (v.width && v.height && v.height <= v.width) w.push(`O vídeo não é vertical (${v.width}×${v.height}).`);
    if (v.silence !== null && v.silence > 0.7) w.push(`Começa com cerca de ${v.silence.toFixed(1)} s de quase silêncio. Corte o respiro inicial.`);
    return w;
  });
  const tierText = {
    A: "Forte candidato. Priorize na edição.",
    B: "Candidato médio. Vale publicar ou apertar o gancho dos 3 primeiros segundos.",
    C: "Alcance previsto baixo. Descarte ou recorte o gancho antes de gastar tempo de render.",
  };
</script>

<div class="cols">
  <section class="form" aria-label="Entrada">
    <div class="presets">
      <span>Exemplos</span>
      {#each Object.values(PRESETS) as p}
        <button onclick={() => preset(p)}>{p.label}</button>
      {/each}
    </div>

    <label for="lab-title">Título ou gancho da capa</label>
    <input id="lab-title" bind:value={lab.title} placeholder="ex.: QUEM LUCRA COM O SUS FRACO?" />

    <div class="row">
      <div>
        <label for="lab-dur">Duração (s)</label>
        <input id="lab-dur" type="number" min="5" max="600" step="0.5" bind:value={lab.duration} />
      </div>
      <div class="files">
        <label class="file">
          <input type="file" accept=".srt,.vtt,.txt" onchange={(e) => onSubs(e.currentTarget.files?.[0])} />
          <span>{lab.subName || "Legenda .srt / .vtt"}</span>
        </label>
        <label class="file">
          <input type="file" accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm" onchange={(e) => onVideo(e.currentTarget.files?.[0])} />
          <span>{lab.video?.name || "Vídeo (fica no navegador)"}</span>
        </label>
      </div>
    </div>

    {#if videoUrl}
      <video bind:this={videoEl} src={videoUrl} onloadedmetadata={onMeta} controls playsinline muted></video>
    {/if}

    <label for="lab-tr">Transcrição falada</label>
    <textarea id="lab-tr" rows="7" bind:value={lab.transcript} placeholder={lab.subName ? "Usando a legenda carregada" : "Cole a transcrição do corte"}></textarea>

    <div class="actions">
      <button class="primary" onclick={analyze} disabled={lab.busy}>{lab.busy ? "Analisando…" : "Analisar corte"}</button>
    </div>
    {#if lab.error}<p class="warn">{lab.error}</p>{/if}
  </section>

  <section class="out" aria-live="polite" aria-label="Resultado">
    {#if !r}
      <p class="quiet">Escolha um exemplo ou cole título e transcrição. O Prism Sieve 1.2 dá uma nota de 0 a 100 calibrada fora da amostra e mostra o que puxou a nota.</p>
    {:else}
      <div class="score">
        <p class="num"><strong>{r.viral_score_0_100.toFixed(0)}</strong><span>de 100</span></p>
        <div>
          <p class="tier">Faixa {r.tier}</p>
          <p class="tdesc">{tierText[r.tier]}</p>
          {#if stats}
            <p class="tstats">Na validação fora da amostra, cortes nesta faixa tiveram mediana de {stats.median_views.toLocaleString("pt-BR")} views e {Math.round(stats.hit_rate_ge_1k * 100)}% passaram de mil ({stats.n_clips} cortes).</p>
          {/if}
        </div>
      </div>
      <p class="chips">
        <span>{bucket(r.duration_sec)}</span>
        {#if r.pace_wps}<span>{r.pace_wps.toFixed(1)} palavras/s</span>{/if}
        {#if r.title_overlap !== null && r.title_overlap !== undefined}<span>{Math.round(r.title_overlap * 100)}% do título aparece na fala</span>{/if}
        {#if lab.video?.width}<span>{lab.video.width}×{lab.video.height}</span>{/if}
      </p>

      <h3>O que puxou a nota</h3>
      <ul class="drivers">
        {#each [...r.contributions].sort((a, b) => b.contrib - a.contrib) as c}
          <li>
            <span class="dn">{FEATURE_LABELS[c.name] || c.name}</span>
            <span class="track">
              <span class="mid"></span>
              <span class="bar" class:neg={c.contrib < 0} style="width: {(Math.abs(c.contrib) / maxAbs) * 50}%"></span>
            </span>
            <span class="dv">{c.contrib >= 0 ? "+" : "−"}{Math.abs(c.contrib * 1000).toFixed(1)}</span>
          </li>
        {/each}
      </ul>

      <h3>Avisos editoriais</h3>
      {#if r.editorial_warnings.length || browserWarnings.length}
        <ul class="warns">
          {#each [...r.editorial_warnings, ...browserWarnings] as w}<li>{w}</li>{/each}
        </ul>
      {:else}
        <p class="ok">Sem avisos: abertura limpa, ritmo legível e título ancorado na fala.</p>
      {/if}
      <p class="fine">Para a nota do campeão Prism Oracle 2.0 (GPU, ~0,25 s): <code>.venv/bin/python scripts/score_v2_0.py --title "…" --transcript-file corte.txt --duration {Math.round(lab.duration)}</code></p>
    {/if}
  </section>
</div>

<style>
  .cols {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 36px;
  }
  label {
    display: block;
    font-weight: 650;
    font-size: var(--step--1);
    margin: 14px 0 5px;
  }
  input:not([type="file"]),
  textarea {
    width: 100%;
    border: 1px solid var(--line);
    background: var(--paper-2);
    border-radius: var(--r-ctl);
    padding: 10px 12px;
  }
  textarea {
    resize: vertical;
    line-height: 1.5;
  }
  .row {
    display: grid;
    grid-template-columns: 110px 1fr;
    gap: 14px;
    align-items: end;
  }
  .files {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .file {
    margin: 0;
    flex: 1;
    min-width: 150px;
    border: 1px dashed var(--ink-3);
    border-radius: var(--r-ctl);
    padding: 10px 12px;
    font-weight: 600;
    color: var(--ink-2);
    cursor: pointer;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .file input {
    position: absolute;
    opacity: 0;
    width: 1px;
    height: 1px;
  }
  .file:focus-within {
    outline: 3px solid var(--focus);
  }
  video {
    width: 100%;
    max-height: 260px;
    margin-top: 12px;
    border-radius: var(--r-ctl);
    background: #000;
  }
  .presets {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }
  .presets span {
    font-size: var(--step--1);
    color: var(--ink-3);
    margin-right: 4px;
  }
  .presets button {
    border: 1px solid var(--line);
    background: transparent;
    border-radius: 999px;
    padding: 5px 11px;
    font-size: var(--step--1);
    font-weight: 600;
  }
  .actions {
    margin-top: 14px;
  }
  .primary {
    background: var(--ink);
    color: var(--paper);
    border: 0;
    border-radius: var(--r-ctl);
    padding: 11px 18px;
    font-weight: 700;
  }
  .score {
    display: flex;
    gap: 22px;
    align-items: flex-start;
  }
  .num {
    margin: 0;
    display: flex;
    flex-direction: column;
    line-height: 1;
  }
  .num strong {
    font-size: 4.6rem;
    font-weight: 800;
    letter-spacing: -0.03em;
  }
  .num span {
    color: var(--ink-3);
    font-size: var(--step--1);
    margin-top: 4px;
  }
  .tier {
    font-size: var(--step-2);
    font-weight: 800;
    margin: 6px 0 2px;
  }
  .tdesc,
  .tstats {
    margin: 0 0 6px;
    color: var(--ink-2);
    max-width: 46ch;
  }
  .tstats {
    font-size: var(--step--1);
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 14px 0 0;
  }
  .chips span {
    background: var(--paper-3);
    border-radius: 999px;
    padding: 3px 10px;
    font-size: var(--step--1);
  }
  h3 {
    font-size: var(--step-0);
    margin: 22px 0 8px;
  }
  .drivers {
    list-style: none;
    padding: 0;
    margin: 0;
    display: grid;
    gap: 5px;
  }
  .drivers li {
    display: grid;
    grid-template-columns: 13.5rem 1fr 3.2rem;
    gap: 10px;
    align-items: center;
    font-size: var(--step--1);
  }
  .track {
    position: relative;
    height: 10px;
  }
  .mid {
    position: absolute;
    left: 50%;
    top: -3px;
    bottom: -3px;
    width: 1px;
    background: var(--ink-3);
  }
  .bar {
    position: absolute;
    left: 50%;
    height: 100%;
    background: var(--ink);
    border-radius: 0 3px 3px 0;
  }
  .bar.neg {
    left: auto;
    right: 50%;
    background: transparent;
    border: 1.5px solid var(--ink-2);
    border-radius: 3px 0 0 3px;
  }
  .dv {
    text-align: right;
    color: var(--ink-2);
  }
  .warns {
    margin: 0;
    padding-left: 1.1em;
  }
  .warns li {
    margin-bottom: 4px;
  }
  .warn {
    color: var(--warn);
  }
  .ok {
    color: var(--ok);
    margin: 0;
  }
  .quiet {
    color: var(--ink-2);
    max-width: 48ch;
  }
  .fine {
    font-size: var(--step--1);
    color: var(--ink-3);
    margin-top: 20px;
  }
  code {
    font-family: ui-monospace, monospace;
    font-size: 0.85em;
    overflow-wrap: anywhere;
  }
  @media (max-width: 860px) {
    .cols {
      grid-template-columns: 1fr;
      gap: 26px;
    }
    .drivers li {
      grid-template-columns: 9.5rem 1fr 2.8rem;
    }
  }
</style>
