<script>
  import { go } from "../lib/route.svelte.js";
  import Analyzer from "./lab/Analyzer.svelte";
  import TitleCompare from "./lab/TitleCompare.svelte";
  import Models from "./lab/Models.svelte";

  let { tab = "" } = $props();
  const tabs = [
    { id: "corte", label: "Analisar corte" },
    { id: "titulos", label: "Comparar títulos" },
    { id: "modelos", label: "Modelos" },
  ];
  const current = $derived(tabs.some((t) => t.id === tab) ? tab : "corte");
</script>

<div class="intro">
  <h1>Bancada</h1>
  <p>
    O antigo pré-avaliador de cortes, agora com o Lume Bateia 1.3 (o mesmo código da linha de comando). Roda nesta máquina: o vídeo nunca sai do
    navegador, e só título e transcrição vão para o servidor local.
  </p>
</div>

<div class="tabs" role="tablist" aria-label="Ferramentas da bancada">
  {#each tabs as t}
    <button role="tab" aria-selected={current === t.id} class:on={current === t.id} onclick={() => go("bancada", t.id)}>{t.label}</button>
  {/each}
</div>

{#if current === "titulos"}
  <TitleCompare />
{:else if current === "modelos"}
  <Models />
{:else}
  <Analyzer />
{/if}

<style>
  .intro {
    margin: 18px 0 6px;
  }
  h1 {
    font-size: var(--step-3);
    margin: 0 0 4px;
  }
  .intro p {
    color: var(--ink-2);
    max-width: 70ch;
    margin: 0;
  }
  .tabs {
    display: flex;
    gap: 4px;
    border-bottom: 1px solid var(--line);
    margin: 16px 0 22px;
    overflow-x: auto;
  }
  .tabs button {
    background: none;
    border: 0;
    border-bottom: 3px solid transparent;
    padding: 9px 12px;
    font-weight: 650;
    color: var(--ink-2);
    white-space: nowrap;
  }
  .tabs button.on {
    color: var(--ink);
    border-bottom-color: var(--ink);
  }
</style>
