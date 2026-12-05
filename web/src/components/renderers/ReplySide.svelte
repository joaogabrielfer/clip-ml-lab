<script>
  let { side } = $props();
</script>

<p class="reply">{side?.text}</p>

<style>
  .reply {
    margin: 0;
    font-size: var(--step-2);
    line-height: 1.35;
    font-weight: 500;
    overflow-wrap: anywhere;
  }
  @media (max-width: 760px) {
    .reply {
      font-size: var(--step-1);
    }
  }
</style>
