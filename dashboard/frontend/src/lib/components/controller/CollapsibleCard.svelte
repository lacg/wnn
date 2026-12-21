<script lang="ts">
	// A card whose body folds away under its title. `startOpen` only sets the first state; the user's click wins after that.
	export let title: string
	export let summary: string = ''
	export let startOpen: boolean = true

	/** null = untouched; bind it to remember the fold while the card is off the page. */
	export let toggled: boolean | null = null

	$: open = toggled ?? startOpen
</script>

<div class="card">
	<button class="head" class:open aria-expanded={open} on:click={() => toggled = !open}>
		<span class="arrow">{open ? '▾' : '▸'}</span>
		<span class="card-title">{title}</span>
		<span class="summary">{summary}</span>
	</button>
	{#if open}
		<slot />
	{/if}
</div>

<style>
	.head {
		display: flex;
		align-items: center;
		gap: 0.6rem;
		width: 100%;
		padding: 0;
		border: none;
		background: none;
		color: var(--text-primary);
		font: inherit;
		text-align: left;
		cursor: pointer;
	}

	.head.open {
		margin-bottom: 1rem;
		padding-bottom: 0.5rem;
		border-bottom: 1px solid var(--border);
	}

	.arrow {
		font-size: 1.6rem;
		line-height: 1;
		color: var(--text-secondary);
	}

	.summary {
		margin-left: auto;
		font-size: 1rem;
		color: var(--text-secondary);
	}
</style>
