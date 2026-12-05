<script lang="ts">
	// Who / what of a controller experiment: story, log tag, prereg, parent,
	// ABI, status, and the arms with their hypotheses.
	import type { Flow } from '$lib/types'
	import { controllerParams, displayStatus } from '$lib/controller'
	import { getStatusColor } from '$lib/statusColors'
	import ControllerArmsList from './ControllerArmsList.svelte'

	export let flow: Flow

	$: p = controllerParams(flow)
	$: status = displayStatus(flow)

	$: facts = [
		{ label: 'Story', value: p.story || '-' },
		{ label: 'Log tag', value: p.log_tag || p.import_key || '-' },
		{ label: 'Prereg', value: p.prereg || '-' },
		{ label: 'Parent arm', value: p.parent_arm || '-' },
		{ label: 'ABI', value: p.abi === null || p.abi === undefined ? '-' : String(p.abi) },
		{ label: 'Seeds', value: (p.seeds ?? []).map((s) => `s${s}`).join(' ') || '-' },
	]
</script>

<div class="card">
	<div class="card-header">
		<span class="card-title">Controller experiment</span>
		<div class="badges">
			{#if p.imported}
				<span class="badge imported" title="Mirrored from runs.log / the run registry; not runnable from the dashboard">imported snapshot</span>
			{/if}
			<span class="badge" style="background: {getStatusColor(status)}">{status}</span>
		</div>
	</div>

	{#if flow.status_message}
		<p class="status-message">{flow.status_message}</p>
	{/if}

	<dl class="facts">
		{#each facts as f}
			<div class="fact">
				<dt>{f.label}</dt>
				<dd>{f.value}</dd>
			</div>
		{/each}
	</dl>

	<ControllerArmsList arms={p.arms ?? []} />
</div>

<style>
	.badges {
		display: flex;
		gap: 0.5rem;
		align-items: center;
	}

	.badge {
		font-size: 1rem;
		padding: 0.15rem 0.6rem;
		border-radius: 8px;
		color: white;
	}

	.badge.imported {
		background: rgba(148, 163, 184, 0.25);
		border: 1px solid var(--glass-border-highlight);
		color: var(--text-primary);
	}

	.status-message {
		font-size: 1rem;
		color: var(--text-secondary);
		margin: 0 0 0.75rem 0;
	}

	.facts {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
		gap: 0.75rem;
		margin: 0 0 1rem 0;
	}

	.fact dt {
		font-size: 1rem;
		color: var(--text-tertiary);
	}

	.fact dd {
		font-size: 1rem;
		color: var(--text-primary);
		margin: 0;
		word-break: break-all;
	}
</style>
