<script lang="ts">
	// The arms of a controller experiment, each with its hypothesis.
	import type { ControllerArm } from '$lib/types'

	export let arms: ControllerArm[] = []
</script>

<div class="arms">
	<div class="heading">Arms ({arms.length})</div>
	{#if arms.length === 0}
		<p class="empty">No arms recorded.</p>
	{:else}
		<ul>
			{#each arms as arm}
				<li>
					<span class="arm-id">{arm.id}</span>
					{#if arm.registry_arm && arm.registry_arm !== arm.id}
						<span class="registry">{arm.registry_arm}</span>
					{/if}
					<div class="what">{arm.what || 'no hypothesis recorded'}</div>
				</li>
			{/each}
		</ul>
	{/if}
</div>

<style>
	.heading {
		font-size: 1rem;
		font-weight: 600;
		color: var(--text-primary);
		margin-bottom: 0.5rem;
	}

	ul {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}

	li {
		font-size: 1rem;
	}

	.arm-id {
		font-family: 'JetBrains Mono', monospace;
		font-weight: 600;
		color: var(--accent-blue);
	}

	.registry {
		font-family: 'JetBrains Mono', monospace;
		color: var(--text-tertiary);
		margin-left: 0.5rem;
	}

	.what {
		color: var(--text-secondary);
	}

	.empty {
		font-size: 1rem;
		color: var(--text-tertiary);
		margin: 0;
	}
</style>
